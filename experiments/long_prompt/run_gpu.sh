#!/usr/bin/env bash
# One-command long-prompt run on a rented NVIDIA box (Ubuntu + CUDA driver).
#
#   copy this folder onto the machine's large disk, then:   bash run_gpu.sh
#
# Settings (override as env vars):
#   MODEL     default Qwen/Qwen3-30B-A3B-Instruct-2507 (bf16, same model as the ML.ENERGY runs;
#             native context 262,144 tokens)
#   TP        GPUs to shard over (default 1)
#   MAX_LEN   vLLM context limit. Default 70000: one H100 has room for ~64k tokens of context
#             next to the model's 61 GB of weights. For contexts to 256k use
#             TP=2 MAX_LEN=262144 bash run_gpu.sh
#             run_exp.py skips any length or position that would not fit, so the same
#             defaults serve both settings.
#   REPEATS   repeats for the sweep and append modes (default 3)
#   EXTRA     extra run_exp.py arguments, e.g. EXTRA="--mode append"
#   SMOKE=1   a ~10-minute check of the whole pipeline with a tiny model and tiny settings,
#             ending in a pass/fail checklist. Run it first:  SMOKE=1 bash run_gpu.sh
#   PILOT=1   ~30-40 min with the real model on 2 GPUs, append test only at 0/16k/64k/128k, one repeat,
#             ending in a plain readout of whether the full run is worth it:  PILOT=1 bash run_gpu.sh
#   SHARE=1   GPU-sharing follow-up on 2 GPUs with an FP8 KV cache (about twice the room for cached history):
#             append (the 1-session baseline) and conc with 4, 8 and 16 sessions at 0-240k.
#             About 30-40 min after setup:  SHARE=1 bash run_gpu.sh
#   KV_DTYPE  vLLM --kv-cache-dtype (default auto = bf16; SHARE=1 sets fp8)
set -euo pipefail
cd "$(dirname "$0")"
# keep the 61 GB model and the Python packages next to this folder: on rented containers
# the home directory sits on a small disk, while this folder should be on the big volume
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$PWD/.uv_cache}
# vLLM 0.32's FlashInfer sampler JIT-compiles on first use and crashes startup when the image
# has no nvcc/ninja (RunPod PyTorch, Oct 2026). Sampling cost is negligible next to prefill/decode.
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}

SMOKE=${SMOKE:-0}
PILOT=${PILOT:-0}
SHARE=${SHARE:-0}
KV_DTYPE=${KV_DTYPE:-auto}
if [ "$SHARE" = "1" ]; then
  MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}
  TP=${TP:-2}
  MAX_LEN=${MAX_LEN:-262144}
  REPEATS=${REPEATS:-3}
  [ "$KV_DTYPE" = "auto" ] && KV_DTYPE=fp8
  POS="0 16384 65536 131072 196608 245760"
  EXTRA=${EXTRA:-"--mode append conc --positions $POS --conc-positions $POS --concurrency 4 8 16"}
  PREFIX=share_kv${KV_DTYPE}
elif [ "$PILOT" = "1" ]; then
  MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}
  TP=${TP:-2}
  MAX_LEN=${MAX_LEN:-160000}  # 128k + 8 hits of ~1.3k + reply; 140000 skipped 128k
  REPEATS=${REPEATS:-1}
  EXTRA=${EXTRA:-"--mode append --positions 0 16384 65536 131072"}
  PREFIX=pilot
elif [ "$SMOKE" = "1" ]; then
  MODEL=${MODEL:-Qwen/Qwen3-0.6B}
  MAX_LEN=${MAX_LEN:-20000}
  REPEATS=${REPEATS:-1}
  EXTRA=${EXTRA:-"--lengths 1024 4096 --positions 0 4096 --append-k 3 --conc-positions 0 4096 --concurrency 4 --conc-repeats 1 --agent-start 2048 --agent-max 8192 --bust-max 4096 --gap 0.3"}
  PREFIX=smoke
else
  MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}
  MAX_LEN=${MAX_LEN:-70000}
  REPEATS=${REPEATS:-3}
  EXTRA=${EXTRA:-}
  PREFIX=gpu
fi
TP=${TP:-1}
echo "Run: ${PREFIX}  model ${MODEL}  GPUs ${TP}  context limit ${MAX_LEN}  repeats ${REPEATS}  KV cache ${KV_DTYPE}"
PORT=8000
STAMP=$(date +%Y%m%d_%H%M)
OUT=results/${PREFIX}_tp${TP}_${STAMP}.jsonl
# use (and measure) only the first TP GPUs, so idle extra GPUs on the box don't count
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((TP - 1)))}
mkdir -p results

echo "== 1. GPU power check (expect real watts and a ~700 W limit on H100 SXM)"
nvidia-smi --query-gpu=name,power.draw,power.limit,memory.total --format=csv

echo "== 2. Python environment"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python vllm nvidia-ml-py matplotlib ninja
# FlashInfer still JIT-builds a few modules (e.g. the 2-GPU fused all-reduce) with ninja + nvcc,
# so both have to be findable: ninja lives in the venv, nvcc in the image's CUDA toolkit
export PATH="$PWD/.venv/bin:$PATH"
[ -z "${CUDA_HOME:-}" ] && [ -x /usr/local/cuda/bin/nvcc ] && export CUDA_HOME=/usr/local/cuda
# precompiled FlashInfer kernels: without them vLLM 0.32 tries to compile at startup and dies
# (no ninja on the RunPod image); the 2-GPU all-reduce needs them even with the sampler switched off
.venv/bin/python -c "import flashinfer_jit_cache" 2>/dev/null || .venv/bin/vllm download-kernels
.venv/bin/python -c "import pynvml as n; n.nvmlInit(); h=n.nvmlDeviceGetHandleByIndex(0); print('energy counter mJ:', n.nvmlDeviceGetTotalEnergyConsumption(h))"

echo "== 3. Start vLLM (logs in results/vllm_${STAMP}.log)"
.venv/bin/vllm serve "$MODEL" --port $PORT --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_LEN" --gpu-memory-utilization 0.92 \
  --enable-prefix-caching --enable-prompt-tokens-details --kv-cache-dtype "$KV_DTYPE" \
  > "results/vllm_${STAMP}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  curl -sf localhost:$PORT/v1/models >/dev/null && break
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM died; tail of log:"; tail -30 "results/vllm_${STAMP}.log"; exit 1; }
  sleep 10
done
curl -sf localhost:$PORT/v1/models >/dev/null || { echo "vLLM did not come up in 20 min"; exit 1; }

# how many tokens of KV cache vLLM allocated, so concurrent sessions are sized to fit
KV_CAP=$(grep -o "GPU KV cache size: [0-9,]* tokens" "results/vllm_${STAMP}.log" | tail -1 | tr -dc '0-9' || true)
echo "vLLM KV cache capacity: ${KV_CAP:-unknown} tokens"
KV_ARG=${KV_CAP:+--kv-capacity $KV_CAP}

echo "== 4. Experiment -> $OUT"
.venv/bin/python run_exp.py --url http://127.0.0.1:$PORT --model "$MODEL" --power nvml \
  --ignore-eos --max-model-len "$MAX_LEN" --repeats "$REPEATS" \
  --idle-seconds $([ "$SMOKE" = "1" ] && echo 10 || echo 30) $KV_ARG $EXTRA --out "$OUT"

echo "== 5. Summary"
.venv/bin/python analyze.py "$OUT"
# diagnostics are a side check; don't let them stop the smoke/pilot readout below
.venv/bin/python diagnose.py "$OUT" || echo "diagnose.py failed (see above); continuing"
if [ "$SMOKE" = "1" ]; then
  echo "== 6. Smoke-test checklist"
  .venv/bin/python smoke_check.py "$OUT"
fi
if [ "$PILOT" = "1" ]; then
  echo "== 6. Pilot readout: is the full run worth it?"
  .venv/bin/python pilot_check.py "$OUT"
fi
echo "Copy results/ back to your Mac (it holds the .jsonl, .meta.json, .summary.md and vLLM log)."
