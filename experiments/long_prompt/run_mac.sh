#!/usr/bin/env bash
# Mac practice run: small model via MLX, power from powermetrics (needs your password once).
#   bash run_mac.sh
# Numbers from this run are for checking the method, not for the paper.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-mlx-community/Qwen3-1.7B-4bit}
PORT=8080
OUT=results/mac_$(date +%Y%m%d_%H%M).jsonl
mkdir -p results

[ -d .venv ] || { uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python mlx-lm; }

if ! curl -sf localhost:$PORT/v1/models >/dev/null; then
  # cap the prompt cache: by default it keeps many old contexts and runs a 16 GB Mac out of GPU memory
  .venv/bin/mlx_lm.server --model "$MODEL" --port $PORT --log-level WARNING \
    --prompt-cache-size 2 --prompt-cache-bytes 4000000000 > results/mlx_server.log 2>&1 &
  SERVER_PID=$!
  trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
  until curl -sf localhost:$PORT/v1/models >/dev/null; do sleep 1; done
fi

echo "powermetrics needs admin rights; enter your Mac password if asked:"
sudo -v

.venv/bin/python run_exp.py --url http://127.0.0.1:$PORT --model "$MODEL" --power mac \
  --max-model-len 20000 --lengths 1024 4096 8192 16384 --repeats 2 --max-tokens 64 \
  --positions 0 2048 4096 8192 --append-k 4 \
  --agent-start 2048 --agent-step 1024 --agent-reply 128 --agent-max 16384 \
  --idle-seconds 15 --out "$OUT"
.venv/bin/python analyze.py "$OUT"
.venv/bin/python diagnose.py "$OUT"
