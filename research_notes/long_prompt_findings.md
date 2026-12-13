# Long-prompt experiment: findings so far (updated 8 Nov 2026)

How much energy does an AI agent's growing conversation history cost when the server caches it,
and is the "cache read = 10% of a fresh read" assumption used in agent footprint estimates right?

Status: Mac pilots (Oct 16, 20), GPU pilot (Oct 31), full GPU run (Oct 31), and the GPU-sharing follow-up
with an FP8 cache plus a same-pod bf16 baseline (Nov 8) are done. See "Follow-up, 8 Nov" below.

## In plain terms

An agent re-sends its whole history (instructions, files, tool output, past replies) with every call.
The server can keep a "cache" of what it has already read, so it only reads the new part.

1. **The cache saves a lot, and more as the history grows.** One call with 128k tokens of history uses
   87% less GPU energy with the cache than without (1,173 J vs 9,015 J). At 240k the saving is 93%.
2. **Reading cached history is almost free.** It costs 0-3% of reading the same history fresh.
3. **The hidden cost is writing the reply.** Every word the model writes looks back over the whole
   history, so a long history makes each reply word dearer. Counting that, cached history adds
   **about 6 J per 1,000 tokens to every call**, steady from 16k to 240k. Only about 1.5 J of that is reading.
4. **So the 10% assumption is right only by coincidence.** As a share of a fresh read, cached history costs
   44% at 16k, 17% at 64k, **10% at 128k** and 6% at 240k. A typical coding agent carries about 126k
   (TraceLab median), so 10% is close there, but wrong at other sizes. A fixed cost per cached token
   describes the data better than any percentage.
5. **In a long cached agent session, about 80% of the energy is writing replies.** That share is invisible in
   estimates that charge cached input at a flat 10% and give every output token the same cost.
6. **Sharing a GPU among several agent sessions helps less as history grows, and fewer sessions fit.**
   With a compressed (FP8) cache, 16 sessions at 64k use 45% less energy per call than one session,
   and 4 sessions at 240k still save 20%. 8 or more sessions don't fit past 128k on 2x H100.
7. **Compressing the cache to FP8 cuts a cached call by 17-20% at 64k-240k**, and doubles how many
   sessions fit. Carrying cached history drops from about 6 J to about 4.4 J per 1,000 tokens per call.
8. **The results reproduce.** A second pod a week later, on a newer vLLM, matched the full run within 1-3%.

## Setup

- **Hardware:** RunPod, 2x H100 SXM 80GB. Energy is from the NVML total-energy counter
  (updates every 0.1 s), GPU only, with idle power subtracted ("active" energy) unless noted.
- **Server:** vLLM 0.32 with prefix caching and a bf16 KV cache.
- **Model:** Qwen3-30B-A3B-Instruct-2507, the same model as the ML.ENERGY runs.
- **Workload:** call shapes follow TraceLab coding-agent traces. Each call adds about 1.3k new tokens
  (1k tool output plus the previous reply) and writes 256 tokens, with replies forced to that length.
- **Tests:**
  - **sweep:** fresh prompts of 1k-254k tokens.
  - **append:** at a fixed history C, one fresh read of C (miss), then 8 cached calls (hits) measured
    in one continuous window.
  - **conc:** the append test with N sessions at once.
  - **agent:** one session growing turn by turn, cached vs cache-busted.
- **Repeats:** 3 for sweep and append, 2 for conc, 1 for agent sessions.
- **Two configurations:**
  - 1 GPU, contexts to 64k (append stopped at 32k: 64k plus the hits exceeded the 70k limit).
  - 2 GPUs (tensor parallel), contexts to 256k. **Headline numbers come from this one.**
- **Data quality:**
  - The server's cached-token counts matched what the experiment expected on 377 of 377 calls on 2 GPUs
    (133 of 133 on 1 GPU).
  - All 368 cache hits started much faster than a fresh read (124 of 124 on 1 GPU).
  - No throttling in 934 readings; SM clock steady at 1980 MHz; GPUs at 35-61 °C.
  - Hit calls varied 4-8% between repeats.
  - Per-call and window energy agree within 8% (pilot).

Files (all in `experiments/long_prompt/results/`):
- `gpu_pod_full/gpu_tp2_20261031_1940.*` (main) and `gpu_tp1_20261031_1846.*`
- figure: `gpu_pod_full/gpu_tp2_20261031_1940.full.png` (made by `plot_full.py`)
- pilot: `gpu_pod/pilot_tp2_20261031_0452.*`
- Mac runs: `mac_*`

Shared page with the figures: https://claude.ai/artifact/BXxTRMhJokW6CjX972MLuR (private).

## Results (2x H100, medians)

### 1. Energy of one call, with and without cache

| history C | fresh read of C (prefill) | call without cache | call with cache | saved | cache-read factor, whole call | factor, reading only |
|---|---|---|---|---|---|---|
| 0 | - | 292 J | 399 J | - | - | - |
| 16k | 246 J | 699 J | 506 J | 28% | 0.44 | 0.00 |
| 32k | 787 J | 1,284 J | 604 J | 53% | 0.26 | 0.03 |
| 64k | 2,398 J | 3,034 J | 815 J | 73% | 0.17 | 0.03 |
| 128k | 8,099 J | 9,015 J | 1,173 J | 87% | **0.096** | 0.02 |
| 192k | 17,075 J | 18,269 J | 1,564 J | 91% | 0.068 | 0.02 |
| 240k | 26,023 J | 27,486 J | 1,879 J | 93% | 0.057 | 0.01 |

- **Cache-read factor** = (cached call at C − cached call at 0) / (fresh read of C). This is the measured
  counterpart of the 10% assumption.
- At C = 0 the "with cache" call is dearer because it reads about 1.3k new tokens against a near-empty
  prompt for the miss.
- The 1-GPU run gives the same pattern: factor 0.43 at 16k and 0.29 at 32k; reading only 0.07.

### 2. A near-fixed cost per cached token

Extra energy per call per 1,000 cached tokens, (hit(C) − hit(0)) / C:

| history | 16k | 32k | 64k | 128k | 192k | 240k |
|---|---|---|---|---|---|---|
| whole call | 6.5 J | 6.3 J | 6.4 J | 5.9 J | 5.9 J | 6.0 J |
| reading only | 0.0 J | 0.7 J | 1.2 J | 1.4 J | 1.5 J | 1.5 J |

- Of the about 6 J, about 4.5 J comes from writing the 256-token reply over the longer history.
  That works out to about 18 mJ per output token per 1,000 tokens of history (our arithmetic).
- **Why the percentage falls while this stays flat:** a fresh read grows faster than linearly.
  Reading one more token costs 10 mJ at the start of a prompt, 26 mJ at position 16k, 73 mJ at 64k
  and 136 mJ at 128k (prefill fit on 217 calls, median error 6%). The cost of carrying cached
  history grows in a straight line.

### 3. Fresh prompts (sweep) and writing cost by context

| prompt length | 16k | 64k | 131k | 197k | 254k |
|---|---|---|---|---|---|
| active prefill J per 1k prompt tokens | 16.4 | 36.6 | 61.9 | 87.2 | 109 |
| decode J per output token (raw) | 2.5 | 3.7 | 4.9 | 6.4 | 7.6 |

Writing one token costs 3x more at 254k than at 16k. This agrees with Krupp et al. (2610.39621),
who measured it with caching off.

### 4. Whole agent sessions

A 16k system block, then turns of +1k tool output and a 256-token reply.

| run | condition | history reached | energy (continuous window) | prefill | decode |
|---|---|---|---|---|---|
| 1 GPU | cached | 69k | 21.5 kJ | 3.6 kJ | 25.5 kJ (per-call sum) |
| 1 GPU | busted (no reuse) | 65k | 58.4 kJ | 49.9 kJ | 23.3 kJ |
| 2 GPU | cached | 261k (188 turns) | 226.6 kJ (63 Wh) | 63.8 kJ | 246.9 kJ (per-call sum) |

- On 1 GPU, at the same length, the cache cuts the session by 63%. It cuts prompt reading by 93-96%;
  the fitted model gives cached/busted = 0.04.
- In the 2-GPU cached session, **decode is about 80% of the energy.**
- Busted sessions stop at 64k by design: re-reading 256k every turn would take hours. So the 2-GPU
  cached/busted ratio isn't like-for-like.

### 5. Sharing the GPUs (energy per cached call)

| sessions at once | 0 | 16k | 64k | 128k |
|---|---|---|---|---|
| 1 | 399 J | 506 J | 815 J | 1,173 J |
| 4 | 228 J (−43%) | 335 J (−34%) | 621 J (−24%) | 1,029 J (−12%) |
| 16 | 123 J (−69%) | 221 J (−56%) | did not fit | did not fit |

- The 2x H100 have room for about 896k tokens of cached history (bf16), so long-history sessions
  quickly run out of space to share.
- 100% of hits were served from cache in every cell, so sessions did not evict each other.
- Cache-read factor when sharing: about the same as with 1 session (for example 0.092 at 128k with 4 sessions).

### 6. Water (estimated, not measured)

Water = energy × (on-site cooling water + PUE × power-station water), the method of Li et al.,
"Making AI Less Thirsty". Factors are in `experiments/long_prompt/water.py`: low 1.6, **central 4.2**,
high 7.8 L/kWh. GPU energy only, so a lower bound for the whole server.

| at central factors | without cache | with cache |
|---|---|---|
| one call, 128k history | 10.6 mL | 1.4 mL |
| one call, 240k history | 32 mL | 2.2 mL |
| cached agent session to 261k | - | about 270 mL |

About 87% of the water is off-site, at power stations, so the local grid matters most.
Several factors are only from secondary sources (marked `[S]` in `water.py`); verify them before citing.

## Follow-up, 8 Nov: GPU sharing with an FP8 cache, and a reproducibility check

Same pod type (2x H100 SXM), same model, but **vLLM 0.33** (the script installs the latest). Two runs on one pod:
- `SHARE=1`: FP8 KV cache, about 1.79M tokens of room. Append (the 1-session baseline) plus conc with
  4, 8 and 16 sessions at 0-240k.
- A bf16 baseline (append only, at 0, 16k, 64k, 128k and 240k) on the same pod and version, so the FP8
  comparison isn't mixed up with the version change.

Files: `results/gpu_pod_share/` (`share_kvfp8_tp2_20261108_1831.*` and `gpu_tp2_20261108_1944.*`).
Figure: `share_kvfp8_tp2_20261108_1831.share.png` (`plot_share.py`).

**Reproducibility (bf16, 8 Nov vs 31 Oct, different pod and vLLM version):**

| history | 128k | 240k |
|---|---|---|
| cached call, 31 Oct / 8 Nov | 1,173 / 1,143 J | 1,879 / 1,838 J |
| cache-read factor, 31 Oct / 8 Nov | 0.096 / 0.093 | 0.057 / 0.056 |

They agree within 1-3%.

**Sharing, FP8 cache (energy saved per cached call vs 1 session in the same run):**

| sessions at once | 0 | 16k | 64k | 128k | 192k | 240k |
|---|---|---|---|---|---|---|
| 1 (J per call) | 389 J | 455 J | 657 J | 951 J | 1,244 J | 1,467 J |
| 4 | 46% | 37% | 31% | 25% | 21% | 20% |
| 8 | 63% | 55% | 40% | 31% | did not fit | did not fit |
| 16 | 72% | 63% | 45% | did not fit | did not fit | did not fit |

- 100% of hits were served from cache in every cell.
- The saving shrinks with history but doesn't vanish.
- The cache-read factor is about the same with or without sharing (for example 0.063 with 4 sessions
  vs 0.070 with 1 at 128k).
- With bf16 on 31 Oct, 4 sessions at 128k saved 12%. With FP8 they save 25%. The likely reason (our
  reading, untested): FP8 halves the cache data each session reads while writing, so the cost shared by
  the batch (the model's weights) is a bigger part of each call.

**FP8 vs bf16 cache, 1 session, same pod and version:**

| history | 16k | 64k | 128k | 240k |
|---|---|---|---|---|
| bf16 cached call | 497 J | 801 J | 1,143 J | 1,838 J |
| FP8 cached call | 455 J | 657 J | 951 J | 1,467 J |
| saved | 8% | 18% | 17% | 20% |

- Extra J per call per 1,000 cached tokens: bf16 5.7-6.3, FP8 4.0-4.4 (about 25-30% less).
- Fresh reads drop only about 7-8% (8,312 vs 8,964 J at 128k; FP8 run vs this baseline), so FP8 mainly
  helps the writing over a long cached history.
- Caveat: FP8 without calibrated scales can change model output slightly. We measured energy only, not accuracy.

## How this sits against prior work

The paper's related-work section has the full list.

- **Cache-hit energy:**
  - Irminsul (4k) and PrefixBench-H100 (8k) measure it only at short context.
  - Librarian (2605.27787) fits cached vs uncached costs by regression on A100 and B200 agent traces
    up to 96k, giving cached ≈ 4.5-8% of uncached. That matches our reading-only factor (0-3% on H100,
    7% on our 1-GPU run). Its model assumes decode is context-independent, so it can't see finding 3.
- **Decode growing with context:** Krupp et al. (2610.39621) measure it on H100 to 200k with caching
  off. This independently supports our sweep.
- **The 10% assumption:** Hausfather (Aug 2026), and reportedly AgentDecarbonizer (2608.20566, not yet
  verified), take it from API prices. Cache Engineering (2610.28577) shows open-model providers price
  cache hits at 20-50%, so even the price basis varies.
- **FP8 KV cache and sharing:** no energy measurement of either at long cached context was found
  (31 Oct check).
- **Our claim, revised 31 Oct:**
  - the first controlled H100 measurement of cache-hit energy at 16k-240k, separating reading from writing;
  - the first explicit test of the 10% assumption (a percentage is the wrong form; a near-fixed
    per-token cost fits);
  - the finding that writing over a long cached history is the dominant, unaccounted cost;
  - energy when sessions share GPUs at long context. We found no prior measurement of this.

## Caveats and limits

- **One model, one GPU type, one server.** Qwen3-30B-A3B is a mixture-of-experts model with about 3B
  active parameters. A dense model or a different attention design (MLA, hybrid) may differ; Irminsul
  found hybrid models save about 0% from caching.
- **Fixed 256-token replies.** The about 6 J per 1k cached tokens scales with reply length, because most
  of it is writing. Report it per output token too (about 18 mJ per output token per 1k of history).
- **Synthetic content.** Energy depends on token counts, not content. Replies are pre-written, so cached
  and busted conditions see identical prompts.
- **Batch size 1, except the conc test.** Real providers batch more heavily. The conc results show
  per-call energy falls with sharing, so single-session figures are an upper end.
- **GPU energy only.** No CPU, memory, network or facility overhead; water uses PUE for that part.
- **Agent sessions ran once each;** sweep and append have 3 repeats.
- **Short calls:** reading-only figures come from calls of 0.1-0.9 s against a counter that updates every
  0.1 s. They are the least precise numbers here; the continuous windows give the whole-call figures.

## Numbers to quote

- Cached history costs **about 6 J per call per 1,000 tokens** on 2x H100 (256-token replies), mostly writing;
  **about 4.4 J** with an FP8 cache.
- Cache-read factor: **44% at 16k, 10% at 128k, 6% at 240k**. Reading only: **0-3%**.
- The cache saves **87%** of a call's energy at 128k.
- A cached agent session to 261k: **about 63 Wh of GPU energy, about 270 mL of water** (US average),
  **about 80% of it writing replies**.

## Next steps

1. ~~GPU-sharing follow-up~~: done 8 Nov (above). `run_gpu.sh` installs the latest vLLM; pin the version
   for future runs.
2. **Verify** the water factors marked `[S]`, and AgentDecarbonizer's use of 10%.
3. **Turn the per-token result into a footprint model.** Combine the about 6 J per 1k cached tokens and
   the fresh-read curve with TraceLab's distribution of history sizes (P50 126k, P90 467k) to estimate
   energy per agent step and per task, and compare with Hausfather's 10%-based figures. 467k is beyond
   this model's 262k limit, so that part is extrapolation.
4. **Robustness (later):** a dense model, other reply lengths (64 and 1,024), and a second GPU type.
5. **Re-check the literature** before submission.
