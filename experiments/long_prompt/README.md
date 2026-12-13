# Long-prompt energy experiment

**Question:** Agent calls resend a long, mostly unchanged context every turn. How much energy
does reading that context cost (prefill), and how much does the server's prefix cache save?
The ML.ENERGY v3 data can't answer this: its prompts are under 4k tokens.

## Why this design
A literature check (20 Oct 2026) found cache-hit energy measured only up to
4k tokens (Irminsul, 86% of prefill energy saved) and 8k (PrefixBench-H100, about 20-24% per request).
Agent footprint estimates (for example Hausfather 2026) assume a cache read costs **10% of a fresh read**, a figure taken from API
prices, not measurements. Real coding-agent calls (TraceLab traces) carry a cached prefix of about 126k tokens (P50; P90 467k),
add about 860 new tokens and write about 250. The defaults below follow those shapes.

## What it measures
One request at a time against an OpenAI-compatible server, with energy sampled
throughout. Time to first token splits each request into **prefill** (reading the prompt) and **decode** (writing).
Every call writes 256 tokens.

- **sweep**: fresh prompts from 1k to 248k tokens. A unique tag at the start of each prompt
  means nothing is cached. Gives energy per prompt token from scratch, and how it grows with length.
- **append** (the main test): at fixed context sizes C = 0, 4k, 16k, 32k, 64k, 128k, 192k and 240k,
  one **miss** reads C fresh, then 8 **hits** each add 1k new tokens on top of the cached C.
  One continuous energy window covers the 8 hits, so they stay measurable even when a single
  call is shorter than the GPU energy counter's update interval. The summary reports the
  **cache-read factor**: (hit call at C - hit call at C=0) / (fresh read of C). That's the measured
  counterpart of the 10% assumption. At small C the denominator is a short call, so the factor is noisy there.
- **conc**: the append test with 4 and 16 agent sessions served **at once**, as a provider would.
  All sessions send their misses together, then each runs its 8 hits back to back. Calls overlap,
  so energy per call is a phase window's energy divided by its calls, and the cache-read factor
  is the symmetric form (hit(C) - hit(0)) / (miss(C) - miss(0)). Positions where N sessions wouldn't
  fit in the GPU's cache memory are skipped. `run_gpu.sh` reads that capacity from the vLLM log, so on one H100
  only small N and short contexts run, which is itself a finding: sharing a GPU stops working at long context.
  The table also reports the share of hits actually served from cache, to catch sessions evicting each other.
  Why it matters: sharing gives a 3–6x saving on chat but almost nothing at long context in the literature,
  and nobody has measured it for cached agent calls.
- **agent**: one end-to-end session. A 16k system block, then turns that each add 1k of tool output
  and a 256-token reply, up to the context limit. Run `cached` (stable prefix) and `bust`
  (a new tag at the very start of every call, so nothing is reused). Busted sessions stop at 64k,
  because re-reading 256k every turn would take hours. Prefix caching stays on in the server
  throughout; the tag alone decides whether reuse is possible.

Any length or position that wouldn't fit the server's context limit (`--max-model-len`) is skipped.

Every call records `expected_cached`, the number of tokens the server should already hold given how the prompts were
built. Some vLLM versions leave their own cached-token count empty, so the analysis falls back to the expected
values and `diagnose.py` checks from timing that hits really were fast. The GPU's KV-cache capacity is read from vLLM's
`/metrics` page, with the startup log as a backup.

Energy is raw device energy, the same convention ML.ENERGY uses. Idle power is
measured at the start and an idle-subtracted ("active") figure is also stored. The append table uses active energy.
On NVIDIA it reads the NVML total-energy counter, the same one Zeus/ML.ENERGY uses. It also logs GPU temperature,
clock and throttle reasons per call.

## Files
| file | what |
|---|---|
| `run_exp.py` | the experiment client (any OpenAI-compatible server) |
| `power.py` | energy samplers: `nvml` (NVIDIA), `mac` (powermetrics), `none` |
| `analyze.py` | results `.jsonl` -> summary tables, also saved as `.summary.md` |
| `water.py` | energy -> estimated water (low/central/high published factors, Li et al. method); used by `analyze.py` |
| `diagnose.py` | throttling check, prefill cost model fit, 3-panel figure (`.diagnostics.png`) |
| `run_gpu.sh` | one command on a rented GPU box: installs vLLM, serves the model, runs, summarises |
| `smoke_check.py` | pass/fail checklist for a smoke-test run (`SMOKE=1 bash run_gpu.sh`) |
| `plot_pilot.py`, `plot_full.py` | figures for a pilot and a full results file |
| `pilot_check.py` | "is the full run worth it?" readout for a pilot run (`PILOT=1 bash run_gpu.sh`) |
| `run_mac.sh` | practice run on this Mac with a 1.7B model via MLX |
| `results/` | outputs |

## Running on a rented GPU
Rent **2x H100 SXM 80GB** (RunPod Secure Cloud: PyTorch template, 50 GB container disk, 200 GB volume
at `/workspace`, CUDA 12.8+). RunPod bills per second while the pod exists, so check the pipeline
cheaply first. Copy this folder onto the volume, then inside `tmux`:

    SMOKE=1 bash long_prompt/run_gpu.sh && SMOKE=1 TP=2 bash long_prompt/run_gpu.sh

That's about 20-30 min including install, roughly $3-4. It uses a 0.6B model and tiny settings, runs every mode on
one and then two GPUs, and ends with a pass/fail checklist (`smoke_check.py`). If both say SMOKE TEST PASSED,
run the pilot on the same pod:

    PILOT=1 bash long_prompt/run_gpu.sh

That's about 30-40 min including the 61 GB model download, roughly $4-5. It runs the real model on 2 GPUs, append test only,
at 0/16k/64k/128k with one repeat, and ends with `pilot_check.py`: a plain readout of the cache-read factor at each
size, its uncertainty, whether it's clearly above or below 10%, whether the readings are precise enough, and how
many repeats the full run needs. If precision is poor, change the design before spending more. Otherwise start the
real runs on the same pod; the install and model download are reused:

    bash long_prompt/run_gpu.sh && TP=2 MAX_LEN=262144 bash long_prompt/run_gpu.sh

The first run uses one GPU with contexts to about 64k. The second uses both, with contexts to 256k,
which is the model's native limit; one H100 can't hold that next to 61 GB of weights. The script
measures only the GPUs it uses. Rough runtime guess: about 45 min for the first run, about 1.5 h for the second,
plus 30-60 min for install and the 61 GB model download. About 3-4 h of rental in all (about $25-40). Copy
`long_prompt/results/` back, then **terminate** the pod.

## Mac practice run
`bash run_mac.sh` asks for your password once (powermetrics needs admin rights) and takes about 5 minutes.
Mac numbers check the method only. They are not H100 numbers.

## Mac pilot findings (16 Oct 2026, `results/mac_20261016_0000.*`)
Qwen3-1.7B 4-bit on a MacBook Air M5, contexts to 16k. These are method checks, not H100 numbers.
- **Thermal throttling.** The Air has no fan. After about 2 minutes of continuous load, power fell from about 17 W to 7–13 W.
  12 of 56 calls are affected, mostly the second cache-busted session. Throttled calls use *less* energy
  (lower clocks are more efficient) but take longer, so they bias the cache-busted cost downward.
  `diagnose.py` flags them; the GPU run also logs temperature, clock and throttle reasons per call.
- **Cached calls aren't free, and their cost grows with context.** The fitted model is
  E = 1.1 J + 5.2 J/1k new tokens + 0.43 J per million attention pairs (median error 4%).
  So one new token costs about 5 mJ at the start of a context and about 12 mJ at position 16k.
  With throttling removed, a cached session's prompt reading cost 17% of the busted one's (151 J vs 888 J).
- **Short calls are noisy.** Calls under 0.5 s span only a few 100 ms power samples. On an H100, cached
  calls may take about 0.1 s, so the run also records one continuous energy window per session
  (`mode: "session"` rows; table 4 in the summary). Use that window for session totals.

## Mac append-mode check (20 Oct 2026, `results/mac_20261020_2213.*`)
Same Mac and model, with the reshaped design: positions to 8k, 1k appends.
- **Cache-read factor 0.14–0.16** for the whole call and **about 0.09** for prompt reading alone, at C = 2k–8k,
  rising slowly with C. The prompt-reading number is close to the 10% price-based assumption. Including the
  extra cost of writing the reply on top of a long context pushes it higher. Whether that holds at 64k–256k
  on an H100 is the open question.
- **The method agrees with itself.** The continuous session windows match the per-call sums (cached 254 vs 255 J,
  busted 1,016 vs 1,026 J). Fresh-read energy per token and the cached-session total repeat within about 2% of the 16 Oct run.
- **Throttle check fixed.** Cached calls normally draw about 15 W against about 17.5 W for fresh reads, so they are
  now compared with their own median. Only one call in this run was really throttled.

## Known limits
- One request at a time (no batching). Real serving batches requests, which lowers energy
  per token. These are per-request upper-end figures until a batched variant is added.
- Synthetic agent content (code, logs, file listings). Compute cost depends on token count, not content.
- The assistant replies are pre-written, not the model's own output, so both conditions see identical prompts.
- Mac `powermetrics` reports CPU, GPU and ANE (Apple's Neural Engine) at 100 ms resolution. Requests shorter than about 0.3 s are noisy.

## GPU-sharing follow-up (FP8 KV cache)
`SHARE=1 bash long_prompt/run_gpu.sh` on the same 2x H100 SXM pod type. It serves with `--kv-cache-dtype fp8`, which roughly
doubles the room for cached history (about 1.8M tokens instead of about 900k), and runs append (the 1-session baseline) plus conc
with 4, 8 and 16 sessions at 0-240k. New cells compared with the bf16 full run: 16 sessions at 64k, 8 up to 128k, 4 at 192k and 240k.
Compare it only with its own 1-session baseline, because FP8 changes the energy of each call. Comparing that baseline with the bf16
run also measures FP8 KV as an energy lever.
