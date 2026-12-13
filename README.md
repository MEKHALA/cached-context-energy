# What It Costs to Remember: the energy of cached context in LLM agents

This repository has the code, raw measurements and paper source for the preprint *What It Costs to Remember: The Energy of
Cached Context in LLM Agents* (Mekhala Hithyshini Sreenivasa, 2026).

An AI coding agent sends its whole history to the model at every step, and serving systems keep that history in a prefix
cache. Published footprint estimates assume a cached token costs 10% of the energy of a fresh one. We measured that cost on
2× NVIDIA H100 GPUs serving Qwen3-30B-A3B-Instruct-2507 with vLLM, with 16k to 240k tokens of cached history. In our setup,
reading the cached history cost 0–3% of reading it fresh. Writing the reply, however, added about 6 J per 1,000 cached tokens
to every call, so the 10% figure matched only near 128k tokens.

## Layout

| Path | What it holds |
| --- | --- |
| `experiments/long_prompt/` | The harness (`run_exp.py`, `power.py`), analysis and plotting scripts, and run scripts. Its `README.md` explains each test. |
| `experiments/long_prompt/results/gpu_pod_full/` | Main run, 31 Oct 2026: cached-call, fresh-prompt and session tests, bf16 KV cache, vLLM 0.32. |
| `experiments/long_prompt/results/gpu_pod_share/` | Follow-up, 8 Nov 2026: sharing test with an FP8 KV cache, plus a same-pod bf16 baseline, vLLM 0.33. |
| `experiments/long_prompt/results/gpu_pod/` | GPU smoke tests and pilot, 31 Oct 2026. |
| `experiments/long_prompt/results/mac_*` | Early laptop pilots (Apple silicon, MLX), not used in the paper. |
| `research_notes/long_prompt_findings.md` | Plain-language write-up. Every number in the paper traces to it and to the results files it names. |
| `paper/arxiv/` | LaTeX source, bibliography, figures and PDF of the preprint. |

Each run is a `.jsonl` file with one record per call or energy window, plus a `.meta.json` file (hardware, software versions,
settings) and a `.summary.md` file.

## Reproducing the figures

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd experiments/long_prompt && ../../.venv/bin/python plot_paper.py
```

The figures are written to `paper/arxiv/figs/`. To build the paper, run `tectonic main.tex` in `paper/arxiv/`.

## Re-running the measurements

You need one or two NVIDIA GPUs with enough memory for the model, and a vLLM server with prefix caching on.
`experiments/long_prompt/run_gpu.sh` sets up the server and runs the tests; `experiments/long_prompt/README.md` lists the
options. Energy comes from NVML's cumulative energy counter, and idle power is subtracted.

## Licence

The code is released under the Apache License 2.0 (`LICENSE`). The measurements, write-up and paper text are released under
CC BY 4.0.

## Citation

Please cite the preprint. Its arXiv identifier will be added here once it is posted.
