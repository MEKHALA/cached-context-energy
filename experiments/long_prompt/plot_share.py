"""Two-panel figure for the GPU-sharing follow-up.

  A. energy saved per cached call when N sessions share the GPUs, vs one session (same run)
  B. energy per cached call with an FP8 vs a bf16 KV cache (same pod and vLLM version)

usage: python plot_share.py results/share_kvfp8_xxx.jsonl results/gpu_tp2_<bf16 baseline>.jsonl
       -> results/share_kvfp8_xxx.share.png
"""
import json
import sys
from collections import defaultdict
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

import analyze

GREY, BLUE = "#8a8984", "#2a78d6"
RAMP = {4: "#86b6ef", 8: "#2a78d6", 16: "#104281"}  # ordinal blue ramp for N sessions
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ktok = FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x else "0")


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def hit_per_call(rows):
    """(N, C) -> median energy per cached call; N = 1 from append mode, N > 1 from conc mode."""
    cells = defaultdict(list)
    for r in rows:
        if r["mode"] == "append_window":
            cells[(1, r["position"])].append(sum(r["window_active_J"].values()) / r["n_calls"])
        elif r["mode"] == "conc_window" and r["condition"] == "hit":
            cells[(r["n_conc"], r["position"])].append(sum(r["window_active_J"].values()) / r["n_calls"])
    return {k: median(v) for k, v in cells.items()}


def main(share_path, base_path):
    share, base = hit_per_call(load(share_path)), hit_per_call(load(base_path))
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "text.color": INK, "lines.linewidth": 2, "lines.markersize": 7})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))

    # A. saving from sharing, relative to one session at the same history
    for N in sorted({n for n, _ in share if n > 1}):
        xs = sorted(C for n, C in share if n == N and (1, C) in share)
        ys = [1 - share[(N, C)] / share[(1, C)] for C in xs]
        a.plot(xs, ys, "o-", color=RAMP.get(N, BLUE), mec=SURFACE, mew=1.5, zorder=3)
        a.annotate(f"{N} sessions  {ys[-1]:.0%}", (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                   va="center", fontsize=9, color=INK)
        a.annotate(f"{ys[0]:.0%}", (xs[0], ys[0]), xytext=(-8, 0), textcoords="offset points",
                   va="center", ha="right", fontsize=8.5, color=INK2)
    a.set_ylim(0, 0.8)
    a.set_xlim(-20000, 300000)
    a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    a.xaxis.set_major_formatter(ktok)
    a.set_xlabel("conversation history already cached (tokens)")
    a.set_ylabel("energy saved per cached call\nvs one session alone")
    a.set_title("A. Sharing the GPUs still saves energy at long history, but less", loc="left", fontsize=10.5)
    a.text(0.99, 0.97, "lines end where the sessions no longer fit\nin the GPUs' cache memory (FP8 cache)",
           transform=a.transAxes, ha="right", va="top", fontsize=8, color=INK2)

    # B. FP8 vs bf16 cache, one session, same pod and version
    xs = sorted(C for n, C in base if n == 1 and (1, C) in share)
    bf = [base[(1, C)] for C in xs]
    f8 = [share[(1, C)] for C in xs]
    b.plot(xs, bf, "o-", color=GREY, label="uncompressed cache (bf16)", mec=SURFACE, mew=1.5, zorder=3)
    b.plot(xs, f8, "o-", color=BLUE, label="compressed cache (FP8)", mec=SURFACE, mew=1.5, zorder=3)
    for C, v0, v1 in zip(xs, bf, f8):
        if C:
            b.annotate(f"−{1 - v1 / v0:.0%}", (C, v1), xytext=(0, -16), textcoords="offset points",
                       ha="center", fontsize=8.5, color=INK)
    b.set_ylim(0, max(bf) * 1.12)
    b.xaxis.set_major_formatter(ktok)
    b.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}"))
    b.set_xlabel("conversation history already cached (tokens)")
    b.set_ylabel("energy per cached call (J)")
    b.set_title("B. A compressed (FP8) cache cuts a cached call by up to a fifth", loc="left", fontsize=10.5)
    b.legend(frameon=False, loc="upper left")

    meta = json.load(open(share_path + ".meta.json"))
    dev = meta.get("device") or {}
    fig.text(0.01, 0.01, f"{dev.get('n_gpus_measured', '?')} x {dev.get('gpu_name', '?')}, vLLM 0.33 with prefix caching, "
             f"{meta['args'].get('model')}, 8 Nov 2026. Each call adds ~1.3k tokens and writes 256.\n"
             f"Medians of 2-3 repeats; energy from continuous windows over the cached calls. GPU energy only, idle subtracted.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=3)
    out = share_path.rsplit(".jsonl", 1)[0] + ".share.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
