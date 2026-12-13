"""Four-panel figure of the full run (append and conc modes) for one results file.

  A. energy per call, with vs without cache, by history length
  B. cache-read factor (whole call and prompt reading only) against the 10% assumption
  C. extra energy per 1k cached tokens per call, split into reading and writing the reply
  D. energy per cached call when N sessions share the GPUs

usage: python plot_full.py results/xxx.jsonl      -> results/xxx.full.png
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

BLUE, ORANGE, VIOLET, AQUA = "#2a78d6", "#eb6834", "#4a3aa7", "#1baf7a"
RAMP = {1: "#86b6ef", 4: "#3987e5", 8: "#1c5cab", 16: "#0d366b"}  # ordinal blue ramp for N sessions
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TRACELAB_P50 = 126_000  # median cached prefix per Claude Code step (TraceLab)
ktok = FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x else "0")


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.xaxis.set_major_formatter(ktok)
    ax.set_xlabel("conversation history already cached (tokens)")


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    analyze.CACHE_SOURCE["server"] = any(r.get("server_cached_tokens") for r in rows)
    analyze.append_section(rows, True)
    st = analyze.APPEND_STATS
    pos = sorted(st)
    base = st[0]
    longp = [C for C in pos if C >= 16384]  # below 16k the fresh read is too short to divide by

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "text.color": INK, "lines.linewidth": 2, "lines.markersize": 7})
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.6))
    a, b, c, d = axs.flat

    # A. energy per call
    for key, color, name in (("miss_call", ORANGE, "without cache (reads whole history)"),
                             ("hit_call", BLUE, "with cache (reads only the new ~1k)")):
        ys = [st[C][key] for C in pos]
        a.plot(pos, ys, "o-", color=color, label=name, mec=SURFACE, mew=1.5, zorder=3)
        a.annotate(f"{ys[-1]:,.0f} J", (pos[-1], ys[-1]), xytext=(-6, 8), textcoords="offset points",
                   ha="right", fontsize=8.5, color=INK2)
    a.set_ylabel("energy per call (J, GPU, idle subtracted)")
    a.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}"))
    a.legend(frameon=False, loc="upper left")
    style(a, "A. Energy of one agent call")

    # B. cache-read factor
    whole = [(st[C]["hit_call"] - base["hit_call"]) / st[C]["miss_pre"] for C in longp]
    pre = [(st[C]["hit_pre"] - base["hit_pre"]) / st[C]["miss_pre"] for C in longp]
    b.plot(longp, whole, "o-", color=VIOLET, label="whole call (reading + writing the reply)", mec=SURFACE, mew=1.5, zorder=3)
    b.plot(longp, pre, "s-", color=AQUA, label="reading the prompt only", mec=SURFACE, mew=1.5, zorder=3)
    for C, v in zip(longp, whole):  # labels below the points where they would sit on the 10% line
        b.annotate(f"{v:.0%}", (C, v), xytext=(0, 8 if v > 0.14 else -15), textcoords="offset points",
                   ha="center", fontsize=8.5, color=INK2)
    b.axhline(0.10, color=INK, lw=1.2, ls="--", zorder=2)
    b.text(pos[-1], 0.107, "10% assumed in footprint estimates", ha="right", va="bottom", fontsize=8.5)
    b.axvline(TRACELAB_P50, color=INK2, lw=0.8, ls=":", zorder=1)
    b.text(TRACELAB_P50 + 3000, 0.24, "typical coding-agent\nhistory (TraceLab median)",
           fontsize=8, color=INK2, va="top")
    b.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    b.set_ylabel("extra cost of the cached history,\nas share of reading it fresh")
    b.set_ylim(0, max(whole) * 1.18)
    b.legend(frameon=False, loc="upper right")
    style(b, "B. Cache-read factor vs the 10% assumption")

    # C. extra joules per 1k cached tokens per call
    per_k = [(st[C]["hit_call"] - base["hit_call"]) / (C / 1000) for C in longp]
    per_k_pre = [(st[C]["hit_pre"] - base["hit_pre"]) / (C / 1000) for C in longp]
    c.plot(longp, per_k, "o-", color=VIOLET, label="whole call", mec=SURFACE, mew=1.5, zorder=3)
    c.plot(longp, per_k_pre, "s-", color=AQUA, label="reading the prompt only", mec=SURFACE, mew=1.5, zorder=3)
    for C, v in zip(longp, per_k):
        c.annotate(f"{v:.1f}", (C, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
    c.set_ylim(0, max(per_k) * 1.3)
    c.set_ylabel("extra J per call, per 1,000 cached tokens")
    c.legend(frameon=False, loc="upper right")
    style(c, "C. Carrying cached history: a near-fixed cost per token")

    # D. sharing the GPUs
    cells = defaultdict(list)
    for r in rows:
        if r["mode"] == "append_window":
            cells[(1, r["position"])].append(sum(r["window_active_J"].values()) / r["n_calls"])
        elif r["mode"] == "conc_window" and r["condition"] == "hit":
            cells[(r["n_conc"], r["position"])].append(sum(r["window_active_J"].values()) / r["n_calls"])
    for N in sorted({n for n, _ in cells}):
        xs = sorted(C for n, C in cells if n == N)
        ys = [median(cells[(N, C)]) for C in xs]
        d.plot(xs, ys, "o-", color=RAMP.get(N, BLUE), label=f"{N} session{'s' if N > 1 else ''} at once",
               mec=SURFACE, mew=1.5, zorder=3)
    d.set_ylabel("energy per cached call (J)")
    d.set_ylim(bottom=0)
    d.legend(frameon=False, loc="upper left")
    style(d, "D. Sharing the GPUs: fewer fit, and it helps less, as history grows")

    meta = json.load(open(path + ".meta.json"))
    dev = meta.get("device") or {}
    fig.text(0.01, 0.01, f"{dev.get('n_gpus_measured', '?')} x {dev.get('gpu_name', '?')}, vLLM with prefix caching, "
             f"{meta['args'].get('model')}. Each call adds ~1.3k tokens and writes 256.\nMedians of 3 repeats; "
             f"hit energy from one continuous window over 8 calls. GPU energy only, idle subtracted.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2.2, w_pad=2.5)
    out = path.rsplit(".jsonl", 1)[0] + ".full.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
