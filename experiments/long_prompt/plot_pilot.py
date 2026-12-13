"""Two-panel figure of the append-mode result: energy per call with and without the cache,
and the cache-read factor (whole call vs prompt reading only) against the 10% assumption.

usage: python plot_pilot.py results/xxx.jsonl      -> results/xxx.pilot.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analyze

BLUE, ORANGE, VIOLET, AQUA = "#2a78d6", "#eb6834", "#4a3aa7", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    analyze.CACHE_SOURCE["server"] = any(r.get("server_cached_tokens") for r in rows)
    analyze.append_section(rows, True)
    st = analyze.APPEND_STATS
    pos = sorted(st)
    base = st[0]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True,
                         "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})

    # A. energy per call, uncached vs cached
    w = 0.36
    xs = range(len(pos))
    for off, key, color, name in ((-w / 2 - 0.01, "miss_call", ORANGE, "without cache (reads whole history)"),
                                  (w / 2 + 0.01, "hit_call", BLUE, "with cache (reads only the new 1k)")):
        vals = [st[C][key] for C in pos]
        a.bar([x + off for x in xs], vals, w, color=color, label=name, zorder=3)
        for x, v in zip(xs, vals):
            a.text(x + off, v + 40, f"{v:,.0f}", ha="center", va="bottom", fontsize=9, color=INK2)
    a.set_xticks(list(xs), [f"{C // 1024}k" if C else "0" for C in pos])
    a.set_xlabel("conversation history already sent (tokens)")
    a.set_ylabel("energy per call (joules, GPU)")
    a.set_title("A. One agent call: energy with and without the cache", loc="left", fontsize=11)
    a.legend(frameon=False, loc="upper left")
    a.set_ylim(0, max(st[C]["miss_call"] for C in pos) * 1.15)

    # B. cache-read factor vs the 10% assumption
    long = [C for C in pos if C > 0]
    whole = [(st[C]["hit_call"] - base["hit_call"]) / st[C]["miss_pre"] for C in long]
    pre = [(st[C]["hit_pre"] - base["hit_pre"]) / st[C]["miss_pre"] for C in long]
    lx = range(len(long))
    for off, vals, color, name in ((-w / 2 - 0.01, whole, VIOLET, "whole call (reading + writing the reply)"),
                                   (w / 2 + 0.01, pre, AQUA, "reading the prompt only")):
        b.bar([x + off for x in lx], vals, w, color=color, label=name, zorder=3)
        for x, v in zip(lx, vals):
            y = v + 0.006 if abs(v + 0.012 - 0.10) > 0.012 else 0.106  # keep clear of the 10% line
            b.text(x + off, y, f"{v:.0%}", ha="center", va="bottom", fontsize=9, color=INK2)
    b.axhline(0.10, color=INK, lw=1.2, ls="--", zorder=4)
    b.text(len(long) - 0.45, 0.096, "10% assumed in\nfootprint estimates", ha="right", va="top",
           fontsize=8.5, color=INK)
    b.set_xticks(list(lx), [f"{C // 1024}k" for C in long])
    b.set_xlabel("conversation history already sent (tokens)")
    b.set_ylabel("extra cost of the cached history,\nas share of reading it fresh")
    b.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    b.set_title("B. What carrying cached history costs", loc="left", fontsize=11)
    b.legend(frameon=False, loc="upper right")
    b.set_ylim(0, max(whole) * 1.35)

    meta = json.load(open(path + ".meta.json"))
    dev = meta.get("device") or {}
    fig.text(0.01, 0.01, f"{dev.get('n_gpus_measured', '?')} x {dev.get('gpu_name', '?')}, "
             f"{meta['args'].get('model')}, 256-token replies, 1 repeat; idle power subtracted",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = path.rsplit(".jsonl", 1)[0] + ".pilot.png"
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
