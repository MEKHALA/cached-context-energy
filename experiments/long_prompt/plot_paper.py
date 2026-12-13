"""Single-message, single-column figures for the paper (one PDF each in paper/arxiv/figs/).

  fig_step.pdf      one median agent step drawn to scale: cached, new input, reply  (TraceLab medians)
  fig_factor.pdf    cache-read factor vs history, against the 10% assumption        (full run, bf16)
  fig_split.pdf     extra energy per 1,000 cached tokens, split reading vs writing  (full run, bf16)
  fig_sharing.pdf   energy saved per cached call with N sessions sharing the GPUs   (follow-up, FP8)
  fig_fp8.pdf       energy per cached call, FP8 vs bf16 KV cache                    (follow-up, same pod)

usage: python plot_paper.py   (paths are fixed to the results used in the paper)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

import analyze
import plot_share

HERE = os.path.dirname(os.path.abspath(__file__))
FULL = os.path.join(HERE, "results/gpu_pod_full/gpu_tp2_20261031_1940.jsonl")
SHARE = os.path.join(HERE, "results/gpu_pod_share/share_kvfp8_tp2_20261108_1831.jsonl")
BASE = os.path.join(HERE, "results/gpu_pod_share/gpu_tp2_20261108_1944.jsonl")
OUT = os.path.join(HERE, "../../paper/arxiv/figs")

BLUE, GREY, LIGHT = "#2a78d6", "#8a8984", "#c9c8c3"
RAMP = {4: "#86b6ef", 8: "#2a78d6", 16: "#104281"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TRACELAB_P50 = 126_000  # median cached history per step
TRACELAB_NEW, TRACELAB_REPLY = 860, 250  # median new input and reply tokens per step
ZOOM = 2_000  # tokens shown in the enlarged bar of fig_step
ktok = FuncFormatter(lambda x, _: f"{x / 1000:.0f}k" if x else "0")


def setup(height=2.3):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.5, "text.color": INK, "lines.linewidth": 1.6,
                         "lines.markersize": 4.5, "font.family": "sans-serif"})
    return plt.subplots(figsize=(3.35, height))


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print(name)


def append_stats(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    analyze.CACHE_SOURCE["server"] = any(r.get("server_cached_tokens") for r in rows)
    analyze.APPEND_STATS.clear()
    analyze.append_section(rows, True)
    return dict(analyze.APPEND_STATS)


def fig_step():
    total = TRACELAB_P50 + TRACELAB_NEW + TRACELAB_REPLY
    parts = [(TRACELAB_P50, LIGHT), (TRACELAB_NEW, GREY), (TRACELAB_REPLY, BLUE)]
    fig, ax = setup(height=1.3)
    ax.set_axis_off()
    top, low, h = 1.0, 0.0, 0.3
    left = 0
    for n, colour in parts:  # the whole step, to scale
        ax.barh(top, n, h, left=left, color=colour, zorder=3)
        left += n
    ax.text(0, top + h / 2 + 0.06, "one agent step, drawn to scale", fontsize=7, color=INK2, va="bottom")
    ax.text(TRACELAB_P50 / 2, top, "history already in the cache: 126k tokens", fontsize=7, ha="center",
            va="center", zorder=4)

    x0 = 0.3 * total  # the last ZOOM tokens, stretched over the right part of the width
    scale = (total - x0) / ZOOM
    zoomed = [(ZOOM - TRACELAB_NEW - TRACELAB_REPLY, LIGHT, "cached\nhistory"),
              (TRACELAB_NEW, GREY, f"new input\n{TRACELAB_NEW} tokens"),
              (TRACELAB_REPLY, BLUE, f"reply\n{TRACELAB_REPLY} tokens")]
    left = x0
    for n, colour, label in zoomed:
        ax.barh(low, n * scale, h, left=left, color=colour, edgecolor="white", linewidth=1.2, zorder=3)
        last = colour == BLUE  # the reply segment is narrower than its label, so the label ends with the bar
        ax.text(total if last else left, low - h / 2 - 0.07, label, fontsize=6.5, va="top", linespacing=1.15,
                ha="right" if last else "left")
        left += n * scale
    for x_top, x_low in ((total - ZOOM, x0), (total, total)):
        ax.plot([x_top, x_low], [top - h / 2, low + h / 2], color=INK2, lw=0.5, zorder=2)
    ax.text(x0 - 0.03 * total, low, "the last\n2,000 tokens,\nenlarged", fontsize=7, color=INK2, ha="right",
            va="center", linespacing=1.15)
    ax.set_xlim(0, total * 1.03)
    ax.set_ylim(low - 0.75, top + 0.42)
    save(fig, "fig_step.pdf")


def fig_factor(st):
    base = st[0]
    xs = [C for C in sorted(st) if C >= 16384]
    whole = [(st[C]["hit_call"] - base["hit_call"]) / st[C]["miss_pre"] for C in xs]
    read = [(st[C]["hit_pre"] - base["hit_pre"]) / st[C]["miss_pre"] for C in xs]
    fig, ax = setup()
    ax.plot(xs, whole, "o-", color=BLUE, zorder=3)
    ax.plot(xs, read, "o-", color=GREY, zorder=3)
    ax.axhline(0.10, color=INK, lw=0.9, ls="--", zorder=2)
    ax.text(xs[-1], 0.112, "10% assumed\n(from API prices)", ha="right", va="bottom", fontsize=7,
            linespacing=1.15)  # two lines, so the label stays to the right of where the curve crosses 10%
    ax.axvline(TRACELAB_P50, color=INK2, lw=0.6, ls=":", zorder=1)
    ax.text(TRACELAB_P50 + 4000, 0.30, "median agent\nstep (TraceLab)", fontsize=6.5, color=INK2, va="top")
    ax.text(xs[1] + 6000, whole[1] + 0.01, "whole call", color=BLUE, fontsize=7)
    ax.text(40000, 0.052, "reading only", color=GREY, fontsize=7)
    for C, v in zip(xs, whole):
        if C in (16384, 245760):  # the 128k point sits on the 10% line, which labels itself
            off = (4, 4) if v > 0.12 else (-20, -11) if C == 131072 else (4, 4)
            ax.annotate(f"{v:.0%}", (C, v), xytext=off, textcoords="offset points", fontsize=7, color=INK)
    ax.set_ylim(0, 0.48)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_formatter(ktok)
    ax.set_xlabel("tokens of history already cached")
    ax.set_ylabel("cache-read factor (calculated)")
    save(fig, "fig_factor.pdf")


def fig_split(st):
    base = st[0]
    xs = [C for C in sorted(st) if C >= 16384]
    read = [(st[C]["hit_pre"] - base["hit_pre"]) / (C / 1000) for C in xs]
    total = [(st[C]["hit_call"] - base["hit_call"]) / (C / 1000) for C in xs]
    write = [t - r for t, r in zip(total, read)]
    fig, ax = setup()
    pos = range(len(xs))
    ax.bar(pos, read, 0.6, color=GREY, zorder=3, label="reading the history (prefill)")
    ax.bar(pos, write, 0.6, bottom=read, color=BLUE, zorder=3, label="writing the reply (decode)")
    for i, t in enumerate(total):
        ax.text(i, t + 0.15, f"{t:.1f}", ha="center", fontsize=7)
    ax.set_xticks(list(pos), [f"{C // 1024}k" for C in xs])
    ax.set_xlabel("tokens of history already cached")
    ax.set_ylabel("extra J per call per 1,000\ncached tokens (calculated)")
    ax.set_ylim(0, max(total) * 1.35)
    ax.legend(frameon=False, loc="upper left", ncol=1, fontsize=7)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_split.pdf")


def fig_sharing(share):
    fig, ax = setup()
    for N in sorted({n for n, _ in share if n > 1}):
        xs = sorted(C for n, C in share if n == N and (1, C) in share)
        ys = [1 - share[(N, C)] / share[(1, C)] for C in xs]
        ax.plot(xs, ys, "o-", color=RAMP[N], zorder=3)
        ax.annotate(f"N={N}", (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_ylim(0, 0.8)
    ax.set_xlim(-10000, 280000)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.xaxis.set_major_formatter(ktok)
    ax.set_xlabel("tokens of history already cached")
    ax.set_ylabel("energy saved per cached call vs\none session (measured, FP8 cache)")
    save(fig, "fig_sharing.pdf")


def fig_fp8(share, base):
    xs = sorted(C for n, C in base if n == 1 and (1, C) in share)
    bf = [base[(1, C)] for C in xs]
    f8 = [share[(1, C)] for C in xs]
    fig, ax = setup()
    ax.plot(xs, bf, "o-", color=GREY, zorder=3)
    ax.plot(xs, f8, "o-", color=BLUE, zorder=3)
    ax.text(xs[-2], bf[-2] + 120, "bf16 cache", color=GREY, fontsize=7, ha="right")
    ax.text(170000, 880, "FP8 cache", color=BLUE, fontsize=7)
    for C, a, b in zip(xs, bf, f8):
        if C >= 65536:
            ax.annotate(f"−{1 - b / a:.0%}", (C, b), xytext=(0, -11), textcoords="offset points",
                        ha="center", fontsize=7)
    ax.set_ylim(0, max(bf) * 1.12)
    ax.xaxis.set_major_formatter(ktok)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}"))
    ax.set_xlabel("tokens of history already cached")
    ax.set_ylabel("energy per cached call\n(J, measured)")
    save(fig, "fig_fp8.pdf")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_step()
    st = append_stats(FULL)
    fig_factor(st)
    fig_split(st)
    share = plot_share.hit_per_call(plot_share.load(SHARE))
    base = plot_share.hit_per_call(plot_share.load(BASE))
    fig_sharing(share)
    fig_fp8(share, base)
