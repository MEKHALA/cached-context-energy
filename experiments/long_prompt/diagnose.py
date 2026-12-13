"""Closer look at a run_exp.py results file: throttling check, prefill cost model, figure.

  python diagnose.py results/xxx.jsonl      -> prints report, writes xxx.diagnostics.png

Throttling: a call is flagged when its average power while reading the prompt
falls below 85% of the median for its own kind of call (fresh reads vs cached
calls, which normally run at somewhat lower power), among calls that read for
at least 0.5 s. Short calls
(< 0.5 s of prompt reading) are flagged as too short to measure well at the
sampler's resolution. Flagged calls are left out of the fit.

Cost model, fitted to unflagged calls:
    E_prefill = c0 + a * new_tokens + b * attention_pairs
where new_tokens are the prompt tokens not served from cache, and
attention_pairs = new * cached + new^2 / 2 (each new token attends to every
earlier token). So reading one more token at context position p costs a + b*p.
"""
import json
import sys

import numpy as np


def power(r):
    return sum(r["prefill_J"].values()) / r["ttft_s"]


def cache_check(rows, from_server):
    """Did the cache actually work? Compare the server's cached-token counts with what the prompts
    were built to share, and, independently, compare time to first token for hits vs fresh reads."""
    exp = [r for r in rows if r.get("expected_cached", 0) >= 64]
    if not exp:
        return
    print("cache check:")
    if from_server:
        ratios = [(r.get("server_cached_tokens") or 0) / r["expected_cached"] for r in exp]
        good = sum(0.9 <= x <= 1.1 for x in ratios)
        print(f"  server-reported cached tokens match the expected count (within 10%) on {good} of {len(exp)} "
              f"calls; median ratio {np.median(ratios):.3f}")
    else:
        print("  the server reported no cached-token counts; analysis uses expected counts")
    # timing evidence: a hit reads ~1k new tokens, so it should start far sooner than a fresh read of the same length
    fresh = [r for r in rows if r.get("expected_cached", 0) == 0 and r["condition"] in ("fresh", "miss", "bust")]
    if fresh:
        per_tok = np.median([r["ttft_s"] / r["prompt_tokens"] for r in fresh if r["prompt_tokens"] >= 1024])
        # only hits where most of the prompt should be cached can be expected to start much sooner
        mostly = [r for r in exp if r["expected_cached"] >= 0.75 * r["prompt_tokens"]]
        slow = [r for r in mostly if r["ttft_s"] > 0.6 * per_tok * r["prompt_tokens"]]
        print(f"  timing: {len(mostly) - len(slow)} of {len(mostly)} hits with 75%+ of the prompt cached started in "
              f"under 60% of the time a fresh read of that length takes" + ("" if not slow else
              f"; {len(slow)} look like cache misses (e.g. prompt {slow[0]['prompt_tokens']:,} tokens, "
              f"{slow[0]['ttft_s']:.2f} s)"))


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    sessions = [r for r in rows if r["mode"] == "session"]
    rows = [r for r in rows if r["mode"] in ("sweep", "append", "agent")]
    rows.sort(key=lambda r: r["t0"])
    from_server = any(r.get("server_cached_tokens") for r in rows)
    for r in rows:
        cached = (r.get("server_cached_tokens") or 0) if from_server or "expected_cached" not in r \
            else r["expected_cached"]
        r["cached"] = cached if cached >= 64 else 0
        r["new"] = r["prompt_tokens"] - r["cached"]
        r["E"] = sum(r["prefill_J"].values())
        r["W"] = power(r)
    refs = {}
    for kind in ("fresh", "cached"):
        ws = [r["W"] for r in rows if r["ttft_s"] >= 0.5 and bool(r["cached"]) == (kind == "cached")]
        refs[kind] = np.median(ws) if ws else None
    ref = refs["fresh"] or refs["cached"]
    for r in rows:
        kref = refs["cached" if r["cached"] else "fresh"] or ref
        r["flag"] = ("short" if r["ttft_s"] < 0.5 else
                     "throttled" if r["W"] < 0.85 * kref else "")

    cache_check(rows, from_server)

    good = [r for r in rows if not r["flag"]]
    if len(good) < 4:
        print(f"only {len(good)} of {len(rows)} calls read their prompt for 0.5 s or more; too few to fit the "
              f"prefill cost model, so the fit and figure are skipped (expected for the tiny smoke-test model)")
        return
    X = lambda rs: np.array([[1, r["new"] / 1e3, (r["new"] * r["cached"] + r["new"] ** 2 / 2) / 1e6]
                             for r in rs])
    coef, *_ = np.linalg.lstsq(X(good), np.array([r["E"] for r in good]), rcond=None)
    for r, p in zip(rows, X(rows) @ coef):
        r["model"] = p
    err = [abs(r["E"] / r["model"] - 1) for r in good]

    print("reference prompt-reading power: " +
          ", ".join(f"{k} {v:.1f} W" for k, v in refs.items() if v is not None))
    flagged = [r for r in rows if r["flag"]]
    print(f"flagged {len(flagged)} of {len(rows)} calls:")
    for r in flagged:
        print(f"  {r['flag']:9} {r['mode']}/{r['condition']} rep={r['rep']} turn={r.get('turn', '-')} "
              f"prompt={r['prompt_tokens']} {r['W']:.1f} W  measured {r['E']:.1f} J vs model {r['model']:.1f} J")
    print(f"\nfit on {len(good)} calls: E_prefill = {coef[0]:.2f} J + {coef[1]:.3f} J per 1k new tokens "
          f"+ {coef[2]:.4f} J per million attention pairs")
    print(f"fit error: median {np.median(err) * 100:.1f}%, max {max(err) * 100:.1f}%")
    a, b = coef[1] / 1e3, coef[2] / 1e6
    print("cost of reading one more token at context position p (mJ):")
    maxctx = max(r["prompt_tokens"] for r in rows)
    for p in (0, 4096, 16384, 65536, 131072):
        note = "" if p <= maxctx else "   (extrapolated beyond measured range)"
        print(f"  p={p:>7,}: {(a + b * p) * 1e3:7.2f}{note}")

    agent = [r for r in rows if r["mode"] == "agent"]
    if agent:
        print("\nagent session prefill energy, model-based (removes throttling), median over reps:")
        tot = {}
        for c in ("cached", "bust"):
            reps = sorted({r["rep"] for r in agent if r["condition"] == c})
            meas = [sum(r["E"] for r in agent if r["condition"] == c and r["rep"] == k) for k in reps]
            mod = [sum(r["model"] for r in agent if r["condition"] == c and r["rep"] == k) for k in reps]
            tot[c] = np.median(mod)
            print(f"  {c:6}: measured {np.median(meas):7.1f} J   model {np.median(mod):7.1f} J")
        print(f"  cached / bust = {tot['cached'] / tot['bust']:.3f} (model)")
    if sessions:
        print("\nwhole-session windows (active energy, idle subtracted; includes gaps and decode):")
        for r in sorted(sessions, key=lambda r: (r["condition"], r["rep"])):
            act = sum(r["window_active_J"].values())
            print(f"  {r['condition']:6} rep={r['rep']}: {act:8.1f} J over {r['window_s']:.0f} s, "
                  f"{r['new_tokens']:,} new prompt tokens")
    temps = [(r["t0"], v) for r in rows if r.get("device_state") for v in r["device_state"].values()
             if "temp_C" in v]
    if temps:
        t = [v["temp_C"] for _, v in temps]
        mhz = [v["sm_MHz"] for _, v in temps]
        thr = sum(1 for _, v in temps if v["throttle_bits"] & ~0x1)  # bit 0 = idle, not a throttle
        print(f"\nGPU at call start: {min(t)}-{max(t)} C, SM clock {min(mhz)}-{max(mhz)} MHz, "
              f"{thr} of {len(temps)} readings with a throttle reason set")

    plot(path, rows, ref, coef)


def plot(path, rows, ref, coef):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8984"
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "figure.facecolor": "#fcfcfb",
                         "axes.facecolor": "#fcfcfb"})
    color = {"cached": BLUE, "bust": ORANGE, "fresh": GREY}
    name = {"cached": "agent, cached", "bust": "agent, cache busted", "fresh": "fresh sweep"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    t0 = rows[0]["t0"]

    ax = axs[0]
    kinds = {"fresh": ("fresh", "miss"), "cached": ("cached", "hit"), "bust": ("bust",)}
    kind_name = {"fresh": "fresh read (sweep, append miss)", "cached": "cached call (agent, append hit)",
                 "bust": "agent, cache busted"}
    for c, conds in kinds.items():
        rs = [r for r in rows if r["condition"] in conds]
        for flagged in (False, True):
            sel = [r for r in rs if bool(r["flag"]) == flagged]
            ax.scatter([r["t0"] - t0 for r in sel], [r["W"] for r in sel], s=26,
                       facecolors="none" if flagged else color[c], edgecolors=color[c],
                       linewidths=1.2, label=kind_name[c] if not flagged and rs else None, zorder=3)
    ax.axhline(0.85 * ref, color=INK2, lw=1, ls="--")
    ax.text(ax.get_xlim()[0], 0.85 * ref, "  throttle threshold (fresh reads)", va="bottom", color=INK2, fontsize=8)
    ax.set(title="Power while reading the prompt", xlabel="seconds since start", ylabel="watts")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="lower left")

    ax = axs[1]
    agent = [r for r in rows if r["mode"] == "agent"]
    for c in ("cached", "bust"):
        rs = [r for r in agent if r["condition"] == c]
        for flagged in (False, True):
            sel = [r for r in rs if bool(r["flag"]) == flagged]
            ax.scatter([r["prompt_tokens"] / 1e3 for r in sel], [r["E"] for r in sel], s=26,
                       facecolors="none" if flagged else color[c], edgecolors=color[c],
                       linewidths=1.2, zorder=3,
                       label=(name[c] if not flagged else None))
        line = sorted((r["prompt_tokens"] / 1e3, r["model"]) for r in rs)
        ax.plot(*zip(*line), color=color[c], lw=2, alpha=0.6)
    ax.scatter([], [], s=26, facecolors="none", edgecolors=INK2, label="flagged (hollow)")
    ax.set(title="Prompt-reading energy per agent call", xlabel="context length (k tokens)",
           ylabel="joules")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left")

    ax = axs[2]
    a, b = coef[1] / 1e3, coef[2] / 1e6
    maxctx = max(r["prompt_tokens"] for r in rows)
    p = np.linspace(0, maxctx, 100)
    ax.plot(p / 1e3, (a + b * p) * 1e3, color=INK, lw=2)
    cr = [r for r in rows if r["condition"] in ("cached", "hit") and r["cached"] and not r["flag"]]
    ax.scatter([(r["cached"] + r["new"] / 2) / 1e3 for r in cr],
               [(r["E"] - coef[0]) / r["new"] * 1e3 for r in cr], s=26, color=BLUE, zorder=3,
               label="cached calls: agent and append (per new token)")
    ax.set(title="Cost of one new token, by context position",
           xlabel="context position (k tokens)", ylabel="millijoules per token")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    out = path.replace(".jsonl", "") + ".diagnostics.png"
    fig.savefig(out, dpi=160)
    print(f"\nfigure: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
