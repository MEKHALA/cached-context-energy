"""Is the experiment worth running in full? A plain readout from a pilot run (PILOT=1 bash run_gpu.sh).

usage: python pilot_check.py results/pilot_xxx.jsonl [min_long_context]   (default 16384)

For each context position C it reports the cache-read factor (as in analyze.py, idle-subtracted),
how much the K hit calls at that position vary, and the resulting uncertainty on the factor.
Then it says, in plain terms, whether the readings are precise enough, whether the factor is
clearly different from the 10% price-based assumption, and how many repeats the full run needs.
"""
import json
import math
import sys
from statistics import mean, median, stdev

ASSUMED = 0.10      # the price-derived assumption the paper tests
TARGET_REL_SE = 0.10  # aim: factor known to within about +-10% of its value (one standard error)


def tot(d):
    return sum(d.values()) if d else 0.0


def main(path, min_long=16384):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    meta = json.load(open(path + ".meta.json"))
    miss = [r for r in rows if r["mode"] == "append" and r["condition"] == "miss"]
    hits = [r for r in rows if r["mode"] == "append" and r["condition"] == "hit"]
    wins = [r for r in rows if r["mode"] == "append_window"]
    if not miss or not hits or not any(r["prefill_J"] for r in miss):
        print("No append-mode energy data in this file; nothing to judge.")
        return 1

    call = lambda r: tot(r["prefill_active_J"]) + tot(r["decode_active_J"])
    pos = sorted({r["position"] for r in miss})
    st = {}
    for C in pos:
        h = [call(r) for r in hits if r["position"] == C]
        w = [tot(r["window_active_J"]) / r["n_calls"] for r in wins if r["position"] == C]
        m_pre = [tot(r["prefill_active_J"]) for r in miss if r["position"] == C]
        st[C] = {"hit_mean": mean(w) if w else mean(h),
                 "hit_se": stdev(h) / math.sqrt(len(h)) if len(h) > 1 else float("nan"),
                 "hit_cv": stdev(h) / mean(h) if len(h) > 1 and mean(h) > 0 else float("nan"),
                 "percall_vs_window": (mean(h) / mean(w)) if w and mean(w) > 0 else float("nan"),
                 "miss_pre": median(m_pre), "n_hits": len(h)}

    upd = meta.get("energy_counter_update_s")
    dev = meta.get("device") or {}
    print(f"Pilot readout: {dev.get('n_gpus_measured', '?')} x {dev.get('gpu_name', '?')}, "
          f"model {meta['args'].get('model')}, energy counter updates every {upd} s\n")
    print(f"{'context C':>10} {'fresh read J':>13} {'hit call J':>11} {'hit spread':>11} "
          f"{'cache-read factor':>18} {'+-':>7} {'vs 10%':>14}")

    base = st.get(0)
    verdicts = []
    for C in pos:
        s = st[C]
        line = f"{C:>10,} {s['miss_pre']:>13.1f} {s['hit_mean']:>11.2f} {s['hit_cv']:>10.0%}"
        if C == 0 or not base or s["miss_pre"] <= 0:
            print(line + f" {'(baseline)' if C == 0 else '-':>18}")
            continue
        f = (s["hit_mean"] - base["hit_mean"]) / s["miss_pre"]
        se = math.sqrt(s["hit_se"] ** 2 + base["hit_se"] ** 2) / s["miss_pre"]
        if abs(f - ASSUMED) > 2 * se:
            vs = "higher" if f > ASSUMED else "lower"
        else:
            vs = "can't tell"
        print(line + f" {f:>18.3f} {se:>7.3f} {vs:>14}")
        verdicts.append((C, f, se, vs))

    print("\nWhat this means")
    long = [v for v in verdicts if v[0] >= min_long]
    if not long:
        print(f"- No positions of {min_long // 1024}k or more were measured, so this can't judge the "
              f"long-context question.")
        return 0

    # 1. precision: judged on the typical position, with the worst one named
    rel = {C: (se / abs(f) if f else float("inf")) for C, f, se, _ in long}
    typical = median(rel.values())
    worst_C = max(rel, key=rel.get)
    detail = f" (worst: {rel[worst_C]:.0%} at {worst_C // 1024}k)" if len(rel) > 1 else ""
    if typical <= TARGET_REL_SE:
        print(f"- Precision: good. From one repeat, the factor is typically known to within {typical:.0%} "
              f"of its value{detail}.")
    elif typical <= 0.3:
        print(f"- Precision: usable but loose, typically {typical:.0%} of the factor's value{detail}. "
              f"More repeats will tighten it.")
    else:
        print(f"- Precision: poor, typically {typical:.0%} of the factor's value{detail}. Readings vary too much "
              f"relative to the effect; change the design before the full run (more hit calls per window, "
              f"or longer outputs).")
    n_needed = max(1, math.ceil((typical / TARGET_REL_SE) ** 2))
    print(f"- Repeats: about {n_needed} repeat(s) per position would bring the typical uncertainty to about "
          f"{TARGET_REL_SE:.0%} of the factor. The full run is set to 3"
          + (f"; set REPEATS={n_needed} to reach that." if n_needed > 3 else ", which is enough."))

    # 2. meter sanity
    agree = [s["percall_vs_window"] for C, s in st.items() if not math.isnan(s["percall_vs_window"])]
    if agree:
        off = max(abs(a - 1) for a in agree)
        print(f"- Meter consistency: per-call readings and the continuous window agree within {off:.0%}"
              + ("." if off <= 0.1 else "; that's a large gap, so trust the window figures and check "
                                         "the counter update rate."))

    # 3. the answer
    fs = ", ".join(f"{f:.3f} at {C // 1024}k" for C, f, _, _ in long)
    sides = {vs for _, _, _, vs in long}
    if sides == {"can't tell"}:
        print(f"- Result: the factor ({fs}) is not distinguishable from 10% at this precision. Still a "
              f"publishable confirmation if the full run tightens it; the paper would then lead with how the "
              f"cost grows with context and with shared GPUs.")
    elif "higher" in sides and "lower" in sides:
        print(f"- Result: the factor ({fs}) sits clearly above 10% at some context sizes and clearly below at "
              f"others, so a single 10% figure is the wrong description. That is a finding in itself.")
    elif "higher" in sides:
        clear = ", ".join(f"{C // 1024}k" for C, _, _, vs in long if vs == "higher")
        print(f"- Result: the factor ({fs}) is at or above the 10% assumption, clearly above it at {clear}. "
              f"Agent energy estimates that use 10% would undercount the cost of cached history.")
    else:
        clear = ", ".join(f"{C // 1024}k" for C, _, _, vs in long if vs == "lower")
        print(f"- Result: the factor ({fs}) is at or below the 10% assumption, clearly below it at {clear}. "
              f"Agent energy estimates that use 10% would overcount the cost of cached history.")
    trend = long[-1][1] - long[0][1]
    print(f"- Trend: from {long[0][0] // 1024}k to {long[-1][0] // 1024}k the factor changes by {trend:+.3f}"
          + (" (grows with context)." if trend > 2 * long[-1][2] else
             " (shrinks with context)." if trend < -2 * long[-1][2] else " (no clear trend at this precision)."))
    print("- Caveat: one repeat of each fresh read; the full run's repeats will show how much those vary too.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16384))
