"""Pass/fail checklist for a smoke-test run: is everything the real run depends on working?

usage: python smoke_check.py results/smoke_xxx.jsonl     (exit code 1 if any check fails)
"""
import json
import sys
from statistics import median


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    meta = json.load(open(path + ".meta.json"))
    results = []

    def check(name, ok, detail, warn_only=False):
        results.append(("PASS" if ok else ("WARN" if warn_only else "FAIL"), name, detail))

    dev = meta.get("device") or {}
    check("GPU power readings", bool(dev), f"{dev.get('n_gpus_measured')} x {dev.get('gpu_name')}, "
          f"limit {dev.get('power_limit_W')} W" if dev else "no device info: the NVML sampler did not start")
    upd = meta.get("energy_counter_update_s")
    check("energy counter update rate", upd is not None and upd <= 0.2,
          f"every {upd} s" if upd is not None else "counter never changed during idle",
          warn_only=upd is not None)
    idle = meta.get("idle_W") or {}
    check("idle power", bool(idle) and all(v > 0 for v in idle.values()),
          ", ".join(f"{k} {v:.0f} W" for k, v in idle.items()) or "none measured")

    modes = {r["mode"] for r in rows}
    for m in ("sweep", "append", "append_window", "conc", "conc_window", "agent", "session"):
        check(f"mode '{m}' produced rows", m in modes, f"{sum(r['mode'] == m for r in rows)} rows")

    calls = [r for r in rows if r.get("prefill_J")]
    pos = [r for r in calls if sum(r["prefill_J"].values()) > 0]
    check("per-call energy is positive", calls and len(pos) == len(calls), f"{len(pos)} of {len(calls)} calls")
    wins = [r for r in rows if "window_J" in r]
    check("window energy is positive", wins and all(sum(r["window_J"].values()) > 0 for r in wins),
          f"{len(wins)} windows")

    exp = [r for r in rows if r.get("expected_cached", 0) >= 64]
    reported = [r for r in exp if r.get("server_cached_tokens")]
    check("server reports cached tokens", bool(reported),
          f"{len(reported)} of {len(exp)} expected hits have a count"
          + ("" if reported else "; analysis will fall back to expected counts"), warn_only=True)
    if reported:
        ratios = [r["server_cached_tokens"] / r["expected_cached"] for r in reported]
        check("cached counts match expectation", 0.9 <= median(ratios) <= 1.1, f"median ratio {median(ratios):.3f}")
    fresh = [r for r in rows if r.get("expected_cached", 1) == 0 and r.get("prompt_tokens", 0) >= 1024]
    if fresh and exp:
        per_tok = median(r["ttft_s"] / r["prompt_tokens"] for r in fresh)
        mostly = [r for r in exp if r["expected_cached"] >= 0.75 * r["prompt_tokens"]]
        fast = sum(r["ttft_s"] < 0.6 * per_tok * r["prompt_tokens"] for r in mostly)
        check("cache hits are fast (timing)", mostly and fast >= 0.8 * len(mostly),
              f"{fast} of {len(mostly)} hits with 75%+ cached started in under 60% of a fresh read's time")

    cap = meta["args"].get("kv_capacity")
    check("KV cache capacity known", bool(cap), f"{cap:,} tokens" if cap else
          "unknown: conc mode will assume the context limit and skip most positions", warn_only=True)

    states = [v for r in rows if r.get("device_state") for v in r["device_state"].values()]
    check("GPU temperature and clock logged", states and "temp_C" in states[0],
          f"{len(states)} readings" if states else "none")
    if states and "temp_C" in states[0]:
        thr = sum(1 for v in states if v.get("throttle_bits", 0) & ~0x1)
        check("no throttling", thr == 0, f"{thr} of {len(states)} readings with a throttle reason; "
              f"max {max(v['temp_C'] for v in states)} C", warn_only=True)

    width = max(len(n) for _, n, _ in results)
    for status, name, detail in results:
        print(f"[{status}] {name:<{width}}  {detail}")
    fails = sum(s == "FAIL" for s, _, _ in results)
    print(f"\n{'SMOKE TEST PASSED' if not fails else f'SMOKE TEST FAILED ({fails} checks)'}"
          f"{'' if not fails else ' - paste this output to Claude before the full run'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
