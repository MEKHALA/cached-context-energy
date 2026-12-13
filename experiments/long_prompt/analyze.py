"""Summarise a run_exp.py results file into tables (printed and saved as <file>.summary.md).

  1. sweep:   cost of reading a fresh prompt, by length
  A. append:  cache hit vs miss at fixed context positions, and the implied cache-read factor
  B. conc:    the same with N sessions served at once (N = 1 taken from append mode)
  2. agent:   per-turn prefill cost, cached vs cache-busted
  3. session: whole-session energy and time, cached vs busted
  4. session windows: one continuous measurement per session
  W. water:   the energy figures above as estimated water (water.py)

Energy is the sum over measured components (GPUs on nvml; CPU+GPU+ANE on mac),
raw (not idle-subtracted), matching how ML.ENERGY reports GPU energy. The
`active` columns subtract idle power. With --power none only timing is shown.

usage: python analyze.py results.jsonl
"""
import json
import sys
from collections import defaultdict
from statistics import median

import water


CACHE_SOURCE = {"server": True}  # set in main(): does the server report cached-token counts?
APPEND_STATS = {}  # filled by append_section(), reused by water_section()


def cached(r):
    """Cached prompt tokens for a call: the server's count if it reports them (then a missing value
    means zero), otherwise the count expected from how the prompts were built."""
    if CACHE_SOURCE["server"] or "expected_cached" not in r:
        return r.get("server_cached_tokens") or 0
    return r["expected_cached"]


def tot(d):
    return sum(d.values()) if d else None


def fmt(x, nd=2):
    if x is None:
        return "-"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.{nd}f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def med(rows, f):
    vals = [f(r) for r in rows]
    vals = [v for v in vals if v is not None]
    return median(vals) if vals else None


def append_section(rows, has_energy):
    """Cache hit vs miss at fixed positions. Uses idle-subtracted (active) energy throughout,
    since the question is the marginal cost of a call. Hit cost per call comes from the
    continuous window over the K hits, which stays accurate when single calls are very short."""
    miss = [r for r in rows if r["mode"] == "append" and r["condition"] == "miss"]
    if not miss:
        return []
    hits = [r for r in rows if r["mode"] == "append" and r["condition"] == "hit"]
    wins = [r for r in rows if r["mode"] == "append_window"]
    if has_energy:
        call = lambda r: tot(r["prefill_active_J"]) + tot(r["decode_active_J"])
        pre = lambda r: tot(r["prefill_active_J"])
        win = lambda r: tot(r["window_active_J"]) / r["n_calls"]
        unit = "J"
    else:
        call = lambda r: r["ttft_s"] + r["decode_s"]
        pre = lambda r: r["ttft_s"]
        win = lambda r: r["busy_s"] / r["n_calls"]
        unit = "s"
    stats = {}
    for C in sorted({r["position"] for r in miss}):
        m = [r for r in miss if r["position"] == C]
        h = [r for r in hits if r["position"] == C]
        w = [r for r in wins if r["position"] == C]
        stats[C] = {"miss_tok": med(m, lambda r: r["prompt_tokens"]), "miss_call": med(m, call),
                    "miss_pre": med(m, pre), "hit_cached": med(h, cached),
                    "hit_new": med(h, lambda r: r["prompt_tokens"] - cached(r)),
                    "hit_call": med(w, win), "hit_pre": med(h, pre)}
    if has_energy:
        APPEND_STATS.update(stats)
    base = stats.get(0)
    out = []
    for C, st in stats.items():
        ratio = st["hit_call"] / st["miss_call"] if st["hit_call"] and st["miss_call"] else None
        carry = carry_pre = None
        if base and C > 0 and st["miss_pre"]:
            carry = (st["hit_call"] - base["hit_call"]) / st["miss_pre"]
            carry_pre = (st["hit_pre"] - base["hit_pre"]) / st["miss_pre"]
        cached_s = "-" if st["hit_cached"] is None else f"{st['hit_cached']:,.0f}"
        out.append([f"{C:,}", f"{st['miss_tok']:,.0f}", fmt(st["miss_pre"]), fmt(st["miss_call"]),
                    cached_s, fmt(st["hit_new"], 0), fmt(st["hit_pre"]), fmt(st["hit_call"]),
                    fmt(ratio, 3), fmt(carry, 3), fmt(carry_pre, 3)])
    return ["## A. Cache hit vs miss at fixed context positions (medians, active energy)", "",
            f"Miss: one call reading the context fresh. Hit: a call adding ~1k new tokens on top of the "
            f"cached context (per-call value from the continuous window over the hits). Units: {unit}.", "",
            "**Cache-read factor** = (hit call at C - hit call at C=0) / (fresh read of C). It is the extra energy "
            "that C tokens of cached context add to a call, as a fraction of reading them fresh. "
            "Agent footprint estimates assume 0.10, from API prices. The prefill-only column ignores the "
            "context's effect on writing the reply.", "",
            table(["position C", "miss prompt tok", "miss prefill", "miss call", "hit cached tok", "hit new tok",
                   "hit prefill", "hit call", "hit / miss call", "cache-read factor", "factor, prefill only"],
                  out), ""]


def conc_section(rows, has_energy):
    """Per-call energy with N simultaneous sessions, from one window per phase (idle subtracted).
    Overlapping calls can't be split into prefill and decode, so the factor here is symmetric:
    (hit(C) - hit(0)) / (miss(C) - miss(0)), the context-driven extra cost of a hit over that of a miss."""
    conc_w = [r for r in rows if r["mode"] == "conc_window"]
    if not conc_w:
        return []
    per_call = lambda r: tot(r["window_active_J"]) / r["n_calls"]
    cells = defaultdict(dict)  # (N, C) -> stats
    for r in [r for r in rows if r["mode"] == "append" and r["condition"] == "miss"]:
        cells[(1, r["position"])].setdefault("miss", []).append(
            tot(r["prefill_active_J"]) + tot(r["decode_active_J"]) if has_energy else None)
    for r in [r for r in rows if r["mode"] == "append_window"]:
        cells[(1, r["position"])].setdefault("hit", []).append(per_call(r) if has_energy else None)
    share = lambda r: cached(r) / r["prompt_tokens"]
    for r in [r for r in rows if r["mode"] == "append" and r["condition"] == "hit"]:
        cells[(1, r["position"])].setdefault("ttft", []).append(r["ttft_s"])
        cells[(1, r["position"])].setdefault("share", []).append(share(r))
    for r in conc_w:
        cells[(r["n_conc"], r["position"])].setdefault(r["condition"], []).append(
            per_call(r) if has_energy else None)
    for r in [r for r in rows if r["mode"] == "conc" and r["condition"] == "hit"]:
        cells[(r["n_conc"], r["position"])].setdefault("ttft", []).append(r["ttft_s"])
        cells[(r["n_conc"], r["position"])].setdefault("share", []).append(share(r))
    m = lambda xs: median([x for x in xs if x is not None]) if xs and any(x is not None for x in xs) else None
    out = []
    for N, C in sorted(cells):
        st, base = cells[(N, C)], cells.get((N, 0), {})
        miss, hit, ttft = m(st.get("miss", [])), m(st.get("hit", [])), m(st.get("ttft", []))
        sh = st.get("share", [])
        # at C = 0 most of each prompt is the new append, so "mostly cached" doesn't apply
        hit_rate = sum(x > 0.5 for x in sh) / len(sh) if sh and C > 0 else None
        factor = None
        if C > 0 and None not in (miss, hit, m(base.get("miss", [])), m(base.get("hit", []))):
            dm = miss - m(base["miss"])
            factor = (hit - m(base["hit"])) / dm if dm > 0 else None
        out.append([str(N), f"{C:,}", fmt(miss), fmt(hit), fmt(hit / miss if hit and miss else None, 3),
                    fmt(ttft, 3), "-" if hit_rate is None else f"{hit_rate:.0%}", fmt(factor, 3)])
    return ["## B. Simultaneous sessions (medians, active energy per call, J)", "",
            "N sessions share the GPU. Per-call energy is a phase window's energy divided by its calls. "
            "Symmetric cache-read factor = (hit(C) - hit(0)) / (miss(C) - miss(0)) at the same N. "
            "Positions that would overflow the GPU's cache memory at that N were skipped. "
            "'hits served from cache' is the share of hit calls with most of the prompt cached; "
            "below 100% means sessions evicted each other's caches.", "",
            table(["sessions N", "position C", "miss per call", "hit per call", "hit / miss",
                   "hit TTFT s", "hits served from cache", "cache-read factor (symmetric)"], out), ""]


def water_section(rows):
    """Per-call and per-session energy from the tables above, as estimated millilitres of water."""
    sess = [r for r in rows if r["mode"] == "session"]
    if not APPEND_STATS and not sess:
        return []
    scen = list(water.SCENARIOS)
    out = []
    for C, st in sorted(APPEND_STATS.items()):
        for label, j in (("uncached call (miss)", st["miss_call"]), ("cached call (hit)", st["hit_call"])):
            out.append([f"{C:,}", label, fmt(j)] + [fmt(water.ml(j, s), 2) for s in scen])
    for cond in ("cached", "bust"):
        g = [sum(r["window_active_J"].values()) for r in sess if r["condition"] == cond]
        if g:
            j = median(g)
            out.append(["whole session", f"agent session, {cond}", fmt(j)] + [fmt(water.ml(j, s), 1) for s in scen])
    return ["## W. Estimated water (mL, active energy)", ""] + water.factors_note() + ["",
            table(["context C", "what", "energy J"] + [f"water mL, {s}" for s in scen], out), ""]


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    has_energy = any(r.get("prefill_J") or r.get("window_J") for r in rows)
    calls = [r for r in rows if "server_cached_tokens" in r]
    CACHE_SOURCE["server"] = any(r.get("server_cached_tokens") for r in calls)
    parts = [f"# Long-prompt results: `{path}`", ""]
    if calls and not CACHE_SOURCE["server"]:
        parts += ["_The server reported no cached-token counts, so cached tokens below are the values expected "
                  "from how the prompts were built. Check `diagnose.py` for timing evidence that the cache worked._", ""]

    sweep = [r for r in rows if r["mode"] == "sweep"]
    if sweep:
        by = defaultdict(list)
        for r in sweep:
            by[r["target_len"]].append(r)
        out = []
        for L in sorted(by):
            g = by[L]
            ptok = med(g, lambda r: r["prompt_tokens"])
            ttft = med(g, lambda r: r["ttft_s"])
            pj = med(g, lambda r: tot(r["prefill_J"]))
            pa = med(g, lambda r: tot(r["prefill_active_J"]))
            dj = med(g, lambda r: tot(r["decode_J"]) / r["output_tokens"] if r["decode_J"] else None)
            out.append([f"{L:,}", str(len(g)), f"{ptok:,.0f}", fmt(ttft, 3),
                        fmt(ptok / ttft / 1000, 1),
                        fmt(pj), fmt(pj / ptok * 1000 if pj else None, 3),
                        fmt(pa / ptok * 1000 if pa else None, 3), fmt(dj, 3)])
        parts += ["## 1. Fresh prompts by length (medians)", "",
                  table(["target", "n", "prompt tok", "TTFT s", "k tok/s", "prefill J",
                         "J per 1k prompt tok", "active J per 1k", "decode J per out tok"], out), ""]

    parts += append_section(rows, has_energy)
    parts += conc_section(rows, has_energy)

    agent = [r for r in rows if r["mode"] == "agent"]
    if agent:
        by = defaultdict(lambda: defaultdict(list))
        for r in agent:
            by[r["turn"]][r["condition"]].append(r)
        out = []
        turns = sorted(by)
        if len(turns) > 24:  # long sessions: show about 20 evenly spaced turns
            step = len(turns) / 20
            turns = sorted({turns[int(i * step)] for i in range(20)} | {turns[-1]})
        for k in turns:
            c, b = by[k]["cached"], by[k]["bust"]
            ptok = med(c + b, lambda r: r["prompt_tokens"])
            hit = med(c, cached)
            tc, tb = med(c, lambda r: r["ttft_s"]), med(b, lambda r: r["ttft_s"])
            jc, jb = med(c, lambda r: tot(r["prefill_J"])), med(b, lambda r: tot(r["prefill_J"]))
            ratio = (jc / jb) if (jc and jb) else (tc / tb if tc and tb else None)
            out.append([str(k), f"{ptok:,.0f}", "-" if hit is None else f"{hit:,.0f}",
                        fmt(tc, 3), fmt(tb, 3), fmt(jc), fmt(jb), fmt(ratio, 3)])
        parts += ["## 2. Agent turns: prefill, cached vs cache-busted (medians)", "",
                  "Ratio is cached / busted prefill energy (or TTFT when no energy was measured). "
                  "Busted sessions stop at --bust-max, so later turns have no busted value.", "",
                  table(["turn", "prompt tok", "cached tok", "TTFT cached", "TTFT busted",
                         "prefill J cached", "prefill J busted", "ratio"], out), ""]

        sess = defaultdict(lambda: defaultdict(float))
        for r in agent:
            s = sess[(r["condition"], r["rep"])]
            s["time"] += r["ttft_s"] + r["decode_s"]
            s["prompt_tok"] += r["prompt_tokens"]
            s["out_tok"] += r["output_tokens"]
            s["max_ctx"] = max(s["max_ctx"], r["prompt_tokens"])
            if has_energy:
                s["prefill_J"] += tot(r["prefill_J"])
                s["decode_J"] += tot(r["decode_J"])
        out = []
        for cond in ("cached", "bust"):
            ss = [v for (c, _), v in sess.items() if c == cond]
            if not ss:
                continue
            m = lambda key: median(s[key] for s in ss)
            pj, dj = (m("prefill_J"), m("decode_J")) if has_energy else (None, None)
            out.append([cond, str(len(ss)), f"{m('max_ctx'):,.0f}", f"{m('prompt_tok'):,.0f}", fmt(m("time"), 1),
                        fmt(pj), fmt(dj), fmt(pj + dj if has_energy else None),
                        fmt((pj + dj) / m("out_tok") if has_energy else None, 3)])
        parts += ["## 3. Whole agent session (medians over repeats)", "",
                  table(["condition", "sessions", "max context", "prompt tok (sum over calls)", "time s",
                         "prefill J", "decode J", "total J", "J per output tok"], out), ""]

    sess_rows = [r for r in rows if r["mode"] == "session"]
    if sess_rows and has_energy:
        out = []
        for cond in ("cached", "bust"):
            g = [r for r in sess_rows if r["condition"] == cond]
            if g:
                out.append([cond, str(len(g)), fmt(median(r["window_s"] for r in g), 1),
                            f"{median(r['new_tokens'] if CACHE_SOURCE['server'] else r.get('new_tokens_expected', r['new_tokens']) for r in g):,.0f}",
                            fmt(median(sum(r["window_active_J"].values()) for r in g))])
        parts += ["## 4. Whole-session window (one continuous measurement, idle subtracted)", "",
                  "Robust when single calls are shorter than the energy counter's update interval.", "",
                  table(["condition", "sessions", "window s", "new prompt tok", "active J"], out), ""]

    if has_energy:
        parts += water_section(rows)
    if not has_energy:
        parts += ["_No energy measured (--power none): timing only._", ""]
    text = "\n".join(parts)
    print(text)
    with open(path + ".summary.md", "w") as f:
        f.write(text)


if __name__ == "__main__":
    main(sys.argv[1])
