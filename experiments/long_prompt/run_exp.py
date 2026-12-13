"""Long-prompt energy experiment: what does reading a long context cost, fresh vs cached?

Talks to any OpenAI-compatible /v1/completions server (vLLM on a GPU box,
mlx_lm.server on a Mac), sends one request at a time, and measures energy over
each request with a power sampler (see power.py). Time to first token splits
each request into prefill (reading the prompt) and decode (writing the answer).

Modes (default: all three). Shapes follow real coding-agent traces (TraceLab, arXiv
2606.30560: about 860 new tokens and 250 output tokens per step, cached prefixes of 100k+).
  sweep   Fresh prompts of increasing length. Every prompt starts with a unique
          tag, so no cache can help. Gives cost of reading N tokens from scratch.
  append  Cache hit vs miss at fixed context positions C. For each C: one "miss"
          call that reads C tokens fresh, then K "hit" calls that each append
          ~1k new tokens on top of the now-cached C and write a reply. One
          continuous energy window covers the K hits, so they stay measurable
          even when each is shorter than the GPU energy counter's update interval.
          This is the direct test of "a cache read costs X% of a fresh read".
  conc    The append test with N agent sessions running at once (--concurrency),
          as a provider would serve them. N sessions send their misses together,
          then each runs K hits back to back. Energy comes from one window per
          phase, divided by the calls in it; per-call energy can't be separated
          when calls overlap. Positions where N sessions wouldn't fit in the GPU's
          KV-cache memory (--kv-capacity) are skipped, since overflow would evict
          the caches being tested.
  agent   An agent-like session: a system block, then turns that each append a
          tool output and an assistant reply, up to the context limit. Conditions:
            cached  prefix is stable across calls, so the server's prefix cache can hit
            bust    a new unique tag at the very start of every call, so nothing is
                    reused (stopped at --bust-max, since re-reading 256k every turn is slow)
          The server keeps prefix caching ON throughout; the tag is what disables reuse.

Prompts that would not fit --max-model-len are skipped, so one set of defaults
works for a 64k and a 256k server.

Output: one JSON line per request in --out, plus a <out>.meta.json.
"""
import argparse
import json
import os
import platform
import random
import socket
import sys
import threading
import time
import urllib.request
import uuid

from power import make_sampler

WORDS = ("request handler cache token config build error retry status user record "
         "index query parse value result module import return client server batch "
         "update schema field table event queue worker timeout path file test").split()


class TextMaker:
    """Deterministic agent-like filler (code, logs, file listings) cut to exact token counts."""

    def __init__(self, tokenizer, seed):
        self.tok = tokenizer
        self.rng = random.Random(seed)

    def _line(self):
        r, w = self.rng, lambda: self.rng.choice(WORDS)
        kind = r.randrange(4)
        if kind == 0:
            return f"def {w()}_{w()}({w()}, {w()}={r.randrange(100)}):  # {w()} {w()}"
        if kind == 1:
            return (f"2026-10-15T{r.randrange(24):02d}:{r.randrange(60):02d}:{r.randrange(60):02d} "
                    f"{r.choice(['INFO', 'WARN', 'ERROR'])} {w()}.{w()}: {w()} {w()} id={r.randrange(10**6)}")
        if kind == 2:
            return f"src/{w()}/{w()}_{w()}.py  {r.randrange(10**5)} bytes"
        return f"    {w()} = {w()}.{w()}({w()}[{r.randrange(50)}]) + {r.random():.4f}"

    def text(self, n_tokens):
        lines, est = [], 0
        while est < n_tokens * 1.3 + 20:
            lines.append(self._line())
            est += 14
        ids = self.tok.encode("\n".join(lines), add_special_tokens=False)
        while len(ids) < n_tokens:
            lines += [self._line() for _ in range(50)]
            ids = self.tok.encode("\n".join(lines), add_special_tokens=False)
        return self.tok.decode(ids[:n_tokens])


def tag():
    return f"[session {uuid.uuid4().hex}]\n"


def complete(args, prompt):
    """Stream one completion. Returns timing, token counts and server usage."""
    body = {"model": args.served_model, "prompt": prompt, "max_tokens": args.max_tokens,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    if args.ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(args.url.rstrip("/") + "/v1/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    t_first, chunks, usage = None, 0, None
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                if ch.get("text"):
                    chunks += 1
                    if t_first is None:
                        t_first = time.time()
    t_end = time.time()
    return {"t0": t0, "t_first": t_first or t_end, "t_end": t_end,
            "stream_chunks": chunks, "usage": usage}


def measure(args, sampler, idle_W, prompt, n_prompt_tokens, **labels):
    state = sampler.snapshot() if hasattr(sampler, "snapshot") else None
    r = complete(args, prompt)
    time.sleep(args.settle)  # let sampler catch up past t_end
    pre = sampler.energy(r["t0"], r["t_first"])
    dec = sampler.energy(r["t_first"], r["t_end"])
    u = r["usage"] or {}
    details = u.get("prompt_tokens_details") or {}
    row = dict(labels)
    row.update({
        "prompt_tokens": n_prompt_tokens,
        "server_prompt_tokens": u.get("prompt_tokens"),
        "server_cached_tokens": details.get("cached_tokens"),
        "output_tokens": u.get("completion_tokens") or r["stream_chunks"],
        "ttft_s": r["t_first"] - r["t0"],
        "decode_s": r["t_end"] - r["t_first"],
        "prefill_J": pre,
        "decode_J": dec,
        "prefill_active_J": {c: pre[c] - idle_W[c] * (r["t_first"] - r["t0"]) for c in pre},
        "decode_active_J": {c: dec[c] - idle_W[c] * (r["t_end"] - r["t_first"]) for c in dec},
        "t0": r["t0"],
        "device_state": state,
    })
    time.sleep(args.gap)
    return row


def window_row(sampler, idle_W, t_start, calls, **labels):
    """One continuous energy window over a group of calls (gaps included, idle subtracted)."""
    t_stop = time.time()
    e = sampler.energy(t_start, t_stop)
    row = dict(labels)
    row.update({"n_calls": len(calls), "window_s": t_stop - t_start,
                "busy_s": sum(c["ttft_s"] + c["decode_s"] for c in calls),
                "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                "new_tokens": sum(c["prompt_tokens"] - (c["server_cached_tokens"] or 0) for c in calls),
                "new_tokens_expected": sum(c["prompt_tokens"] - c.get("expected_cached", 0) for c in calls),
                "output_tokens": sum(c["output_tokens"] for c in calls),
                "window_J": e,
                "window_active_J": {c: e[c] - idle_W[c] * (t_stop - t_start) for c in e},
                "t0": t_start})
    return row


def fits(args, n_prompt_tokens):
    return args.max_model_len is None or n_prompt_tokens + args.max_tokens + 64 <= args.max_model_len


def run_sweep(args, sampler, idle_W, tm, emit):
    task = "\n\nTask: summarize the material above in a few sentences.\nAnswer:"
    for rep in range(args.repeats):
        lengths = list(args.lengths)
        random.Random(rep).shuffle(lengths)
        for L in lengths:
            if not fits(args, L + 64):
                continue
            prompt = tag() + tm.text(L) + task
            n = len(tm.tok.encode(prompt))
            emit(measure(args, sampler, idle_W, prompt, n, mode="sweep", condition="fresh", expected_cached=0,
                         target_len=L, rep=rep))


def run_append(args, sampler, idle_W, tm, emit):
    span = args.append_k * (args.append_tokens + args.agent_reply + 40)
    positions = [C for C in args.positions if fits(args, C + span)]
    skipped = sorted(set(args.positions) - set(positions))
    if skipped:
        print("append: skipping positions that exceed --max-model-len:", skipped, flush=True)
    for rep in range(args.repeats):
        order = list(positions)
        random.Random(100 + rep).shuffle(order)
        for C in order:
            history = tag() + "System instructions and tool definitions:\n" + (tm.text(C) if C else "") + "\n"
            n = len(tm.tok.encode(history))
            emit(measure(args, sampler, idle_W, history, n, mode="append", condition="miss", expected_cached=0,
                         position=C, rep=rep, k=-1))
            t_start, calls = time.time(), []
            for k in range(args.append_k):
                prev_n = n  # what the server should already hold: the previous prompt
                history += f"\n<tool_output>\n{tm.text(args.append_tokens)}\n</tool_output>\n<assistant>\n"
                n = len(tm.tok.encode(history))
                row = measure(args, sampler, idle_W, history, n, mode="append", condition="hit",
                              expected_cached=prev_n,
                              position=C, rep=rep, k=k)
                calls.append(row)
                emit(row)
                history += tm.text(args.agent_reply) + "\n</assistant>\n"
            emit(window_row(sampler, idle_W, t_start, calls, mode="append_window",
                            condition="hit", position=C, rep=rep))


def kv_capacity_from_metrics(url):
    """Tokens of KV cache a vLLM server allocated, from its Prometheus /metrics page
    (the cache_config_info gauge carries num_gpu_blocks and block_size as labels). None if unavailable."""
    import re
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception:
        return None
    for line in text.splitlines():
        if "cache_config_info" in line and not line.startswith("#"):
            blocks = re.search(r'num_gpu_blocks="(\d+)"', line)
            size = re.search(r'block_size="(\d+)"', line)
            if blocks and size:
                return int(blocks.group(1)) * int(size.group(1))
    return None


def call_row(args, prompt, n, **labels):
    """One request with timing and token counts but no per-call energy (for overlapping calls)."""
    r = complete(args, prompt)
    u = r["usage"] or {}
    row = dict(labels)
    row.update({"prompt_tokens": n, "server_prompt_tokens": u.get("prompt_tokens"),
                "server_cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "output_tokens": u.get("completion_tokens") or r["stream_chunks"],
                "ttft_s": r["t_first"] - r["t0"], "decode_s": r["t_end"] - r["t_first"],
                "prefill_J": {}, "decode_J": {}, "t0": r["t0"]})
    return row


def run_parallel(jobs):
    """Run each job (a list of zero-arg callables run in order) in its own thread; return all rows."""
    rows, errors = [], []

    def worker(steps):
        try:
            for step in steps:
                rows.append(step())
        except Exception as e:  # keep other sessions going, report after
            errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(j,)) for j in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"{len(errors)} concurrent session(s) failed: {errors[0]}")
    return rows


def run_concurrent(args, sampler, idle_W, tm, emit):
    span = args.append_k * (args.append_tokens + args.agent_reply + 40)
    cap = args.kv_capacity or args.max_model_len
    if not args.kv_capacity:
        print("conc: --kv-capacity unknown, assuming the context limit as total cache room", flush=True)
    for N in args.concurrency:
        positions = [C for C in args.conc_positions
                     if fits(args, C + span) and (cap is None or N * (C + span + args.max_tokens) <= 0.9 * cap)]
        skipped = sorted(set(args.conc_positions) - set(positions))
        if skipped:
            print(f"conc N={N}: skipping positions that would overflow cache memory: {skipped}", flush=True)
        for rep in range(args.conc_repeats):
            order = list(positions)
            random.Random(200 + rep + N).shuffle(order)
            for C in order:
                # pre-build every prompt: the text generator isn't thread-safe
                sessions = []
                for i in range(N):
                    h = tag() + "System instructions and tool definitions:\n" + (tm.text(C) if C else "") + "\n"
                    steps = [(h, len(tm.tok.encode(h)))]
                    for _ in range(args.append_k):
                        h += f"\n<tool_output>\n{tm.text(args.append_tokens)}\n</tool_output>\n<assistant>\n"
                        steps.append((h, len(tm.tok.encode(h))))
                        h += tm.text(args.agent_reply) + "\n</assistant>\n"
                    sessions.append(steps)
                lab = dict(mode="conc", position=C, n_conc=N, rep=rep)
                t_start = time.time()
                misses = run_parallel([[lambda i=i: call_row(args, *sessions[i][0], condition="miss",
                                                             expected_cached=0,
                                                             session=i, k=-1, **lab)] for i in range(N)])
                time.sleep(args.settle)
                for r in misses:
                    emit(r)
                emit(window_row(sampler, idle_W, t_start, misses, mode="conc_window", condition="miss",
                                position=C, n_conc=N, rep=rep))
                time.sleep(args.gap)
                t_start = time.time()
                hits = run_parallel([[lambda i=i, k=k: call_row(args, *sessions[i][k + 1], condition="hit",
                                                                expected_cached=sessions[i][k][1],
                                                                session=i, k=k, **lab)
                                      for k in range(args.append_k)] for i in range(N)])
                time.sleep(args.settle)
                for r in hits:
                    emit(r)
                emit(window_row(sampler, idle_W, t_start, hits, mode="conc_window", condition="hit",
                                position=C, n_conc=N, rep=rep))
                time.sleep(args.gap)


def build_session(tm, args):
    """Pre-generate a session's pieces so both conditions see identical content."""
    system = "System instructions and tool definitions:\n" + tm.text(args.agent_start) + "\n"
    turns = []
    total = args.agent_start
    agent_max = args.agent_max or (args.max_model_len - args.max_tokens - 512 if args.max_model_len else 131072)
    while total + args.agent_step + args.agent_reply <= agent_max:
        turns.append((tm.text(args.agent_step), tm.text(args.agent_reply)))
        total += args.agent_step + args.agent_reply
    return system, turns


def run_agent(args, sampler, idle_W, tm, emit):
    for rep in range(args.agent_repeats):
        system, turns = build_session(tm, args)
        conds = list(args.agent_conditions)
        random.Random(rep).shuffle(conds)
        for cond in conds:
            session_tag = tag()
            history = system
            t_start, calls, prev_n = time.time(), [], 0
            for k, (tool_out, reply) in enumerate(turns):
                history += f"\n<tool_output>\n{tool_out}\n</tool_output>\n<assistant>\n"
                head = session_tag if cond == "cached" else tag()
                prompt = head + history
                n = len(tm.tok.encode(prompt))
                if (cond == "bust" and n > args.bust_max) or not fits(args, n):
                    break
                row = measure(args, sampler, idle_W, prompt, n, mode="agent", condition=cond,
                              expected_cached=prev_n if cond == "cached" else 0,
                              rep=rep, turn=k, n_turns=len(turns))
                calls.append(row)
                emit(row)
                prev_n = n
                history += reply + "\n</assistant>\n"
            # One continuous window over the whole session. Per-call windows can be shorter
            # than the energy counter's update interval on a fast GPU; this one is not.
            emit(window_row(sampler, idle_W, t_start, calls, mode="session", condition=cond, rep=rep))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True, help="HF id or path, used for the tokenizer")
    p.add_argument("--served-model", help="model name the server expects (default: --model)")
    p.add_argument("--power", choices=["nvml", "mac", "none"], default="none")
    p.add_argument("--mode", nargs="+", choices=["sweep", "append", "conc", "agent"],
                   default=["sweep", "append", "conc", "agent"])
    p.add_argument("--max-model-len", type=int, help="server context limit; longer prompts are skipped")
    p.add_argument("--lengths", type=int, nargs="+",
                   default=[1024, 4096, 16384, 32768, 65536, 131072, 196608, 253952])
    p.add_argument("--repeats", type=int, default=3, help="repeats for sweep and append")
    p.add_argument("--max-tokens", type=int, default=256, help="output tokens per call (trace P50 about 250)")
    p.add_argument("--ignore-eos", action="store_true", help="force exactly --max-tokens (vLLM)")
    p.add_argument("--positions", type=int, nargs="+",
                   default=[0, 4096, 16384, 32768, 65536, 131072, 196608, 245760],
                   help="append mode: cached context sizes to test")
    p.add_argument("--append-k", type=int, default=8, help="append mode: hit calls per position")
    p.add_argument("--append-tokens", type=int, default=1024, help="new tokens per hit call (trace P50 about 860)")
    p.add_argument("--concurrency", type=int, nargs="+", default=[4, 16],
                   help="conc mode: numbers of simultaneous sessions (N=1 is the append mode)")
    p.add_argument("--conc-positions", type=int, nargs="+", default=[0, 16384, 65536, 131072])
    p.add_argument("--conc-repeats", type=int, default=2)
    p.add_argument("--kv-capacity", type=int, help="tokens the server's KV cache can hold (from the vLLM log)")
    p.add_argument("--agent-start", type=int, default=16384, help="tokens in the system block")
    p.add_argument("--agent-step", type=int, default=1024, help="tool-output tokens added per turn")
    p.add_argument("--agent-reply", type=int, default=256, help="assistant tokens added per turn")
    p.add_argument("--agent-max", type=int, help="largest context (default: just under --max-model-len)")
    p.add_argument("--agent-repeats", type=int, default=1)
    p.add_argument("--agent-conditions", nargs="+", choices=["cached", "bust"], default=["cached", "bust"])
    p.add_argument("--bust-max", type=int, default=65536, help="stop busted sessions past this context")
    p.add_argument("--idle-seconds", type=float, default=20)
    p.add_argument("--gap", type=float, default=1.0, help="pause between requests (s)")
    p.add_argument("--settle", type=float, default=0.3)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    args.served_model = args.served_model or args.model

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tm = TextMaker(tok, args.seed)

    sampler = make_sampler(args.power)
    sampler.start()
    try:
        print("warming up ...", flush=True)
        for _ in range(2):
            complete(args, tag() + tm.text(512) + "\nAnswer:")
        print(f"measuring idle power for {args.idle_seconds:.0f} s ...", flush=True)
        t0 = time.time()
        time.sleep(args.idle_seconds)
        e = sampler.energy(t0, time.time())
        t1 = time.time()
        idle_W = {c: v / args.idle_seconds for c, v in e.items()}
        print("idle W:", {c: round(v, 1) for c, v in idle_W.items()}, flush=True)

        if not args.kv_capacity:
            args.kv_capacity = kv_capacity_from_metrics(args.url)
        print("KV cache capacity:", args.kv_capacity or "unknown", "tokens", flush=True)

        meta = {"args": vars(args), "idle_W": idle_W, "host": socket.gethostname(),
                "platform": platform.platform(), "python": sys.version.split()[0],
                "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if hasattr(sampler, "info"):
            meta["device"] = sampler.info()
        if hasattr(sampler, "update_interval"):
            meta["energy_counter_update_s"] = sampler.update_interval(t0, t1)
            print("energy counter updates every", meta["energy_counter_update_s"], "s", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + ".meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        with open(args.out, "a") as f:
            def emit(row):
                f.write(json.dumps(row) + "\n")
                f.flush()
                if "window_J" in row:
                    act = sum(row["window_active_J"].values()) if row["window_J"] else float("nan")
                    print(f"{row['mode']} {row['condition']} rep={row['rep']} pos={row.get('position', '-')} "
                          f"N={row.get('n_conc', 1)}: "
                          f"{row['n_calls']} calls, {row['window_s']:.1f} s, active energy {act:.1f} J", flush=True)
                    return
                tot = sum(row["prefill_J"].values()) if row["prefill_J"] else float("nan")
                step = row.get("turn", row.get("k", "-"))
                print(f"{row['mode']:6} {row['condition']:6} rep={row['rep']} pos={row.get('position', '-')!s:>6} "
                      f"step={step!s:>3} prompt={row['prompt_tokens']:>7} "
                      f"cached={row['server_cached_tokens']}/{row.get('expected_cached', '-')} ttft={row['ttft_s']:.3f}s "
                      f"prefill={tot:.2f}J out={row['output_tokens']}", flush=True)

            if "sweep" in args.mode:
                run_sweep(args, sampler, idle_W, tm, emit)
            if "append" in args.mode:
                run_append(args, sampler, idle_W, tm, emit)
            if "conc" in args.mode:
                run_concurrent(args, sampler, idle_W, tm, emit)
            if "agent" in args.mode:
                run_agent(args, sampler, idle_W, tm, emit)
    finally:
        sampler.stop()


if __name__ == "__main__":
    main()
