#!/usr/bin/env python3
"""Decode-speed ruler for an OpenAI-compatible chat server on one box. Standard library only.

Speed is the server's own decode timing, never wall clock:
  llamacpp   : timings.predicted_per_second from the reply (n generated tokens / decode time)
  tensorfold : usage.completion_tokens / tensorfold.seconds (`seconds` is decode time only)
Every request is salted so no prompt or Recall cache can answer it: TensorFold gets a fresh `cache_salt`,
llama.cpp gets `cache_prompt: false`. Thinking is off. Temperature is 0.
N=1 sends one request per rep. N>1 sends N at once; the summary gives the median per-stream speed and the median
aggregate (sum of the N streams' speeds in one rep). Run it against an idle server.

  python3 speed.py --base http://127.0.0.1:8080 --engine tensorfold --n 1 --reps 5
  python3 speed.py --base http://127.0.0.1:8080 --engine llamacpp   --n 4 --reps 5
"""
import argparse, json, statistics as st, threading, urllib.request, uuid

# The four public prose prompts. Request k of rep r uses PROSE[seed % 4] with seed = 100*r + k + 1.
# So N=1 always sends PROSE[1] (the DNS prompt) and N=4 sends all four once per rep. That is how our numbers were taken.
PROSE = ["why is the sky blue today?",
         "Explain how DNS resolution works, step by step.",
         "What are the tradeoffs between RAID 5 and RAID 10 for a small business file server?",
         "Summarize how a three-way TCP handshake works and why it exists."]


def post(base, payload, timeout=900):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def decode_tps(body, engine):
    """(tokens per second, completion tokens), or (None, None) when the server gave no timing: such a sample is invalid."""
    if engine == "llamacpp":
        t = body.get("timings") or {}
        return t.get("predicted_per_second"), t.get("predicted_n")
    dec = (body.get("tensorfold") or {}).get("seconds")
    n = (body.get("usage") or {}).get("completion_tokens")
    return (n / dec, n) if dec and n else (None, None)


def request(seed, engine, effort_off):
    kw = {"enable_thinking": False}
    if effort_off:
        kw["reasoning_effort"] = "off"  # Qwen4's template maps enable_thinking:false to this; harmless elsewhere
    p = {"messages": [{"role": "user", "content": PROSE[seed % 4]}], "max_tokens": 1000, "temperature": 0, "seed": seed,
         "chat_template_kwargs": kw}
    if engine == "tensorfold":
        p["cache_salt"] = uuid.uuid4().hex
    else:
        p["cache_prompt"] = False
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="server URL, for example http://127.0.0.1:8080")
    ap.add_argument("--engine", choices=["tensorfold", "llamacpp"], required=True)
    ap.add_argument("--n", type=int, default=1, help="concurrent streams (we ran 1 and 4)")
    ap.add_argument("--reps", type=int, default=5, help="we report the median of at least 5")
    ap.add_argument("--warmup", type=int, default=0, help="unrecorded requests first (our TensorFold runs used 0)")
    ap.add_argument("--effort-off", action="store_true", help="also send reasoning_effort=off (needed for Qwen4)")
    ap.add_argument("--out", help="write every sample as JSON to this file")
    a = ap.parse_args()
    model = json.load(urllib.request.urlopen(a.base + "/v1/models", timeout=10))["data"][0]["id"]
    for i in range(a.warmup):
        post(a.base, dict(request(i + 1, a.engine, a.effort_off), model=model, max_tokens=64))
    rows, per_rep = [], []
    for rep in range(a.reps):
        seeds = [100 * rep + j + 1 for j in range(a.n)]
        res = [None] * a.n

        def w(j):
            try:
                res[j] = post(a.base, dict(request(seeds[j], a.engine, a.effort_off), model=model))
            except Exception as e:  # a failed request is recorded and excluded, never turned into a number
                res[j] = {"_err": repr(e)}
        th = [threading.Thread(target=w, args=(j,)) for j in range(a.n)]
        [t.start() for t in th]
        [t.join() for t in th]
        got = []
        for j, b in enumerate(res):
            tps, n = decode_tps(b, a.engine) if "_err" not in b else (None, None)
            fin = ((b.get("choices") or [{}])[0].get("finish_reason")) if "_err" not in b else None
            rows.append({"rep": rep, "stream": j, "seed": seeds[j], "tps": tps, "tokens": n, "finish": fin, "err": b.get("_err")})
            if tps:
                got.append(tps)
        if len(got) == a.n:
            per_rep.append(sum(got))
        print(f"rep {rep}: " + ", ".join(f"{r['tps']:.1f}" if r["tps"] else "invalid" for r in rows if r["rep"] == rep))
    ok = [r["tps"] for r in rows if r["tps"]]
    if not ok:
        raise SystemExit("no valid samples")
    print(f"engine={a.engine} model={model} n={a.n} samples={len(ok)}/{len(rows)}")
    print(f"median per-stream decode tok/s: {st.median(ok):.2f}  (min {min(ok):.2f}, max {max(ok):.2f})")
    if a.n > 1 and per_rep:
        print(f"median aggregate tok/s over reps: {st.median(per_rep):.2f}")
    if a.out:
        json.dump({"engine": a.engine, "model": model, "n": a.n, "rows": rows, "aggregate_per_rep": per_rep}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
