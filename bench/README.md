# Benchmark method

Everything in the recipes comes from this method. [`speed.py`](speed.py) is a standalone, standard-library version of it. It was written for publication and syntax-checked, but not run against a live server; our own runs used a larger internal harness with the same request shape, described below.

## What is measured

Decode tokens per second per request, from the server's own timing:

| Engine | Source of the number |
|---|---|
| llama.cpp | `timings.predicted_per_second` in the reply |
| TensorFold | `usage.completion_tokens / tensorfold.seconds`. `tensorfold.seconds` is decode time only (prompt end to finish). TensorFold's own `tokens_per_second` divides n-1 tokens, so we do not use it. |

Wall-clock time is never used as a speed. Prefill speed is prompt tokens divided by the server's prefill time, on uncached prompts.

## Request shape

- Chat completions, `max_tokens` 1000, `temperature` 0, `seed` set, thinking off (`chat_template_kwargs: {"enable_thinking": false}`; for Qwen4 also `reasoning_effort: "off"`).
- Salted: TensorFold gets a fresh `cache_salt` per request, llama.cpp gets `cache_prompt: false`. A salted request is not read from or written to the prompt cache, and TensorFold's Recall record (token ids of earlier requests) does not touch it.
- An idle server: we wait until the server reports no running requests before each sample, and one server runs at a time.

## Repetitions and statistics

- Median of 5 repetitions per cell. One cell is one engine, model, set and N.
- N=1: one request per repetition.
- N=4: four requests at once on a server started with 4 slots. Per stream is the median over all streams. Aggregate is the median over repetitions of the sum of the four streams' speeds. (TensorFold's N=4 cells in the recipes used 3 repetitions, 12 replies per set.)
- A request that errors, or returns no timing, is dropped and counted. It is never replaced by an estimate.
- Warm and cold: the server is loaded and healthy before the first sample. The TensorFold harness did not discard a first request. The llama.cpp runs sent one 16-token request after load. Prefill is always cold because of the salt.
- Same-session comparison: when a change is compared with a baseline, both run in the same session, back to back. The baseline repeated against itself differs by up to 3.5% at N=1 and about 3% at N=4, so differences under that are noise.

## Sets

### `prose` (public, in `speed.py`)

Four prompts:

1. why is the sky blue today?
2. Explain how DNS resolution works, step by step.
3. What are the tradeoffs between RAID 5 and RAID 10 for a small business file server?
4. Summarize how a three-way TCP handshake works and why it exists.

Request k of repetition r uses prompt `seed % 4` with `seed = 100*r + k + 1`. That makes N=1 always send prompt 2 (the DNS prompt) and N=4 send all four once per repetition. The N=1 prose numbers in this repo are therefore one prompt, greedy: 824 tokens on TensorFold with the Qwen3.6 MLX checkpoint (545 of 806 drafted tokens accepted in the final run). On llama.cpp the same set reached 0.88 acceptance for Qwen3.6 with MTP depth 1.

### Structured-output sets (omitted)

We also ran JSON and schema-constrained sets. Their results are left out of this repo because the prompt set is private, so nobody else could reproduce them.

## Token equality

When we compare two builds of the same engine we also compare the replies: 10 requests (5 greedy prose, 2 seeded and sampled, 1 grammar-constrained, 2 short fixed-answer checks), compared on text, reasoning text, completion tokens and finish reason. A speed change with different tokens is a different result from a speed change with equal tokens, and the recipes say which one we saw.

## Running `speed.py`

```
python3 speed.py --base http://127.0.0.1:8080 --engine tensorfold --n 1 --reps 5
python3 speed.py --base http://127.0.0.1:8080 --engine tensorfold --n 4 --reps 5
python3 speed.py --base http://127.0.0.1:8080 --engine llamacpp   --n 1 --reps 5 --effort-off --out run.json
```

It prints each repetition, the median per-stream speed, and for N>1 the median aggregate. Run it on the board against `127.0.0.1`: TensorFold answers only a `Host` of `localhost` or a loopback address on a loopback bind.

For llama.cpp, start the server with a single slot (`-np 1`) for N=1 and 4 slots with 32,768 tokens each for N=4, as in the recipes.
