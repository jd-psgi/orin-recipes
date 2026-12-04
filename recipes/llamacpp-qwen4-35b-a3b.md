# llama.cpp, Qwen4-35B-A3B (UD-Q4_K_M) on a Jetson AGX Orin 64 GB

Launch-day run (2026-12-04) of Qwen4-35B-A3B on mainline llama.cpp with CUDA on sm_87, with and without MTP, plus a Qwen3.6 control on the same build. TensorFold does not load Qwen4 yet ([#6281](https://github.com/ashhart/TensorFold/issues/6281)), so llama.cpp is the only engine we ran it on.

Platform: [README](../README.md#hardware-and-platform).

## Engine

| | |
|---|---|
| Engine | [llama.cpp](https://github.com/ggml-org/llama.cpp), mainline |
| Commit | `017c3a785bf2118947b3593f5f7696d4225f0306` (`--version`: `1.1.1-dev (build 55, commit 017c3a7)`), built with GNU 13.3.0, CUDA 13.2 |
| Contains | the Qwen4 merge `74e7f44650` (PR [#33626](https://github.com/ggml-org/llama.cpp/pull/33626), merged 2026-12-03) |
| Local patches | none |
| Built targets | `llama-server`, `llama-bench` |

```bash
export PATH=/usr/local/cuda/bin:$PATH
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 017c3a785bf2118947b3593f5f7696d4225f0306
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build --target llama-server llama-bench -j6
```

## Model

| | |
|---|---|
| Repo | `unsloth/Qwen4-35B-A3B-GGUF` |
| Revision | `85a51187d937d87d799be9a10fa30732ee31432c` (last modified 2026-12-04 05:25 UTC) |
| Quant | `UD-Q4_K_M` (the 35.2 GB figure includes an n-gram table) |
| MTP | the main GGUF has its own MTP head built in; we used the separate Q8_0 head file below |

| File | Bytes | sha256 |
|---|---:|---|
| `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 | `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` |
| `Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2,006,805,984 | `397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89` |

All three equal the Hugging Face LFS object ids. Check the licence on the model card before you use the weights.

The template: Qwen4's GGUF carries the official chat template, where `enable_thinking: false` means reasoning effort "off". We sent both `chat_template_kwargs: {"enable_thinking": false, "reasoning_effort": "off"}`.

## Launch

N=1:

```bash
env -i PATH=/usr/bin:/bin HOME=$HOME CUDA_VISIBLE_DEVICES=0 \
  $LLAMA/build/bin/llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port 8080 -ngl 99 -fa on -np 1 -c 32768 --jinja --no-webui \
  --spec-type draft-mtp --spec-draft-model mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 1
```

- No speculation: drop the last line.
- N=4: `-np 4 -c 131072` (32,768 per slot, not unified), with or without MTP.
- MTP depth 2: `--spec-draft-n-max 2`. It ran 5 prose requests on sm_87 without a crash, so the depth-2 CUDA crash reported upstream ([#33673](https://github.com/ggml-org/llama.cpp/issues/33673)) did not reproduce here. It gave no gain over depth 1.
- KV cache at its f16 default. Server flags `-ngl 99 -fa on --jinja --no-webui`; weights loaded in 25 to 34 s.
- A fallback was armed in case the CUDA 13 `mmq` "invalid argument" failure ([#33687](https://github.com/ggml-org/llama.cpp/issues/33687)) hit: `GGML_CUDA_DISABLE_FUSION=1`. It never hit and the fallback was never used.
- Each server ran alone, on loopback, started with `env -i`, with a short warm-up request after load.

## Results

2026-12-04, thinking off, greedy, salted (`cache_prompt: false`), median of 5 repetitions, decode tok/s from `timings.predicted_per_second`. Every request returned 0 errors, no reply had reasoning text, and no reply failed to parse.

<!-- source: run 2026-12-04 07:28-08:03 CST, arms a, b, c0, c1, e, f -->
| Metric | Qwen4, no speculation | Qwen4, MTP depth 1 | Qwen3.6 UD-Q5_K_XL (control), no speculation | Qwen3.6 control, MTP depth 1 |
|---|---:|---:|---:|---:|
| N=1 prose | 31.61 | **45.85** | 37.02 | 55.23 |
| N=4 prose, per stream | 18.70 | 22.32 | not run | not run |
| N=4 prose, aggregate | 75.1 | 91.5 | not run | not run |
| MTP acceptance, prose / N=4 prose | | 0.881 / 0.833 | | 0.879 |
| peak memory used, N=1 | 38.2 GiB | 41.0 GiB | 29.7 GiB | 30.7 GiB |

Peak memory at N=4: 39.9 GiB (no speculation) and 43.5 GiB (MTP). The lowest `MemAvailable` in any arm was 18.3 GB.

- `llama-bench` on the Qwen4 main model (5 repetitions): prefill 780.9 tok/s at 512 tokens, 764.4 at 8,192, decode (tg128) 32.2.
- MTP depth 2, prose: 45.53 tok/s, acceptance 0.645. No gain over depth 1.
- Qwen4 is 15 to 18% slower than Qwen3.6 on the same build (no speculation 31.6 against 37.0; MTP 45.9 against 55.2), but the control is a Q5 file and Qwen4 is a Q4. A later run the same day on Qwen3.6 `UD-Q4_K_M` (same build and flags, [llama.cpp Qwen3.6 recipe](llamacpp-qwen3.6-35b-a3b.md#results)) gave 40.4 and 58.7, so at matched Q4 Qwen4 is 22% slower on both rows.
- Prose reply length: Qwen4 stopped at about 583 tokens; Qwen3.6 reached the 1,000-token limit.
- Output equality: MTP changes greedy text on prose, for both models. At N=4 with MTP, replies vary across repetitions (9 distinct of 20, against 4 of 20 without MTP). These are llama.cpp numerics; we did not look further. Speeds are per token and not affected.

For scale, TensorFold on Qwen3.6 on the same board ([recipe](tensorfold-qwen3.6-35b-a3b.md)) reads 104.4 tok/s at N=1 on this prose set, with different weights (4-bit MLX). If Qwen4 keeps the same 15 to 18% gap on TensorFold, expect roughly 85 to 100 tok/s at N=1. That is an inference, not a measurement.

## Known limits

- One run on launch day. Qwen4 support in the llama.cpp CUDA path is days old; open upstream issues include [#33673](https://github.com/ggml-org/llama.cpp/issues/33673) (CUDA crash at MTP depth 2 or more) and [#31392](https://github.com/ggml-org/llama.cpp/issues/31392) (the MTP path rebuilds the scheduler per request and host memory grows).
- Not run in that window: a Q4 Qwen3.6 control (the Qwen3.6 control at N=4 ran later the same day, see the [Qwen3.6 recipe](llamacpp-qwen3.6-35b-a3b.md)), prompts over 8k on Qwen4, thinking-on runs, quality or eval tests, DFlash drafting for Qwen4.
- Peak memory excludes weights left in CPU mmap pages, which `MemAvailable` counts as free.
- The TensorFold figure quoted above was measured the day before (2026-12-03), not re-measured on 12-04.
