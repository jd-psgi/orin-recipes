# Changelog

## 2026-12-04 (update: 4-bit on every engine)

- The matched table now uses Unsloth `UD-Q4_K_M` (with its MTP block) for Strata-Orin and llama.cpp, so every engine runs a 4-bit quant. The run used the same builds, flags and prompts as before, in a second lab window.
  - N=1 prose with best speculation: TensorFold 104.4, llama.cpp 58.7, Strata-Orin 51.1.
  - N=4 aggregate: 195.6, 97.7 and 82.8.
  - TensorFold's lead over llama.cpp is 1.78x at N=1 and 2.00x at N=4, against 1.89x and 2.21x on Q5.
- New section, bytes per token. `UD-Q4_K_M` keeps attention, DeltaNet and the shared expert at Q8_0, so it reads 2.63 GB of weights per token against TensorFold's 1.67 GB (1.57x), though the file is only 1.08x the size.
- The Q5 results are kept as a secondary table in the README and in both GGUF recipes.
- llama.cpp and Strata recipes now give the Q4 file, its hash and revision, tensor types, tokenizer pack and results.
- Watt cells filled for llama.cpp at N=1 and for TensorFold at N=1 (a post-window check that read 104.2 tok/s).
- The Qwen4 recipe states the gap at matched Q4: Qwen4 is 22% slower than Qwen3.6 on llama.cpp.

## 2026-12-04 (update: matched run)

- TensorFold drafting-off cell filled: N=1 prose 52.86 tok/s off against 103.90 on (MTP 1.97x), 16k off single sample 1,762 tok/s prefill, 9.11 s TTFT, 45.7 tok/s decode. The "not measured" gap is removed.

- Strata-Orin recipe filled in (commit c8503813, build, launch, results) and a matched table added to the README: Strata-Orin and llama.cpp on the same UD-Q5_K_XL GGUF, TensorFold on its own MLX 4-bit model. N=1 no-spec and best speculation, N=4, 16k prefill, TTFT and decode, power and peak memory.
- Gaps listed: TensorFold no-spec not measured, missing watt cells, Strata prompts carry an extra first line.
- llama.cpp Qwen3.6 recipe: N=4 and 16k results, model repo and revision recorded.
- TensorFold recipe: 16k results.

## 2026-12-04

First public version.

- Hardware and platform notes for a Jetson AGX Orin 64 GB (L4T R39.2.1, CUDA 13.2, MAXN with `jetson_clocks`).
- Recipe: TensorFold 1.3.8 + c1 + keyless backport, Qwen3.6-35B-A3B MLX 4-bit + MTP. N=1 prose 104.36 tok/s, N=4 prose aggregate 195.6 tok/s (measured 2026-12-03).
- Recipe: llama.cpp 017c3a78, Qwen3.6-35B-A3B UD-Q5_K_XL, with and without MTP (measured 2026-12-04).
- Recipe: llama.cpp 017c3a78, Qwen4-35B-A3B UD-Q4_K_M, with and without MTP (measured 2026-12-04).
- Recipe stub: Strata, pending a matched run.
- Benchmark method, public prose prompts and `bench/speed.py`.

## Before publishing

- Structured-output (JSON and schema-constrained) results removed: their prompt set is private and cannot be reproduced. Prose, matched-run and 16k results are unchanged.
