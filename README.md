# Jetson AGX Orin 64 GB: LLM recipes

Measured settings for running Qwen 35B-A3B models on a Jetson AGX Orin 64 GB, with the exact versions, flags, files and numbers behind them. Most public write-ups cover the DGX Spark. This is one Orin, measured with one method.

## Results

All speeds are decode tokens per second, taken from the server's own timing, thinking off, greedy, prompt cache bypassed. "Prose" is a short public prompt (details in [bench/](bench/README.md)). Rows from different engines were measured on different days, listed in the last column; same-engine comparisons are inside one run.

| Model | Engine and version | Quant | N=1 prose | N=4 prose (per stream / aggregate) | Measured |
|---|---|---|---:|---:|---|
| Qwen3.6-35B-A3B | TensorFold 1.3.8 + local patches (MTP depth 3) | MLX 4-bit + MTP head | **104.4** | 48.9 / **195.6** | 2026-12-03 |
| Qwen3.6-35B-A3B | TensorFold 1.3.8 + local patches, drafting off | MLX 4-bit + MTP head | 52.9 | not run | 2026-12-04 |
| Qwen3.6-35B-A3B | llama.cpp 017c3a78, MTP depth 1 | UD-Q4_K_M + MTP | 58.7 | 22.9 / 97.7 | 2026-12-04 |
| Qwen3.6-35B-A3B | llama.cpp 017c3a78, no speculation | UD-Q4_K_M + MTP | 40.4 | not run | 2026-12-04 |
| Qwen4-35B-A3B | llama.cpp 017c3a78, MTP depth 1 | UD-Q4_K_M | 45.9 | 22.3 / 91.5 | 2026-12-04 |
| Qwen4-35B-A3B | llama.cpp 017c3a78, no speculation | UD-Q4_K_M | 31.6 | 18.7 / 75.1 | 2026-12-04 |
| Qwen4-35B-A3B | TensorFold | | not supported yet ([upstream #6281](https://github.com/ashhart/TensorFold/issues/6281)) | | |
| Qwen3.6-35B-A3B | Strata-Orin c8503813, MTP-2 | UD-Q4_K_M + MTP | 51.1 | 21.0 / 82.8 | 2026-12-04 |
| Qwen3.6-35B-A3B | Strata-Orin c8503813, no speculation | UD-Q4_K_M + MTP | 34.1 | not run | 2026-12-04 |

What the table does not say:

- Every Qwen3.6 row is a 4-bit quant, but they still differ in bytes read per token. The GGUF rows use Unsloth `UD-Q4_K_M` (22.66 GB). The file is 1.08x the size of TensorFold's MLX 4-bit checkpoint (20.90 GB), yet it reads 1.57x the weight bytes per decoded token (2.63 GB against 1.67 GB). `UD-Q4_K_M` quantizes only the routed experts to 4 bits; attention, DeltaNet and the shared expert stay at Q8_0 and the head at Q6_K. See [bytes per token](#bytes-per-token).
- The Qwen3.6 GGUF rows were first published on `UD-Q5_K_XL`. Those numbers are kept [below](#secondary-the-same-run-on-ud-q5_k_xl).
- N=1 prose is one prompt, 824 generated tokens, with a draft acceptance of about 0.68. Other prompts accept more or less.
- The N=4 TensorFold cells were measured on the build one step before the final one (same code, minus a server-only patch).
- Strata-Orin and llama.cpp ran the same GGUF; TensorFold ran its own MLX 4-bit model. The matched table below says what each column used.
- Structured-output (JSON) results are omitted from this repo because the prompt set they were measured on is private and cannot be reproduced.

## Matched run: Strata, llama.cpp, TensorFold

One lab window on 2026-12-04 (12:42 to 13:17), Qwen3.6-35B-A3B, thinking off, greedy, decode speed from each server's own timing, cold prefill (cache bypassed). Strata-Orin and llama.cpp ran the same file: Unsloth `UD-Q4_K_M` with its MTP block (22.66 GB). TensorFold cannot load GGUF files and ran its own MLX 4-bit checkpoint (20.90 GB). Every engine is on a 4-bit quant, but the GGUF reads 1.57x the weight bytes per token ([why](#bytes-per-token)).

| | TensorFold 1.3.8 + patches | Strata-Orin c8503813 | llama.cpp 017c3a78 |
|---|---:|---:|---:|
| Weights | MLX 4-bit | UD-Q4_K_M (same GGUF) | UD-Q4_K_M (same GGUF) |
| Weight bytes read per token | 1.67 GB | 2.63 GB | 2.63 GB |
| Speculation | MTP, depth 3 | MTP-2, built-in block | MTP depth 1, built-in head |
| KV cache | bf16 | INT8 | f16 |
| N=1 prose, no speculation | 52.9 | 34.1 | 40.4 |
| N=1 prose, best speculation (tok/s) | **104.4** | 51.1 | 58.7 |
| N=4 prose, per stream / aggregate (tok/s) | 48.9 / **195.6** | 21.0 / 82.8 | 22.9 / 97.7 |
| 16k prompt: prefill tok/s / TTFT / decode tok/s | **1,764** / 9.1 s / **107.4** | 807 / 19.9 s / 49.4 | 858 / 18.7 s / 57.4 |
| 16k prompt, TensorFold drafting off (single sample) | 1,762 / 9.11 s / 45.7 | | |
| Power, mean / peak W | N=1 MTP 37.0 / 42.8; 16k 43.5 / 48.9 | N=1 no spec 36.9 / 46.7; N=1 MTP 42.9 / 46.7; N=4 41.0 / 45.2; 16k 43.7 / 47.2 | N=1 no spec 38.2 / 43.5; N=1 MTP 42.7 / 45.6; N=4 40.6 / 46.5; 16k 42.6 / 45.4 |
| Peak memory used | 34.8 GiB right after restart; 42.8 GiB steady with the prompt cache filled | 29.1 to 29.4 GiB | 27.6 to 29.2 GiB (undercounts mmap) |

Reading it:

- At 4-bit on every engine, TensorFold leads llama.cpp by 1.78x at N=1 with speculation and by 2.00x at N=4 aggregate. On the Q5 GGUF the leads were 1.89x and 2.21x. llama.cpp stays ahead of Strata-Orin.
- Without drafting, TensorFold is 1.31x llama.cpp (52.9 against 40.4), while the GGUF reads 1.57x the weight bytes per token. Decode speed times bytes per token gives about 106 GB/s of weights for llama.cpp, 90 for Strata-Orin and 88 for TensorFold. So without drafting the gap is bytes read, not engine (weights only; KV and activations not counted).
- The remaining gap is MTP. Drafting gains 1.97x on TensorFold (52.9 to 103.9, measured the same minute with `"draft": false` on the request), 1.45x on llama.cpp (40.4 to 58.7) and 1.50x on Strata-Orin (34.1 to 51.1). The 16k drafting-off row is a single sample.
- Power under load was about the same for all three: 37 to 44 W mean and 43 to 49 W peak.
- The 16k row ran on 4-slot servers for all three. That caps Strata's prompt chunk at 1,024 (it uses 4,096 solo), so a solo Strata would probably prefill 16k faster.
- After the window, TensorFold N=1 prose read 104.2 tok/s (5 repetitions, the same reply as before), so the TensorFold cells reused from earlier runs still hold.

### Bytes per token

"Q4" in `UD-Q4_K_M` describes the routed experts. Unsloth's dynamic quant keeps the tensors read on every token at higher precision, and those make up most of what a decode step reads.

| File | Size | Weight bytes read per token | Read on every token | Routed experts (8 of 256 per token) |
|---|---:|---:|---|---|
| MLX 4-bit (TensorFold) | 20.90 GB | **1.67 GB** | 1.10 GB, all 4-bit (routers 8-bit) | 0.57 GB, 4-bit |
| `UD-Q4_K_M` | 22.66 GB | **2.63 GB** | 2.02 GB: attention, DeltaNet and shared expert Q8_0, head Q6_K | 0.61 GB: Q4_K gate/up, Q5_K or Q6_K down |
| `UD-Q5_K_XL` | 27.16 GB | **2.88 GB** | 2.14 GB: as above, head Q8_0 | 0.75 GB: Q5_K, Q6_K, Q8_0 |

Counted from the file headers: routed experts at 8/256 of their bytes; the token embedding (a row lookup), the vision tower and the MTP block not counted; everything else in full. A GGUF matched to TensorFold by bytes per token would need 4-bit attention, DeltaNet and shared-expert tensors too; we did not test one.

### Secondary: the same run on UD-Q5_K_XL

The first version of this table (same day, same builds, prompts and flags, an earlier window) used `UD-Q5_K_XL` (27.16 GB, 2.88 GB per token) for both GGUF engines:

| | Strata-Orin c8503813 | llama.cpp 017c3a78 |
|---|---:|---:|
| N=1 prose, no speculation / best speculation | 31.2 / 45.8 | 37.0 / 55.2 |
| N=4 prose, per stream / aggregate | 20.5 / 81.7 | 21.1 / 88.4 |
| 16k prompt: prefill tok/s / TTFT / decode tok/s | 785 / 20.5 s / 46.0 | 806 / 19.9 s / 54.2 |
| Power, mean / peak W | N=1 no spec 35.1 / 46.6; N=1 MTP 40.0 / 46.7; N=4 41.2 / 45.3; 16k 43.7 / 47.5 | N=4 41.5 / 47.0; 16k 43.6 / 46.4 |
| Peak memory used | 33.5 to 34.0 GiB | 29.7 to 32.9 GiB |

- Q4 against Q5 on the same engine: N=1 decode +6 to +12%. Without speculation it is +9% on both engines, close to the 1.10x bytes-per-token ratio. Strata's N=4 moved only 1 to 3%. Prefill rose 3 to 6%, and peak memory fell by 2 to 5 GiB.
- Strata-Orin's own claim reproduced on Q5: sampled MTP-2 on short prompts gave 45.1 tok/s against the 40 to 41 its post reports. That sampled run was not repeated on Q4 and is not comparable with the greedy rows.
- The llama.cpp Q5 N=1 cells come from an earlier run the same day (same build, file, prompts and flags).

Gaps and differences, stated plainly:

- The only missing watt cell is TensorFold at N=4. Watts are the `tegrastats` rails VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0, sampled every 500 ms and averaged over each benchmark window, including gaps between requests.
- Strata's prompts are not identical to the others. Strata has no `cache_prompt` field, so each request got a unique first line (about 20 to 30 tokens). The 16k prompt is 16,066 tokens for Strata and 16,034 for the others.
- Different KV formats (above), different bytes per token (TensorFold against the GGUF engines), and builds that differ from what each author targets (Strata-Orin's guide targets CUDA 12.6 and gcc 11; this box has CUDA 13.2 and gcc 13).
- Sources by cell:
  - Strata and llama.cpp (Q4): this window.
  - TensorFold N=1 and N=4: 2026-12-03.
  - TensorFold drafting-off and 16k cells: right after the earlier window the same day, on the serving build.
  - TensorFold N=1 power: the post-window check.
- On the 16k prompt, llama.cpp gave the same 256-token reply as TensorFold on both quants. Strata's replies differed slightly.
- Aggregate at N=4 is the median over repetitions of the four streams' speeds summed, the same for all three. It overstates throughput when streams finish at different times.
- TTFT is client wall time minus the server's decode time, non-streaming. It includes prefill, HTTP, templating and queueing.
- One board, one window per quant, 3 repetitions for the 16k and TensorFold N=4 cells, 5 for the others.

Recipes:

- [TensorFold, Qwen3.6-35B-A3B](recipes/tensorfold-qwen3.6-35b-a3b.md): the setup behind 104.4 tok/s.
- [llama.cpp, Qwen3.6-35B-A3B](recipes/llamacpp-qwen3.6-35b-a3b.md)
- [llama.cpp, Qwen4-35B-A3B](recipes/llamacpp-qwen4-35b-a3b.md)
- [Strata-Orin, Qwen3.6-35B-A3B](recipes/strata-qwen3.6-35b-a3b.md)

## Hardware and platform

| | |
|---|---|
| Board | NVIDIA Jetson AGX Orin Developer Kit, 64 GB (MemTotal 64,387,388 kB, 61.4 GiB), 12 Cortex-A78AE cores, 16 SMs (sm_87), Ampere |
| OS | Ubuntu 24.04.5 LTS, kernel 6.8.12-1021-tegra |
| Jetson Linux | L4T R39.2.1 (`nvidia-l4t-core 39.2.1-20260806224157`, `/etc/nv_tegra_release`: R39, revision 2.1) |
| CUDA | toolkit 13.2.2 (`nvcc` 13.2.86), driver 595.78 (`nvidia-smi`) |
| Storage | one NVMe SSD, ext4. Models and builds live there. |
| Display | headless: no display manager running (`gdm` inactive) |

Power and clocks:

- `nvpmodel -q` reports `NV Power Mode: MAXN`.
- A boot service runs `nvpmodel -m 0` and then `jetson_clocks`. `jetson_clocks --show` reports minimum equal to maximum on the CPU (2,201.6 MHz), GPU (1,300.5 MHz) and EMC (3,199 MHz), with 8 active GPU TPCs.
- CPU governor reads `schedutil`, but the clocks are pinned.

Memory:

- 2 GiB swap file, `vm.swappiness` 60, no zram.
- The GPU and CPU share the same RAM, so a model plus its KV cache comes out of the 61 GiB. Prod peaks at about 42.8 GiB used (TensorFold, 4 slots at 131,072 tokens, 8 GiB prompt cache).
- In the Qwen4 runs a watcher stopped the server if `MemAvailable` fell under 12.8 GB. It never tripped.

## How we measure

Short version; the full method and the script are in [bench/](bench/README.md).

- Speed source. The server's own decode timing, never wall clock. llama.cpp: `timings.predicted_per_second`. TensorFold: completion tokens divided by `tensorfold.seconds`, which is decode time only. Wall-clock time includes prompt evaluation, HTTP and queueing, so it reads lower and moves more.
- Median of 5. Every cell is the median of at least 5 repetitions. We do not report a speedup from a single sample.
- Salted prompts. Every request carries a fresh `cache_salt` (TensorFold) or `cache_prompt: false` (llama.cpp), so no prompt cache and no Recall record can answer it. Repeated greedy prompts would otherwise be served from earlier replies and read much faster.
- Warm and cold. Decode figures come from a server that is up and answering `/health`. The harness did not discard a first request on TensorFold; the llama.cpp runs sent one short throwaway request after load. "Cold" means the prefill is uncached, which salting forces on every request.
- N=1 and N=4. N=1 is one request at a time. N=4 is four at once on a 4-slot server; per stream is the median of the 4 streams, aggregate is the median over repetitions of the sum of the 4 streams.
- Thinking off, greedy. `enable_thinking: false` and temperature 0. For Qwen4 we also send `reasoning_effort: "off"`.
- Idle box. One server at a time, nothing else on the board, no other client on the port.

## Known limits

- One board, one set of prompts. N=1 prose is a single prompt.
- Greedy decoding only in this table.
- TensorFold ran a different model file (4-bit MLX) from the GGUF engines. Both are 4-bit quants, but the GGUF reads 1.57x the weight bytes per token, so part of TensorFold's lead is bytes, not engine. Strata and llama.cpp are matched on weights, not on prompts or KV format (see above).
- The TensorFold row is TensorFold plus a local patch (c1, below) and an upstream backport. The patches are in `recipes/files/patches/` and the TensorFold recipe says what they change. It is not stock.
- The Qwen4 numbers are one run on launch day on a mainline llama.cpp build. They will move as the CUDA path matures.
- Peak memory is `MemTotal - min(MemAvailable)`. `MemAvailable` counts memory-mapped file pages as free, so weights left in a CPU mmap are not in those figures.
- All numbers come from one board.

## Layout

```
README.md
recipes/        one file per engine and model
recipes/files/  systemd units and drop-ins, patches
bench/          method, prompts, speed.py
CHANGELOG.md
LICENSE         MIT, for the files in this repo
```

The patches in `recipes/files/patches/` modify TensorFold (Apache-2.0) and keep that license. The model files are under their own licenses.
