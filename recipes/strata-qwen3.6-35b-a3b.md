# Strata-Orin, Qwen3.6-35B-A3B (UD-Q4_K_M) on a Jetson AGX Orin 64 GB

Strata-Orin is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT) with an AGX Orin port, unified INT8 KV, prefix checkpoints, sampled MTP and KV preallocation. This is the run that matches it against llama.cpp on the same GGUF. TensorFold cannot load GGUF files, so it ran its own 4-bit MLX checkpoint; that difference applies to every TensorFold number.

Platform: [README](../README.md#hardware-and-platform). Measured 2026-12-04 in two lab windows: `UD-Q4_K_M` (main results) and, earlier, `UD-Q5_K_XL` (secondary).

## Engine

| | |
|---|---|
| Source | `https://github.com/moontato/Strata-Orin`, branch `jetson-orin-next`, commit `c85038134e78257089492d55589bd8f0fc5c0e94` (`git describe`: `v0.1.45-23-gc8503813`; `strata --version` prints `strata 0.1.45`). The fork has no releases. |
| ggml | `https://github.com/ggml-org/llama.cpp` at `3cf03257f219afbe7334045ff7c6a06ac68c627d`, the commit v0.1.45 pins, passed as `STRATA_GGML_DIR` |
| Local patches | none |
| Toolchain | CUDA 13.2 (`nvcc` 13.2.86), gcc 13.3.0, cmake 3.28.3, ninja 1.11.1, Python 3.12.3 |

The fork's guide targets CUDA 12.6 and gcc 11, and its README says the port is "not yet tested on Orin". We built with CUDA 13.2 and gcc 13 and did not run its hardware VERIFY gates. Output looked correct. On Q5, one of the three 16k-prompt replies matched the other engines exactly, and the other two differed slightly. On Q4, all three differed slightly from the other engines; two of them were equal to each other.

## Build

Section 4 of the fork's `ports/jetson-orin-v0.1.45/BUILD.md`, with gcc 13 and CUDA 13.2, `STRATA_Q6K_EXPERTS=ON` stated explicitly (it is the default) and tests off. 8.5 minutes at `-j4` and nice 19, no errors, every cubin sm_87.

```bash
cmake -S . -B build-orin -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DSTRATA_GGML_DIR=<llama.cpp checkout at 3cf03257> \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_ENABLE_SYCL=OFF \
  -DSTRATA_PORTABLE=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PREFILL_MMQ=OFF -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF
cmake --build build-orin --target strata strata-q36 strata-device strata_kq -j4
```

Binary sha256 (yours differ unless toolchain and flags are identical):

- `strata`: `ae279c19cbba7c46a306ab3f3c7d196ab92b77c170ad61e8fd14c492d3876c75`
- `strata-q36`: `c50bd63c64591651b2eb06c301b4007ba07b87b4164876d1104e8cf2faf8ae09`
- `libstrata_kq.so`: `cedbbf565fc8c7c77f04480dcc8b7c85d668e96f3668c18a13dff121c25e0026`

Tokenizer pack, read from the GGUF: `python3 tools/strata_tokenizer.py --gguf <gguf> --out pack/q4`. The pack built from the Q4 file is byte-identical to the one built from the Q5 file.

## Model

The same file llama.cpp used: [llama.cpp Qwen3.6 recipe](llamacpp-qwen3.6-35b-a3b.md#model). `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` from `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` at revision `5bc3e238d916f48a861bac2f8a1990a0e9b7e98d`, 22,663,387,424 bytes, sha256 `0b21525e972670ed59e1812e170b27c26355381f0656ecc4e25617ece7dac58b`. It loaded as is. Its expert types (Q4_K gate/up, Q5_K or Q6_K down) are accepted with `STRATA_Q6K_EXPERTS=ON`, and the start-up line reads "every routed expert in VRAM (18.68 GiB)". MTP uses the GGUF's built-in MTP block (`blk.40.nextn.*`), so no second file is needed.

Earlier file (secondary results): `Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf`, 27,159,116,064 bytes, sha256 `9de9a9420f61a0bb59bb2ca1ea170a6a57f6821fa1deec915bcaef523730a919`; expert types Q5_K, Q6_K, Q8_0; "every routed expert in VRAM (22.83 GiB)".

## Launch

Strata's own Python server. It needs `jinja2 pyyaml regex psutil requests numpy pillow`; on our box only `psutil` (7.2.2) was missing, and we put a copy on `PYTHONPATH`.

```bash
env -i PATH=/usr/bin:/bin HOME=$WORK XDG_STATE_HOME=$WORK/state XDG_DATA_HOME=$WORK/data XDG_CONFIG_HOME=$WORK/config TMPDIR=$WORK/tmp \
  PYTHONPATH=$PSUTIL_DIR:$USER_SITE PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 \
  python3 serve/server.py --engine strata --config cfg.json --host 127.0.0.1 --port 8080
```

`cfg.json`:

```json
{"exe": "<repo>/build-orin/strata", "args": [ ...engine args below... ], "cwd": "<repo>",
 "tokenizer": "<pack>/q4/tokenizer", "model_name": "qwen3.6-35b-a3b-ud-q4_k_m", "arch": "qwen35moe",
 "lib_dirs": ["<repo>/build-orin"]}
```

At N=4 add `"parallel": 4`; the server turns it into `--batch 4` and adds `--serve`. The engine sets `CUDA_MODULE_LOADING=EAGER STRATA_Q8_PACKED=1 STRATA_MMQ_KQ=1` for itself. We set no other environment variable.

Engine args for every arm: `--native <gguf> --max-context 32768 --prefill auto --kv int8`, plus:

| Arm | Added args |
|---|---|
| N=1, no speculation | `--mtp 0` |
| N=1, MTP | `--mtp 2 --mtp-sampled` (`--mtp-sampled` only changes sampled requests; greedy requests use the normal MTP-2 path) |
| N=4 | `--mtp 2 --batch-mtp --mtp-sampled --kv-pool-tokens 131072` (32,768 per slot, one unified 131,072-token pool, the same total as TensorFold's `--context 131072`) |

Start-up lines: `every routed expert in VRAM (18.68 GiB)` (Q5: 22.83 GiB), `prompt chunk 4096` (N=1) or `1024` (N=4), `Qwen3.6 KV: format=int8`. In 4-slot mode Strata caps its prompt chunk at 1,024; a solo server uses 4,096. Servers loaded in 12 to 30 s on Q4 and 22 to 51 s on Q5.

The fork's example Orin profile is `--kv int8 --mtp 2 --batch-mtp --mtp-sampled`.

## Results

Decode tok/s from the server's own timing, median of 5 repetitions unless noted, thinking off, greedy unless marked sampled. Full three-engine table: [README](../README.md#matched-run-strata-llamacpp-tensorfold).

| Metric | `UD-Q4_K_M` (main) | `UD-Q5_K_XL` (secondary) |
|---|---:|---:|
| N=1 prose, no speculation | 34.10 | 31.20 |
| N=1 prose, MTP-2 | **51.10** (acceptance 0.79) | 45.80 (acceptance 0.76) |
| N=1 prose, sampled (T 0.6, top_p 0.95, top_k 20), MTP-2 | not run | 45.10 (acceptance 0.74) |
| N=4 prose, per stream / aggregate | 21.00 / **82.8** (acceptance 0.61) | 20.45 / 81.7 (acceptance 0.63) |
| 16k-token prompt, 4-slot server, 3 reps: prefill tok/s / TTFT / decode tok/s | 807 / 19.94 s / 49.4 | 785 / 20.51 s / 46.0 |
| power, mean / peak W: N=1 no spec; N=1 MTP; N=4; 16k | 36.9 / 46.7; 42.9 / 46.7; 41.0 / 45.2; 43.7 / 47.2 | 35.1 / 46.6; 40.0 / 46.7; 41.2 / 45.3; 43.7 / 47.5 |
| peak memory used: N=1 no spec; N=1 MTP; N=4 | 29.4; 29.1; 29.2 GiB | 34.0; 33.9; 33.5 GiB |

<!-- source: Q4 window 2026-12-04 12:42-13:17 CST, arms s0, s1, s2; Q5 window 09:03-09:32 CST, arms s0, s1, s2 -->
- Q4 against Q5: +9.3% without speculation, +11.6% with MTP-2 at N=1, +1.3% N=4 aggregate, +2.8% prefill at 16k, and 4 to 5 GiB less memory.
- llama.cpp on the same Q4 file: 40.41 without speculation and 58.66 with MTP depth 1 at N=1, 97.7 aggregate at N=4. Strata-Orin is 13 to 16% behind on those rows.
- The public post for this fork reported 40 to 41 tok/s with sampled MTP-2 on short prompts. We measured 45.1 on Q5 and did not repeat it on Q4. Greedy MTP on the same Q5 file in llama.cpp was 55.2, so that sampled Strata figure is 18% below llama.cpp's greedy MTP. This compares sampled against greedy; we did not run llama.cpp sampled.
- Watts are `tegrastats` rails VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0 sampled every 500 ms, averaged over each benchmark window, including gaps between requests.

## Known limits

- Strata prompts are not identical to the others. Strata has no `cache_prompt` field, so each request got a unique first line (about 20 to 30 tokens) to stop prefix reuse. The 16k prompt is 16,066 tokens against 16,034 for the other engines.
- KV formats differ: Strata INT8 on every arm (the fork's feature), llama.cpp f16, TensorFold bf16. INT8 against FP32 KV was not tested on Strata.
- The 16k row ran on 4-slot servers for all three engines, which caps Strata's chunk at 1,024. A solo Strata server would probably prefill 16k faster; an older Strata measured +21% from the larger chunk on this board (inference, not measured here).
- Not run: Strata N=4 without `--batch-mtp`, Strata with FP32 KV, Strata solo 16k, sampled runs on Q4 and on llama.cpp and TensorFold, N=8, quality tests, Strata's hardware VERIFY gates, sustained thermals.
- All three engines stopped at the 256-token limit on the 16k prompt.
