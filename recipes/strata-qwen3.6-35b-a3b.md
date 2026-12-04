# Strata-Orin, Qwen3.6-35B-A3B (UD-Q5_K_XL) on a Jetson AGX Orin 64 GB

Strata-Orin is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT) with an AGX Orin port, unified INT8 KV, prefix checkpoints, sampled MTP and KV preallocation. This is the run that matches it against llama.cpp on the same GGUF. TensorFold cannot load GGUF files, so it ran its own 4-bit MLX checkpoint; that difference applies to every TensorFold number.

Platform: [README](../README.md#hardware-and-platform). Measured 2026-12-04, one lab window.

## Engine

| | |
|---|---|
| Source | `https://github.com/moontato/Strata-Orin`, branch `jetson-orin-next`, commit `c85038134e78257089492d55589bd8f0fc5c0e94` (`git describe`: `v0.1.45-23-gc8503813`; `strata --version` prints `strata 0.1.45`). The fork has no releases. |
| ggml | `https://github.com/ggml-org/llama.cpp` at `3cf03257f219afbe7334045ff7c6a06ac68c627d`, the commit v0.1.45 pins, passed as `STRATA_GGML_DIR` |
| Local patches | none |
| Toolchain | CUDA 13.2 (`nvcc` 13.2.86), gcc 13.3.0, cmake 3.28.3, ninja 1.11.1, Python 3.12.3 |

The fork's guide targets CUDA 12.6 and gcc 11, and its README says the port is "not yet tested on Orin". We built with CUDA 13.2 and gcc 13 and did not run its hardware VERIFY gates. Output looked correct: one of three 16k-prompt replies matched the other engines exactly (the other two differed slightly).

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

Tokenizer pack, read from the GGUF: `python3 tools/strata_tokenizer.py --gguf <gguf> --out pack/q5`.

## Model

The same file llama.cpp used: [llama.cpp Qwen3.6 recipe](llamacpp-qwen3.6-35b-a3b.md#model). `Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf`, 27,159,116,064 bytes, sha256 `9de9a9420f61a0bb59bb2ca1ea170a6a57f6821fa1deec915bcaef523730a919`. It loaded as is; every expert type (Q5_K, Q6_K, Q8_0) is accepted, and "every routed expert in VRAM (22.83 GiB)". MTP uses the GGUF's built-in MTP block, so no second file is needed.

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
 "tokenizer": "<pack>/q5/tokenizer", "model_name": "qwen3.6-35b-a3b-ud-q5_k_xl", "arch": "qwen35moe",
 "lib_dirs": ["<repo>/build-orin"]}
```

At N=4 add `"parallel": 4`; the server turns it into `--batch 4` and adds `--serve`. The engine sets `CUDA_MODULE_LOADING=EAGER STRATA_Q8_PACKED=1 STRATA_MMQ_KQ=1` for itself. We set no other environment variable.

Engine args for every arm: `--native <gguf> --max-context 32768 --prefill auto --kv int8`, plus:

| Arm | Added args |
|---|---|
| N=1, no speculation | `--mtp 0` |
| N=1, MTP | `--mtp 2 --mtp-sampled` (`--mtp-sampled` only changes sampled requests; greedy requests use the normal MTP-2 path) |
| N=4 | `--mtp 2 --batch-mtp --mtp-sampled --kv-pool-tokens 131072` (32,768 per slot, one unified 131,072-token pool, the same total as TensorFold's `--context 131072`) |

Start-up lines: `every routed expert in VRAM (22.83 GiB)`, `prompt chunk 4096` (N=1) or `1024` (N=4), `Qwen3.6 KV: format=int8`. In 4-slot mode Strata caps its prompt chunk at 1,024; a solo server uses 4,096. Servers loaded in 22 to 51 s.

The fork's example Orin profile is `--kv int8 --mtp 2 --batch-mtp --mtp-sampled`.

## Results

Decode tok/s from the server's own timing, median of 5 repetitions unless noted, thinking off, greedy unless marked sampled. Full three-engine table: [README](../README.md#matched-run-strata-llamacpp-tensorfold).

| Metric | Strata-Orin `c8503813` |
|---|---:|
| N=1 prose, no speculation | 31.20 |
| N=1 prose, MTP-2 (acceptance 0.76) | **45.80** |
| N=1 prose, sampled (T 0.6, top_p 0.95, top_k 20), MTP-2 (acceptance 0.74) | 45.10 |
| N=4 prose, per stream / aggregate (acceptance 0.63) | 20.45 / 81.7 |
| 16k-token prompt, 4-slot server, 3 reps: prefill tok/s / TTFT / decode tok/s | 785 / 20.51 s / 46.0 |
| power, mean / peak W: N=1 no spec; N=1 MTP; N=4; 16k | 35.1 / 46.6; 40.0 / 46.7; 41.2 / 45.3; 43.7 / 47.5 |
| peak memory used: N=1 no spec; N=1 MTP; N=4 | 34.0; 33.9; 33.5 GiB |

<!-- source: run 2026-12-04 09:03-09:32 CST, arms s0, s1, s2 -->
- The public post for this fork reported 40 to 41 tok/s with sampled MTP-2 on short prompts. We measured 45.1. Greedy MTP on the same file in llama.cpp was 55.2, so the sampled Strata figure is 18% below llama.cpp's greedy MTP (a sampled-against-greedy comparison; we did not run llama.cpp sampled).
- Watts are `tegrastats` rails VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0 sampled every 500 ms, averaged over each benchmark window, including gaps between requests.

## Known limits

- Strata prompts are not identical to the others. Strata has no `cache_prompt` field, so each request got a unique first line (about 20 to 30 tokens) to stop prefix reuse. The 16k prompt is 16,065 tokens against 16,034 for the other engines.
- KV formats differ: Strata INT8 on every arm (the fork's feature), llama.cpp f16, TensorFold bf16. INT8 against FP32 KV was not tested on Strata.
- The 16k row ran on 4-slot servers for all three engines, which caps Strata's chunk at 1,024. A solo Strata server would probably prefill 16k faster; an older Strata measured +21% from the larger chunk on this board (inference, not measured here).
- Not run: Strata N=4 without `--batch-mtp`, Strata with FP32 KV, Strata solo 16k, sampled runs on llama.cpp and TensorFold, N=8, quality tests, Strata's hardware VERIFY gates, sustained thermals.
- All three engines stopped at the 256-token limit on the 16k prompt.
