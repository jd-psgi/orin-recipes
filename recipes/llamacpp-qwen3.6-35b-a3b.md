# llama.cpp, Qwen3.6-35B-A3B (UD-Q4_K_M) on a Jetson AGX Orin 64 GB

Mainline llama.cpp with CUDA on sm_87. Two configurations are recorded: the 2026-12-04 runs with MTP depth 1 (the one to copy today; main numbers on `UD-Q4_K_M`, earlier numbers on `UD-Q5_K_XL` kept as secondary), and the DFlash configuration we served before we moved to TensorFold.

Platform: [README](../README.md#hardware-and-platform).

## Engine

| | |
|---|---|
| Engine | [llama.cpp](https://github.com/ggml-org/llama.cpp), mainline |
| Control run (2026-12-04) | commit `017c3a785bf2118947b3593f5f7696d4225f0306` (`--version`: `1.1.1-dev (build 55, commit 017c3a7)`), built with GNU 13.3.0 |
| Earlier serving build | master at `79c69f4` (`--version`: `1.0.0-dev (build 0, commit 79c69f4)`); the full hash was not recorded and the tree was a source copy without `.git` |
| Local patches | none |

Build (both builds had the same cache values: Release, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=87`, `GGML_NATIVE=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_FA=ON`, `LLAMA_CURL=OFF`):

```bash
export PATH=/usr/local/cuda/bin:$PATH
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 017c3a785bf2118947b3593f5f7696d4225f0306
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build --target llama-server llama-bench -j6
```

`-DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF` keep the server free of network code paths; you then download model files yourself.

## Model

| | |
|---|---|
| Model | Qwen3.6-35B-A3B, Unsloth dynamic quant `UD-Q4_K_M`, text only |
| File | `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, 22,663,387,424 bytes |
| sha256 | `0b21525e972670ed59e1812e170b27c26355381f0656ecc4e25617ece7dac58b` |
| Repo and revision | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF`, revision `5bc3e238d916f48a861bac2f8a1990a0e9b7e98d`; size and sha256 equal what Hugging Face lists |
| MTP | the file carries its own MTP block (`nextn_predict_layers` 1, tensors `blk.40.nextn.*`); `--spec-type draft-mtp` needs no second file |
| Tensor types | routed experts Q4_K gate/up with Q5_K down (37 layers) or Q6_K down (3 layers); attention, DeltaNet and shared expert Q8_0; head Q6_K. About 2.63 GB of weights read per decoded token ([bytes per token](../README.md#bytes-per-token)). |
| Earlier file (secondary results) | `Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf` from the same repo, 27,159,116,064 bytes, sha256 `9de9a9420f61a0bb59bb2ca1ea170a6a57f6821fa1deec915bcaef523730a919` (listed at revision `5bc3e238` too; first recorded as `b8efbbece76dc9103a6a45b7ed95b26c3932fc5f` from a web lookup) |
| License | Apache-2.0 (Qwen/Qwen3.6-35B-A3B) |

## Launch (control run, 2026-12-04)

N=1 (single slot):

```bash
env -i PATH=/usr/bin:/bin HOME=$HOME CUDA_VISIBLE_DEVICES=0 \
  $LLAMA/build/bin/llama-server -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --alias qwen3.6-35b-a3b \
  --host 127.0.0.1 --port 8080 -ngl 99 -fa on -np 1 -c 32768 --jinja --no-webui \
  --spec-type draft-mtp --spec-draft-n-max 1
```

Without speculation, drop the last line. N=4 used `-np 4 -c 131072` (32,768 per slot, not unified). The KV cache stayed at its default f16. The flags are the same for both files; only `-m` changes.

Notes:

- Started one server at a time, loopback only, with `env -i`.
- MTP is built in, so there is no `--spec-draft-model`. For Qwen4 the MTP head is a separate file; see [that recipe](llamacpp-qwen4-35b-a3b.md).
- A short warm-up request ran after load before any sample.

## Launch (earlier serving configuration, DFlash)

The systemd unit we served from until we moved to TensorFold. Host, port and paths are placeholders.

```ini
[Service]
User=llm
WorkingDirectory=/opt/llama.cpp
Environment=CUDA_VISIBLE_DEVICES=0
LimitMEMLOCK=infinity
ExecStart=/opt/llama.cpp/build/bin/llama-server \
  -m /opt/models/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf \
  --alias qwen3.6-35b-a3b \
  --host 127.0.0.1 --port 8080 \
  -ngl 99 -fa on --load-mode mmap+mlock \
  --ctx-size 131072 --parallel 4 \
  --slot-save-path /opt/kvcache \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --batch-size 2048 --ubatch-size 512 \
  --spec-type draft-dflash --spec-draft-model /opt/models/qwen36-35b-a3b-dflash-Q8_0.gguf --spec-draft-n-max 3 \
  --jinja --reasoning-format deepseek \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --metrics
Restart=always
RestartSec=5
```

- 4 slots of 32,768 tokens, q8_0 KV, DFlash drafter at depth 3. The drafter file is `qwen36-35b-a3b-dflash-Q8_0.gguf`; we did not record its source repository or hash.
- `LimitMEMLOCK=infinity` matters for `--load-mode mmap+mlock`. A test server started from an ssh session has a low memlock limit and behaves differently.
- This is the build at `79c69f4`; the one before it (`0e1d918`, 2026-08-20) used `--mlock` in place of `--load-mode mmap+mlock`.

## Results

`UD-Q4_K_M`, 2026-12-04 matched run, build `017c3a78`, thinking off, greedy, salted (`cache_prompt: false`), median of 5, decode tok/s from `timings.predicted_per_second`. N=4 is `-np 4 -c 131072` with MTP depth 1; the 16k prompt ran on the same 4-slot server, 3 repetitions, `max_tokens` 256, no response format:

<!-- source: run 2026-12-04 12:42-13:17 CST, arms l0, l1, l2 -->
| Metric | no speculation | MTP depth 1 |
|---|---:|---:|
| N=1 prose | 40.41 | **58.66** |
| MTP draft acceptance, prose | | 0.874 |
| N=4 prose, per stream / aggregate | not run | 22.93 / **97.7** (acceptance 0.871) |
| 16k prompt: prefill / TTFT / decode | | 858 tok/s / 18.72 s / 57.4 tok/s |
| power, mean / peak | N=1 38.2 / 43.5 W | N=1 42.7 / 45.6 W; N=4 40.6 / 46.5 W; 16k 42.6 / 45.4 W |
| peak memory used (`MemTotal` minus lowest `MemAvailable`) | N=1 27.6 GiB | N=1 28.8 GiB; N=4 29.2 GiB |

In both N=1 prose arms the reply reached the 1,000-token limit. The 16k reply was identical on all 3 repetitions and equal to TensorFold's. The same GGUF ran on Strata-Orin; see the [matched table](../README.md#matched-run-strata-llamacpp-tensorfold).

Secondary, `UD-Q5_K_XL`, same build, flags and prompts (N=1 from the 07:28-08:03 run, N=4 and 16k from the 09:03-09:32 window):

<!-- source: run 2026-12-04 07:28-08:03 CST, arms d0 and d1; window 09:03-09:32 CST, arm l2 -->
| Metric | no speculation | MTP depth 1 |
|---|---:|---:|
| N=1 prose | 37.02 | 55.23 |
| MTP draft acceptance, prose | | 0.879 |
| N=4 prose, per stream / aggregate | not run | 21.08 / 88.4 (acceptance 0.874) |
| 16k prompt: prefill / TTFT / decode | | 806 tok/s / 19.91 s / 54.2 tok/s |
| power, mean / peak: N=4; 16k | | 41.5 / 47.0 W; 43.6 / 46.4 W |
| peak memory used | N=1 29.7 GiB | N=1 30.7 GiB; N=4 32.9 GiB |

Q4 against Q5: +9.2% without speculation, +6.2% with MTP at N=1, +10.5% N=4 aggregate, +6.4% prefill at 16k, and 2 to 4 GiB less memory. The weight bytes read per token fall 9% (2.88 to 2.63 GB), because only the routed experts and the head change between the two files.

Earlier serving configuration (DFlash depth 3, build `79c69f4`, 4 slots, q8_0 KV), measured 2026-11-24 with a different harness (prose with thinking on; not comparable with the table above):

<!-- source: run 2026-11-24 to 11-25, same harness for both columns -->
| Metric | build `0e1d918` | build `79c69f4` |
|---|---:|---:|
| prefill 4k tok/s | 555.3 | 836.5 |
| prefill 16k tok/s | 550.8 | 830.1 |
| decode prose, N=1 | 51.20 | 55.68 |
| aggregate prose, N=4 | 83.70 | 79.67 (3-run median 80.32) |

The newer build was the same speed at N=4 (a 4.8% dip on one run, 3-run medians 83.59 and 80.32 for prose) and 50% faster on prefill.

## MTP against DFlash

- On llama.cpp we only ran the two drafters on different days with different harnesses, so there is no matched number. DFlash depth 3 read 55.68 tok/s on the older harness; MTP depth 1 read 55.23 on the 2026-12-04 harness (both on `UD-Q5_K_XL`).
- On TensorFold, same session, same harness, we did compare them: [MTP and DFlash2](tensorfold-qwen3.6-35b-a3b.md#mtp-and-dflash2).

## Known limits

- Both this file and the TensorFold model are 4-bit quants, but this GGUF reads 1.57x the weight bytes per token (2.63 against 1.67 GB), so the TensorFold gap includes fewer bytes read.
- N=4 was run with MTP only (below); no N=4 run without speculation.
- Speculation changes greedy text on prose with llama.cpp. The speeds are per token, so the comparison stands.
- Peak memory excludes weights left in CPU mmap pages, which `MemAvailable` counts as free.
