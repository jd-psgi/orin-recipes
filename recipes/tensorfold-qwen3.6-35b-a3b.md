# TensorFold, Qwen3.6-35B-A3B (MLX 4-bit + MTP) on a Jetson AGX Orin 64 GB

The fastest setup we measured on this board: **104.4 tok/s** decode at N=1 and **195.6 tok/s** aggregate at N=4 on a short prose prompt (greedy, thinking off, salted, median of 5; see [bench](../bench/README.md)). It is TensorFold 1.3.8 plus one local patch (c1) and one upstream backport, serving 4 slots at 131,072 tokens each.

Platform: [README](../README.md#hardware-and-platform) (L4T R39.2.1, CUDA 13.2, MAXN with `jetson_clocks`).

## Engine

| | |
|---|---|
| Engine | [TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0 |
| Release | tag `v1.3.8`, commit `fb00ac31e4823c7370006a51f60b2727c997a205` (annotated tag object `f4dd4e10b19706cd290ff13495688f46cd94443a`, published 2026-12-02) |
| Source tarball | `gh api repos/ashhart/TensorFold/tarball/v1.3.8`, sha256 `3ce0d2b86effee2a76fc82490aa119e8577992f88c85ca71dab3d507c68b7a56` |
| Release asset | `tensorfold-1.3.8-linux-aarch64.tar.gz`, sha256 `908d5444d2ab025c20723cade2d9efc9bdc0ce655909966a4ac2ad2be8cb0f9e`. The signature verifies (Ed25519 key from `packaging/runtime-trust.json`). |
| Why we build from source | The release binary has no sm_87 SASS; it runs on SASS built for other SMs. We build with `-Dsm=87` so we can add the c1 patch. A source build of untouched 1.3.4 matched the prebuilt within noise (decode prose +1.3%, prefill 4k +1.2%), so native SASS is not where the speed comes from. |
| Toolchain | Zig 0.17.0 (`minimum_zig_version` in the repo), `nvcc` 13.2.86, `-Dtarget=aarch64-linux-gnu.2.28` |

### What we run on top

1. c1, a pruned draft head for MTP ([`recipes/files/patches/c1-pruned-mtp-draft-head-v1.3.8.diff`](files/patches/c1-pruned-mtp-draft-head-v1.3.8.diff), 281 lines, applies to v1.3.8 with `patch -p1 -l`).
   - What it does: the MTP draft passes read a copy of the `lm_head` that holds only 49,471 rows (49,152 ranked token ids plus 319 special tokens, +58 MB) instead of all 248,320. The pruned scores are gathered back into a full-vocabulary row with `-inf` for pruned tokens. The verify pass keeps the full head, so a kept token cannot change; only how often a draft is accepted can.
   - Why: the `lm_head` is the biggest single read per MTP round (about 3.64 reads per round, 86.5% of peak memory bandwidth in our profile) and the draft passes are most of those reads.
   - Opt-in with `TF_QWEN_DRAFT_HEAD_K=49152`. A value of `1048576 + n` selects the first `n` ids with no ranking file.
   - The ranking is [`draft_rank_c1.txt`](files/patches/draft_rank_c1.txt) (sha256 `ead48c964eeae1f0f13b22f7b69fadc591c84a737a105831343d7dffe935e2d6`, one token id per line, best first). Copy it to `zig/src/families/qwen3_5/draft_rank_c1.txt` before building. We built it from the target model's own greedy generations on 40 generic prompts (weight 5) plus the TensorFold docs (weight 1), then every unseen pure-ASCII token, then the rest by id. We do not publish the prompt list; the ranking is token ids only.
   - Result (1.3.4, same-session baseline, medians of 5, outputs token-identical on 10 of 10 checks): decode prose +7.5% at N=1, +5.2% at N=4, +11.0% at N=16. On 1.3.8: 104.02 with c1 against 93.22 without (N=1 prose, +11.6%).
   - Draft acceptance drops about 2 points on English and code. Text far from the ranking (other scripts) accepts less. K between 32,768 and 98,304 was flat inside the noise.
   - Startup prints `qwen3_5 draft head: 49471 of 248320 vocabulary rows` when it is on.
2. Upstream keyless-loopback backport: upstream commits `c824037da` (fix) and `913b48a17` (tests), cherry-picked onto v1.3.8 with no conflicts. A server without API keys then answers `DELETE /v1/recall`, `/v1/imprint`, `/v1/slide/*`, `/v1/voices/*` and `POST /v1/slide/consolidate` only for a direct loopback caller (403 `loopback_only` otherwise). It changes no decode path. We took it because a keyless server on a network address let any caller empty the Recall record. A third upstream commit (`20f1f77ed`) touches the tokenizer and we skipped it.

Patches we tried and did not keep are in the table further down.

## Build

On the Orin, with `nice -n 19` and `-j4`. Builds ran while the server was up; the lowest `MemAvailable` was 19.8 GB. Paths are placeholders.

```bash
# 1. source
tar xzf TensorFold-v1.3.8.tar.gz && cd ashhart-TensorFold-f4dd4e1
patch -p1 -l < c1-pruned-mtp-draft-head-v1.3.8.diff            # c1, dry run first with --dry-run
cp draft_rank_c1.txt zig/src/families/qwen3_5/
# optional, for the keyless build:  git cherry-pick c824037da 913b48a17   (from a git checkout of upstream main)

# 2. all sm_87 fatbins (177 for 1.3.8; about 490 s)
nice -n 19 ionice -c3 zig build fatbins -Dtarget=aarch64-linux-gnu.2.28 \
  -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=87 -j4 --prefix out
# c1 changes one kernel file. Rebuild only that fatbin from the patched source (3 s):
nvcc -fatbin -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
  -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -std=c++20 -O3 -Izig/kernels/cuda \
  -gencode=arch=compute_87,code=sm_87 -o out/fatbin/qwen35_keep.fatbin zig/kernels/cuda/qwen35_keep.cu

# 3. link the native binary (about 650 s on the Orin; about 200 s in an arm64 Linux container off-board)
zig build native -Dtarget=aarch64-linux-gnu.2.28 -Dversion=1.3.8 -Dstrip=true -Dfatbins=$PWD/out/fatbin -j4 --prefix out-native

# 4. package: the binary plus the grammar library next to it
mkdir -p dist/bin dist/lib
cp out-native/native/bin/tensorfold-native dist/bin/
cp /path/to/release/lib/libtfgrammar.so dist/lib/     # the official 1.3.8 one, see below
sha256sum dist/bin/tensorfold-native
```

Notes:

- `zig build dist` does not run on Linux (it needs the macOS SDK), so we use `fatbins` then `native` directly.
- `libtfgrammar.so`: the official one has sha256 `71f717598c2e959ab7063dc6355b87d4d7f936bbc6e685e84067c1ba18bdc477`. Building it from xgrammar v0.2.8 (`97787376`) with dlpack `bbd2f4d3` gives the same bytes.
- Our fatbins differ from the release's by design (sm_87 only), so a source build is not byte-identical to the release binary.
- A new executable measures its CUDA window costs on first start (about 45 s). Later starts of the same binary hit a table in `$HOME` keyed by the executable's sha256 (about 20 s). The unit below keeps a copy of that `$HOME`.
- Built binaries (sha256):
  - 1.3.8 stock with our fatbins: `02531d0654f59abcf4aa58d6c2a448c63ccbb2458be86a915e69ffd279285bb3`
  - 1.3.8 + c1: `034ba2637de6a63629794ed660274e0b84072436776504e7fdffbb2a9254f44c`
  - 1.3.8 + c1 + keyless backport (the one serving the headline numbers): `64c9550930ffb0b6ec3676f52c1b80c95c2a49f74627ed6d4c2350e567577798`, `--version` prints `1.3.8`
  - Your hashes will differ unless your Zig, `nvcc` and fatbins are identical to ours.

## Model

| | |
|---|---|
| Repo | `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP` (also reachable as `Vontra/...`) |
| Revision | `81169a9bc511a27c1b4eedb77a2cd98ced431847` (HEAD later differs only in `README.md`) |
| Quant | MLX affine 4-bit, group size 64, MoE routers and the shared-expert gate at 8 bits, norms BF16. `model_type qwen3_5_moe`, 40 layers, 256 experts, top-8, one MTP layer. |
| Origin | Main weights byte-identical to `mlx-community/Qwen3.6-35B-A3B-4bit` at `38740b8`. `mtp-4bit.safetensors` holds the `mtp.*` weights of `Qwen/Qwen3.6-35B-A3B` at `995ad96`, quantized the same way. |
| License | Apache-2.0 (from Qwen/Qwen3.6-35B-A3B) |
| Total size | 20,904,565,440 bytes. TensorFold reports `model 19.54 GiB` after load. |

Files, sizes and hashes (LFS files by sha256, small files by git blob sha1):

| File | Bytes | Hash |
|---|---:|---|
| `model-00001-of-00004.safetensors` | 5,288,196,018 | sha256 `09f3e6ecb0b7af6e6a38bc8169a134c821b0924c2679b2bb8f4426ad38d032b8` |
| `model-00002-of-00004.safetensors` | 5,368,472,749 | sha256 `31dcdb1c49eebdb1505bd14e3cb33f9cf900bd2546b638f2464694ae763a033f` |
| `model-00003-of-00004.safetensors` | 5,368,324,139 | sha256 `3e66de06a1f03dade16a612a368cfce4a4c9caa4efd7d28185454384082cec03` |
| `model-00004-of-00004.safetensors` | 4,377,211,365 | sha256 `a5d0cf03519c26f8b506df6b0ba60526e5c08c8cea22d0c21ce92950e58a5422` |
| `mtp-4bit.safetensors` | 475,394,847 | sha256 `c4d7d795b06eaf39c90520940887d81c71abeda3f04f892c2ef0fbc5a8970eb4` |
| `tokenizer.json` | 19,989,343 | sha256 `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4` |
| `model.safetensors.index.json` | 215,755 | git sha1 `f714d295484e01790bad8b40c2ce49323d7d2598` |
| `config.json` | 23,591 | git sha1 `e3a2334ebf2df216742ef3ed4b784417bfffe6fc` |
| `chat_template.jinja` | 7,764 | git sha1 `a8755d827c0a7b614c246c4060dfd58ab352a8ff` |
| `vocab.json` | 6,722,759 | git sha1 `0aa0ce0658d60ac4a5d609f4eadb0e8e43514176` |
| `generation_config.json` | 202 | git sha1 `023756cfadf88e5bf69eefeee3e172f38c448d64` |
| `configuration.json` | 58 | git sha1 `d24dba949ee1fe70cc810e4c4709a0bddf4e06ba` |
| `preprocessor_config.json` | 390 | git sha1 `2ea84a437d448ff71b08df68fdd949d5cc4ebb64` |
| `processor_config.json` | 1,312 | git sha1 `a3be3e79470d0a5befe0ba5247dfad8717d84529` |
| `tokenizer_config.json` | 1,139 | git sha1 `a068e2468cff426a9b105006e74e044030a6faf4` |
| `video_preprocessor_config.json` | 385 | git sha1 `3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe` |
| `.gitattributes` | 1,570 | git sha1 `52373fe24473b1aa44333d318f578ae6bf04b49b` |
| `README.md` (at the pinned revision) | 2,054 | git sha1 `39986ea6fd1dc4dd789c7e5c837a73479c183eca` |

`mtp-4bit.safetensors` is not listed in the index, so loaders that do not draft ignore it. Check your copy with `sha256sum` on the five large files and `git hash-object` on the small ones.

## Launch

The final command, with every flag. Host, port, paths and served name are placeholders; nothing else was changed from what ran.

```bash
env -i PATH=/usr/bin:/bin HOME=$TF_HOME \
  TENSORFOLD_NO_LIVE=1 TENSORFOLD_MEMORY_RESERVE_GIB=8 TF_QWEN_DRAFT_HEAD_K=49152 \
  $TF_DIST/bin/tensorfold-native serve $MODEL_DIR \
  --host 127.0.0.1 --port 8080 --name qwen3.6-35b-a3b \
  --parallel 4 --context 131072 --prompt-cache-gib 8 \
  --drafter $MODEL_DIR \
  --recall --recall-dir $RECALL_DIR --recall-gib 0.125
```

| Setting | Value | Notes |
|---|---|---|
| `--parallel 4` | 4 slots | Each stream gets its own window. TensorFold prints `4 streams at once, 2.99 GiB each at a 131072-token window, of 29.7 GiB left after a 8.0 GiB reserve`. |
| `--context 131072` | per stream window | |
| `--prompt-cache-gib 8` | 8 GiB prompt cache | Caches in 4,096-token steps. |
| `--drafter $MODEL_DIR` | the same directory | **Required for MTP on CUDA.** Without it the startup line reads `drafts: copies only`, and N=1 decode prose is 48.66 tok/s instead of 86.23 (1.3.4, thinking-on harness; N=4 aggregate 100.97 instead of 141.71). The replies are token-identical either way. |
| `--recall`, `--recall-dir`, `--recall-gib 0.125` | Recall on, 0.125 GiB of disk | Records token ids of unsalted requests and drafts from them when text repeats. Replies stay token-identical. |
| `TF_QWEN_DRAFT_HEAD_K=49152` | c1 on | Needs the patched build. |
| `TENSORFOLD_MEMORY_RESERVE_GIB=8` | 8 GiB headroom | The Orin's RAM is shared with the OS. |
| `TENSORFOLD_NO_LIVE=1` | | Carried over from our test harness. We did not measure what it changes. |
| `env -i` | clean environment | Every variable has to ride on the `env -i` line. |
| MTP depth | default 3 | `TF_MTP_DRAFTS` 2 and 4 were slower (84.9 and 83.7 against 85.7 at N=1 prose on 1.3.4 without c1; with c1, 89.6 and 90.4 against 92.1). |

Startup lines to look for:

```
info: qwen3_5 draft head: 49471 of 248320 vocabulary rows
[tensorfold] CUDA sm_87 device 0 (Orin, memory shared with the host): model 19.54 GiB; 4 streams at once, 2.99 GiB each ...
[tensorfold] serving ... drafts: MTP (<model dir>) + copies ...
[tensorfold] recall: on, ...
```

Systemd units, in the order we applied them (each drop-in resets `ExecStart=` and replaces it):

| File | What it adds |
|---|---|
| [`tensorfold-prod.service`](files/tensorfold/tensorfold-prod.service) | Base unit: 1.3.4 build from source, MTP, 4 slots |
| [`10-c1-pruned-draft-head.conf`](files/tensorfold/10-c1-pruned-draft-head.conf) | c1 on 1.3.4 (`TF_QWEN_DRAFT_HEAD_K=49152`) |
| [`20-recall.conf`](files/tensorfold/20-recall.conf) | Recall on |
| [`30-tensorfold-1.3.8.conf`](files/tensorfold/30-tensorfold-1.3.8.conf) | 1.3.8 + c1, copied `$HOME` and Recall store |
| [`40-keyless-loopback.conf`](files/tensorfold/40-keyless-loopback.conf) | upstream keyless-loopback backport |

Install: `/etc/systemd/system/tensorfold-prod.service` plus the drop-ins under `/etc/systemd/system/tensorfold-prod.service.d/`, then `systemctl daemon-reload && systemctl restart tensorfold-prod`. A restart onto an already-measured binary (1.3.8 + c1) had the server down for 21 s.

## Results

<!-- source: run 2026-12-03 11:55 CST, prod build sha 64c95509, N=1, 5 reps, server timings, salted -->
Serving build `64c95509` (1.3.8 + c1 + keyless backport), 2026-12-03, N=1, median of 5:

| Set | decode tok/s | Notes |
|---|---:|---|
| prose (DNS prompt, greedy, 824 tokens) | **104.36** | all 5 stop; draft acceptance 545 of 806 |

<!-- source: run 2026-12-03 10:36 CST, build sha 034ba263 (1.3.8 + c1, before the keyless backport), N=4, 3 reps, 12 replies per set -->
N=4 (build `034ba263`: the same decode code without the keyless backport), 2026-12-03, 3 repetitions:

| Set | per stream, median | aggregate |
|---|---:|---:|
| prose (four public prompts) | 48.87 | **195.6** |

<!-- source: run 2026-12-04, 16k prompt, prod build -->
16k prompt (a synthetic document of 16,034 tokens, no response format, `max_tokens` 256, salted, 3 repetitions, on the serving build after the matched run): prefill 1,764 tok/s, TTFT 9.10 s (client wall time minus decode time, non-streaming), decode 107.4 tok/s. Power over that window: 43.5 W mean, 48.9 W peak (sum of three `tegrastats` rails). Peak memory used 34.8 GiB just after a restart and 42.8 GiB in steady state with the prompt cache filled.

Drafting off (2026-12-04, prod, per-request `"draft": false`, salted, alternating with drafting on within the same minute, 5 repetitions each): N=1 prose 52.86 tok/s off against 103.90 on, so MTP gains 1.97x on this prompt. Off replies are token-identical to on replies. One 16k prompt with drafting off (single sample): prefill 1,762 tok/s, TTFT 9.11 s, decode 45.7 tok/s. Without drafting TensorFold is 1.43x llama.cpp on prose (52.9 against 37.0), but the weights differ and the GGUF reads about 1.3x the bytes; the larger gap is MTP, 1.97x here against 1.49x on llama.cpp.

Repeating a request (Recall): an unsalted greedy request repeated verbatim is answered much faster on its second send, with a byte-identical reply. The benchmark numbers above do not include this effect, because salted requests bypass Recall.

### Build-to-build, same session (N=1, median of 5, tok/s)

<!-- source: lab run 2026-12-02 to 12-03, three arms on one box in one session -->
| Set | 1.3.4 + c1 | 1.3.8 + c1 | 1.3.8 stock (no c1) |
|---|---:|---:|---:|
| prose | 103.90 | 104.02 | 93.22 |

All three arms returned the same tokens on 10 of 10 requests. Upgrading from 1.3.4 to 1.3.8 changed nothing outside noise; c1 is worth about 11% on prose.

## MTP and DFlash2

Both are speculative drafters. MTP uses the model's own multi-token-prediction layer. DFlash2 is a separate block drafter (`incoai/Qwen3.6-35B-A3B-DFlash2`, revision `51ef7b69`; sha256 equal to the Hugging Face oid).

<!-- source: lab run 2026-11-28, TensorFold 1.3.7, same session -->
TensorFold 1.3.7 on the Orin, 4 slots, medians of 5, same session, MTP depth 3 (1.3.7 + c1) against DFlash2 (stock 1.3.7, because c1 does not apply to a DFlash2 drafter). On the public prose prompts MTP read 104.1 tok/s at N=1 against 111.9 for DFlash2, and 49.5 against 44.2 tok/s per stream at N=4. All arms returned the same tokens (10 of 10), so this is speed only.

- DFlash2 is a little faster for a single client and slower per stream when four streams are busy. We serve 4 slots, so we serve MTP.
- DFlash v1 (`z-lab/Qwen3.6-35B-A3B-DFlash`) is refused on CUDA in 1.3.7 (`BadDraftConfig`).
- We also compared the drafters on structured-output prompts. Those results are omitted because the prompt set is private.

Earlier, on llama.cpp: [llamacpp-qwen3.6-35b-a3b.md](llamacpp-qwen3.6-35b-a3b.md).

<!-- source: results of the 2026-11-25 comparison, thinking-on prose harness -->
MTP against no drafter on the first TensorFold build (1.3.4 from source, thinking on, a different harness from the table above): decode prose 86.23 with MTP and 48.66 without, N=4 aggregate 141.71 and 100.97.

## Tried and not kept

Each result is against a same-session baseline, medians of 5, on 1.3.4 unless noted.

| Change | Result |
|---|---|
| Deferred state-copy replay (`TF_QWEN_KEEP_LATE=1`) | +0.3% N=1, +4.0% N=4, +3.6% N=16 prose.  Dropped. |
| MoE expert kernel, 3 resident CTAs per SM | +1.5% N=1, +2.3% N=4, +2.7% N=16. Dropped. |
| `TF_QWEN35_CHUNK_SOLO=8192` | prefill 0% at 4k, +0.9% at 16k, +1.3% at 22k. Dropped. |
| `--kv-cache fp8` | KV per stream 1.73 GiB against 2.96 GiB at 131,072 tokens (-42%). Speed -1.3%, -1.6%, -2.2% on prose at N=1/4/16. Replies change on 8 of 10 requests. Lets N=16 run at 65,536 and N=32 at 32,768. Not kept. |
| Higher-precision MTP draft head (8-bit, or 4-bit requantized from BF16) | Inside noise (best +3.0%). Dropped. |
| Fewer experts per token, adaptive expert skip, relaxed draft acceptance (lossy levers on the 1.3.4 + c1 build) | No lever recommended. Top-7 and top-6 each failed a fixed-answer check on 3 of 3 runs for +1 to 2% and +4 to 8% decode; skip and relax gained no speed. |
| Depth 2 and 4 against depth 3 | Both slower (above). |

## Known limits

- Qwen4-35B-A3B does not load on TensorFold yet ([#6281](https://github.com/ashhart/TensorFold/issues/6281)).
- The c1 head is ranked on English, code and JSON text. Use the span form (`TF_QWEN_DRAFT_HEAD_K=1146880`, the first 98,304 ids) for multilingual traffic. We ran the span form quick (not at N=16) and it kept acceptance equal to baseline.
- N=16 and sampled requests were not run on the final build.
- The recipe is for 4-bit MLX weights. We have not run TensorFold on a GGUF.
