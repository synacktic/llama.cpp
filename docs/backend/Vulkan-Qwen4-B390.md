# Qwen4-35B-A3B on Intel Arc B390 (Panther Lake / Xe3) — Vulkan Backend

This branch (`qwen4-b390-vulkan`, built atop `synacktic/llama.cpp@94b31f9ba` and upstream Qwen4 / Vulkan support `#33626`, `#33380`, `#33221`, `#33197`, `#33778`, `#33705`, `#31764`, `#33777`, `#33709`) adds Intel Xe2/Xe3 Vulkan kernels, Qwen4 Sparse Attention (QSA) fusions, load-time weight auto-folding, transfer-aware compute-only barriers, fused MTP sync+draft, and model-owned quantized MTP head support so unmodified public Hugging Face `Qwen4-35B-A3B` GGUF weights sustain **~42.85 tok/s** generation (`+58.0%` via built-in MTP `n-max=2`) and **>749 tok/s** prefill even at **185K context** on Intel Arc B390 integrated GPUs.

## Key Changes Over Upstream

### 1. Load-Time Qwen4 Auto-Folding, 3-Op `HC_POST_GATE`, and Fused Dilated PLE Conv+SiLU (`11ec973f0`)
- **In-memory auto-fold (`src/models/qwen4exp.cpp`)**: converts `ffn_gate_inp` F32→F16, `ple_conv1d`→F32, and pre-scales `hc_*_norm` by `1/hc` at model load time so unmodified official Hugging Face GGUFs hit fast Vulkan paths with zero disk preprocessing. Disable with `LLAMA_QWEN4_NO_FOLD=1` for parity checks.
- **3-op `HC_POST_GATE`**: bit-exact fused hyper-connection post-gate reduction.
- **Fused dilated PLE causal conv + SiLU (`ssm_conv.comp`)**: executes Qwen4's dilated per-layer embedding convolution + activation in a single dispatch (~29× faster).

### 2. Sparse QSA Xe Flash Attention, Mask-First Prefill Skip, and `O(N)` Radix Top-K (`b9aab5984`)
- **`topk_radix_select.comp`**: routes `K >= 128` `TOP_K` (including Qwen4 QSA `K=512`) to single-pass `O(N)` radix-select with `BLOCK_SIZE=256` on Intel Xe2/Xe3 and `subgroupBallot`/`subgroupVote` histogram and output coalescing. Cuts QSA `TOP_K K=512` prefill by **53.7×** (`348.8 ms → 6.5 ms`) and decode by **10×** (`~1.8 ms → 0.17 ms`).
- **`flash_attn_prefill_xe_sd.comp` (`MASK_FIRST_BIT`)**: evaluates the 1 KB mask tile before loading the 16 KB K tile when `n_kv_max > 0 && KV > n_kv_max`, skipping all-`-inf` tiles during sparse prefill with zero overhead on dense prefill.
- **`flash_attn_decode_mla_xe.comp` (`SPARSE=1`)**: brings QSA decode (`N=1`), MTP speculative verify (`N=2`, `T_TILE=1`), and deep sparse prefill (`KV >= 16 * n_kv_max`) onto the Intel Xe coopmat kernel instead of falling back to scalar FA or scanning the full KV cache.

### 3. Vectorized Copy/Mask/Compact Shaders, B-Stride Padding & `Q8_0` Decode Tuning (`e84738e26`)
- **`contig_copy.comp`**: aligned `vec4 → f16vec4` / `bf16x4` fast paths eliminate scalar 2-byte DRAM stores during matmul B staging (`-23%` on Qwen4 hyper-connection `m=260, k=8192` prefill, `7.1×` faster BF16 `m=128`).
- **Intel Xe2/Xe3 F16 B-stride padding**: pads staged F16 B row strides by `+64` elements (`+128 B`) when `K >= 4096` is a multiple of `2048` to eliminate 8 KB / 16 KB L1/L2 cache-set aliasing.
- **Small-M `Q8_0` decode**: skips `Q8_1` activation quantization overhead on Intel Xe2/Xe3 for `m <= 512, k >= 4096`.
- **`uvec4` `top_k_mask.comp` and `f16vec4` `flash_attn_sparse_compact.comp`**: 4–8× wider vectorized memory traffic with subgroup-coalesced ascending index compaction.

### 4. Intel Xe XMX Coopmat Prefill & SIMD16 Decode for `LIGHTNING_INDEXER` (`99617787d`)
- **`lightning_indexer_xe.comp`**: `64×32` XMX `8×16×16` cooperative-matrix prefill shader (20.6 KB SLM, `K_F32` specialization constant) cutting 8K prefill indexer time by **4.2–4.8×** (`25.1 ms → 5.2 ms`).
- **`lightning_indexer_decode.comp`**: SIMD16 decode shader (`T_TILE=1/2/4`, 16 keys/WG, `K_F32`) cutting decode indexer latency by **~10×** (`157 µs` at 16K, `416 µs` at 64K across 10 QSA layers).

### 5. Fused `GET_ROWS+LIGHTNING_INDEXER` and `TOP_K_MASK+SPARSE_FA` (`1e1749fc4`)
- **`GET_ROWS_LIGHTNING_INDEXER` (`K_GATHER=1`)**: reads F16 pooled keys directly from `kpool_cache.pooled` via `pool_cells[]` inside the indexer shader (`5×` less DRAM traffic; eliminates ~1.5 ms/tok at 64K and ~4.8 ms/tok at 185K).
- **`TOP_K_MASK_FA` (`flash_attn_sparse_from_topk.comp` + `SPARSE=2` zero-mask skip + head-major WG mapping)**: a 256-thread SLM 9-stage bitonic sort emits sorted sparse KV indices directly from `TOP_K` in `O(n_top)`, bypassing both the dense `TOP_K_MASK` write and the `O(KV)` `FLASH_ATTN_SPARSE_COMPACT` scan while skipping random mask reads inside `flash_attn_decode_mla_xe.comp`.
- **Graph-optimizer pattern protection (`ggml_vk_graph_optimize`)**: preserves both 3-op QSA patterns (`keep_pattern`, `add_pattern_alloc_deps`, and lookahead guards) so all **10/10** QSA layers fuse cleanly.

### 6. Compute-Only Barriers, Fused MTP Sync+Draft & Model-Owned Quantized MTP Head (`16bd712ec`)
- **Transfer-aware `GGML_VK_COMPUTE_BARRIER_ONLY=1`**: tracks `has_transfer_pending` on `vk_context_struct` so compute-to-compute barriers omit transfer stages while buffer copies and fills always emit full transfer+compute barriers (`11,795/11,795` `test-backend-ops` PASS; `+1.6%` decode at zero extra VRAM).
- **Strided `SIGMOID_MUL` fusion**: relaxes unary+mul contiguity checks to inner-contiguous rows (`nb[0] == ggml_type_size(type)`), fusing all **82/82** `SIGMOID_MUL` ops in Qwen4.
- **Fused MTP `sync+draft` (`common/speculative.cpp`)**: defers multi-token verify sync rows on pure-KV draft contexts (`COMMON_CONTEXT_SEQ_RM_TYPE_PART`) and merges them with the next `draft()` batch, saving `~1.24–1.45 ms/step` (`+1.4 tok/s`; opt-out via `LLAMA_MTP_NO_FUSE_SYNC=1`).
- **Model-owned draft-only quantized MTP LM head (`LLAMA_MTP_HEAD_QUANT=q4_K|q3_K|q4_0|q2_K`)**: requantizes only the active `LLAMA_MTP_HEAD_ROWS` slice into an auxiliary buffer owned by `llama_model::add_aux_buffer()` (freed cleanly on unload; target `model.output` stays untouched). Combined with partial-vocab host logit copy (`-inf` tail fill instead of GPU `FILL+CONCAT`) and 2D `eh_proj` reshape, `LLAMA_MTP_HEAD_QUANT=q4_K` with `98304` rows and CPU sampling pushes built-in MTP decode from `38.57 → 40.82 tok/s` (`+5.8%`) while keeping high draft acceptance (`~0.83`).

### 7. `RMS_NORM_MUL_SIGMOID_MUL`, `SILU_MUL_MAT`, `Q8_0` MMV A-Hoisting & Small-M Prefill F16-Staging Skip (`fa1b8cd05`)
- **`RMS_NORM_MUL_SIGMOID_MUL`**: extends `rms_norm_mul_silu_mul.comp` with a `use_sigmoid` push constant and `GGML_OP_VIEW` matching to fuse all 30 GDN `RMS_NORM + MUL + VIEW + SIGMOID + MUL` chains into one zero-SLM subgroup dispatch (`+1.53 tok/s` `pp2`, `+0.65 tok/s` `tg128`, `-24.2 ms` `pp2048`).
- **`SILU_MUL_MAT` & `mul_mat_vec.comp` A-load hoisting**: hoists quantized `A` loads/dequantization across `NUM_COLS <= 4` and fuses `SILU(B)` directly onto strided `F32` `B` (`MAT_VEC_FUSION_FLAGS_SILU_B`), eliminating 81 `SILU` dispatches + 81 barriers in HC blocks (`100.000%` token-identical to unfused `SILU + Q8_0_F32`).
- **Intel Xe2/Xe3 `Q8_0` `n <= 4` MMVQ heuristic**: routes short-K (`k <= 512`, avoiding 50% idle SIMD16 lanes at `k=256` with `K_PER_ITER=32`) and small-M large-K (`m <= 512, k >= 4096`) `Q8_0` projections to exact-`F32` `mul_mat_vec`, pushing `pp2` to **`52.00 ± 0.34 tok/s`** (`+5.4%`) and `tg128` to **`29.76 tok/s`** (`+3.8%`) while cutting PPL delta vs exact CPU FP32 by **3.6×–4.1×**.
- **Small-M / large-K prefill F16-staging skip**: skips `F32 → F16` B staging in `ggml_vk_mul_mat_q_f16` on Intel Xe2/Xe3 when `m <= 512 && k >= 4096`, cutting `hc_down_inject` (`m=260, k=8192`) from `141.6 ms → 84.9 ms` (`1.66×` faster) and lifting `pp2048 @ d=0` to **`1,313.06 tok/s`** and `pp2048 @ d=16384` to **`1,006.47 tok/s`** (`RMS Δp = 0.000%`).
- **Zero-copy attention gate (`src/models/qwen4exp.cpp`)**: drops redundant `ggml_cont_2d` on the 3D strided attention `gate` view using strided `SIGMOID_MUL` fusion (`Same top p = 100.000%`, `RMS Δp = 0.000%`).

### 8. Upstream Global MTP `hnorm` (`#33778`), `IQ4_NL` Scalar MMQ (`#31764`) & Safety Fixes (`f2d753f29`)
- **Global `hc * n_embd` `nextn.hnorm` (`#33778`)**: normalizes the MTP hidden state across the full `hc * n_embd` (`8192`) width instead of per HC stream (`[2048, 4]`), matching vLLM/SGLang reference MTP on self-fed draft steps (`n-max >= 2`). Unlocks `--spec-draft-n-max 2 --spec-draft-p-min 0 --spec-draft-sampling probabilistic`, raising Mean4 from `40.74 → 42.85 tok/s` (`+5.2%`, winning across all 5 tasks: `code 39.39`, `code_edit 41.83`, `math 47.62`, `prose 42.58`, `story 37.70`) while maintaining 98%+ compute-graph reuse.
- **Vulkan `rms_norm_mul_rope` OOB clamp (`#33705`) & `IQ4_NL` scalar integer-dot MMQ (`#31764`)**: prevents OOB reads in `rms_norm.comp` and adds `IQ4_NL` scalar MMQ shaders plus accurate shared-memory LUT sizing for `IQ4_NL`/`IQ4_XS`/`MXFP4`/`NVFP4` (`4,735/4,735` `test-backend-ops` PASS).
- **Server & backend safety (`#33777`, `#33709`)**: clears cached slot prompts on aborted decode and skips zero-size async backend tensor reads.

## Building From Source (Linux Host)

Mesa 26.2+ (`vulkan-intel`) is required for Intel Panther Lake / Arc B390 ANV support.

```bash
cmake -S llama.cpp -B llama.cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build llama.cpp/build --target llama-server -j"$(nproc)"
```

An Arch Linux multi-stage container recipe is also available at `.devops/intel-b390-vulkan.Dockerfile`.

## Running With Official Weights

Recommended public weights: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M` 2-shard split + `mmproj-BF16.gguf`, pinned at revision `85a51187d937d87d799be9a10fa30732ee31432c`). The 10.73 GiB per-layer n-gram embedding table (`per_layer_token_embd.weight`) stays lazily memory-mapped on NVMe SSD (`-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on`), while the entire 35B MoE backbone, 256K `f16` KV cache, built-in MTP head, and BF16 vision projector stay GPU-resident.

```bash
LLAMA_MTP_HEAD_ROWS=98304 \
LLAMA_MTP_HEAD_QUANT=q4_K \
GGML_VK_COMPUTE_BARRIER_ONLY=1 \
GGML_VK_MAX_NODES_PER_SUBMIT=1500 \
GGML_VK_RM_IQ=2 \
llama.cpp/build/bin/llama-server \
  -m models/Qwen4-35B-A3B-GGUF-85a51187/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mmproj models/Qwen4-35B-A3B-GGUF-85a51187/mmproj-BF16.gguf \
  --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port 18080 \
  --ctx-size 262144 --parallel 1 \
  --n-gpu-layers 999 --fit off \
  --flash-attn on --cache-type-k f16 --cache-type-v f16 \
  --batch-size 4096 --ubatch-size 2048 --ctx-checkpoints 4 --cache-ram 0 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0 --spec-draft-sampling probabilistic \
  --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --no-webui --metrics
```

## Verification

Measured on **Intel Arc B390** (Core Ultra X7 358H, Panther Lake / Xe3, 64 GB unified LPDDR5X, Mesa 26.2.5 ANV) with unmodified `unsloth/Qwen4-35B-A3B-GGUF@85a51187` (`UD-Q4_K_M` + `mmproj-BF16.gguf`, `f16` KV).

### 1. `llama-bench` Progression (Raw Decode & Prefill, `-fa 1 -ctk f16 -ctv f16 -b 4096 -ub 2048 -ot per_layer_token_embd=CPU`)

| Test | Baseline (`342400a15`) | Commit 1 (`11ec973f0`) | Commit 2 (`b9aab5984`) | Commit 3 (`e84738e26`) | Commit 5 (`1e1749fc4`) | Commit 7 (`fa1b8cd05`) | Total Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pp2048` (`d=0`) | `958.88` t/s | `1057.68` t/s | `1116` t/s | `1138.82` t/s | `1136.98` t/s | **`1313.06 ± 13.63` t/s** | **+36.9%** |
| `tg128` (`d=0`) | `27.08` t/s | `28.00` t/s | — | `28.04` t/s | `28.40` t/s | **`29.76 ± 0.17` t/s** | **+9.9%** |
| `pp2` (`d=0`) | — | — | — | — | — | **`52.00 ± 0.34` t/s** | `38.5 ms` verify |
| `pp2048` (`d=16384`) | `324.56` t/s | `324.56` t/s | `830.91` t/s | `838.60` t/s | `839.32` t/s | **`1006.47 ± 6.72` t/s** | **3.10×** |
| `tg128` (`d=16384`) | `25.30` t/s | `25.30` t/s | `26.45` t/s | `26.95` t/s | **`27.22 ± 0.22` t/s** | — | **+7.6%** |
| `pp2048` (`d=65536`) | — | `564.95` t/s | `660.68` t/s | — | **`835.84` t/s** | — | **+48.0%** (vs C1) |
| `tg64` (`d=65536`) | — | — | — | `24.35` t/s | **`26.31` t/s** | — | **93% of `d=0`** |
| `pp2048` (`d=184320`) | — | — | — | — | **`749.30` t/s** | — | **2.31× faster at 185K than baseline at 16K** |
| `tg32` (`d=184320`) | — | — | — | — | **`22.53` t/s** | — | plain decode before MTP |

### 2. Speculative Decoding (`llama-server`, 256K `f16` KV + BF16 mmproj, `temp=1.0 top_p=0.95 top_k=20 min_p=0.0`)

| Configuration | Mean4 (`code/edit/math/prose`) | Story | Vision (`"Red"`) | Startup | Extra Draft File |
|---|---:|---:|---:|---:|---|
| Plain (`f16` KV, no spec) | `27.12` tok/s | `27.31` tok/s | PASS (`26.94` t/s) | 15 s | None |
| **`draft-mtp` (`n=2`, `prob`, `98304`, `q4_K`, `fuse_sync`, `#33778` global `hnorm`)** | **`42.85` tok/s (+58.0%)** | **`37.70` tok/s** | **PASS (`43.8+` t/s)** | **~22 s** | **None (built-in)** |
| `draft-mtp` (`n=1`, `prob`, `98304`, `q4_K`, `fuse_sync`, `COMPUTE_BARRIER_ONLY=1`) | `40.82` tok/s (+50.5%) | `37.10` tok/s | PASS (`43.83` t/s) | ~23 s | None (built-in) |
| `draft-mtp` (`n=1`, `prob`, `98304`, `q3_K`, `fuse_sync`, `COMPUTE_BARRIER_ONLY=1`) | `40.34` tok/s | `36.14` tok/s | PASS (`37.42` t/s) | ~17 s | None (built-in) |
| `draft-mtp` (`n=1`, `prob`, `98304`, `q4_K` + `--spec-draft-backend-sampling`) | `40.08` tok/s | `36.60` tok/s | — | ~28 s | None (built-in) |
| `draft-mtp` (`n=1`, `prob`, `98304`, `q4_0`, `fuse_sync`, `COMPUTE_BARRIER_ONLY=1`) | `39.97` tok/s | `36.64` tok/s | — | ~19 s | None (built-in) |
| `draft-mtp` (`n=1`, `prob`, `98304`, `Q8_0`, Commit 5 baseline) | `38.57` tok/s (+42.2%) | `35.33` tok/s | PASS (`34.36` t/s) | 15 s | None (built-in) |
| `ngram-mod,draft-mtp` (`n=1`, `probabilistic`, `98304`) | `38.47` tok/s | `34.74` tok/s | — | 13 s | None |
| `draft-dflash2` (`n=3`, `probabilistic`, `98304`) | `37.31` tok/s (`30.86` prose) | `36.68` tok/s | — | 20 s | Required (`Q8_0`) |

### 3. Accuracy, Unit Tests & Long-Context Recall
- **Unit tests**: `11,795/11,795` `test-backend-ops -b Vulkan0 -o MUL,UNARY,RMS_NORM,LIGHTNING_INDEXER,TOP_K,FLASH_ATTN_EXT,MUL_MAT,MUL_MAT_ID,GET_ROWS,CPY,CONT,CONCAT,FILL` PASS with `GGML_VK_COMPUTE_BARRIER_ONLY=1`.
- **Numerical parity (`LIGHTNING_INDEXER` XMX vs pure FP32)**: full-tensor check across all 50 8K Qwen4 calls (`100M+` elements) matched pure FP32 reference to `<= 6.2e-6` with `512/512` top-512 index overlap; against pure-FP32 ground-truth logits at 8K context, `lightning_indexer_xe.comp` achieved lower KLD (`0.0447`, `Same top p = 95.02%`) than upstream FP16-dot `lightning_indexer.comp` (`0.0482`, `Same top p = 94.75%`).
- **Commit 5 & Commit 6 parity**: 8K KLD vs Commit 4 (`NO_LI_GATHER=1 NO_TKM_FA=1`) and with `GGML_VK_COMPUTE_BARRIER_ONLY=1` are bit-exact (`Same top p = 100.000%`, `RMS Δp = 0.000%`).
- **Commit 7 parity (`fa1b8cd05`)**: `skip_f16_b_small_m` and zero-copy attention `gate` are bit-exact (`Same top p = 100.000%`, `RMS Δp = 0.000%`); against exact CPU FP32 reference (`-ngl 0`, 512 tok, `PPL = 1.8725`), Commit 7 reduces Vulkan ΔPPL by **3.6×** on prefill (`+0.0309 → +0.0086`, KLD `0.0266 → 0.0233`) and **4.1×** on `-ub 2` decode (`+0.1002 → +0.0244`, KLD `0.0444 → 0.0372`).
- **57K Needle-in-a-Haystack (`57,166` tokens, built-in MTP `n=1` + `COMPUTE_BARRIER_ONLY=1`)**: exact recall (`"74921"`) at **`833.0 tok/s`** prefill and **`37.19 tok/s`** decode.
- Full 6-gate `local-ai-registry` Lab acceptance results, vision check, and 1 Hz host memory logs live in `local-ai-registry` under `data/sources/qwen4-35b-a3b-b390-vulkan/`.
