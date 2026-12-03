# Inkling-2-Mini on Intel Arc B390 (Panther Lake / Xe3) — Vulkan Backend

This branch (`inkling2-b390-vulkan`, based on upstream `ggml-org/llama.cpp@9fa7a33c`) adds Intel Xe2/Xe3 Vulkan kernels, Inkling-2 graph fusions, quantized KV flash-attention support, and load-time Inkling-2 weight folding so stock public Hugging Face GGUF weights run near the LPDDR5X memory-bandwidth ceiling on Intel Arc B390 integrated GPUs.

## Key Changes Over Upstream

### 1. Native Indexed Relative-Position Bias & Per-Token Sinks in Vulkan Flash Attention
- Eliminates the dense `[n_kv, ubatch, 24]` per-head bias buffer (which otherwise grows to 1.6–6.4 GiB at 32K–256K context and exceeds Vulkan's 4 GiB `maxStorageBufferRange`, forcing CPU fallback).
- Supports indexed relative-position bias and per-token sink logits natively across Xe prefill, split-K quantized-KV decode (`flash_attn_decode_kq.comp`), Xe 2-phase decode (`flash_attn_decode_phase_1/2.comp`), and scalar FA.
- Flattens `rel_bias @ Rcur` into a single 2D GEMM `[16, 24*T]` and accelerates `set_input_relative_pos`.

### 2. Fast Quantized (`q8_0`) KV Cache on Intel Xe3
- Vectorized `dequant_q8_0.comp` / `dequant_q4_0.comp` with coalesced 32-bit block loads and 64-bit stores (6–7x faster KV dequant for prefill).
- Dedicated split-K lane decode kernel (`flash_attn_decode_kq.comp`) streaming `q8_0` / `q4_0` K/V directly without FP16 scratch copies, halving 256K global KV memory (~4.6 GiB for 8 global-attention passes at 262,144 tokens) while accelerating deep-context decode.

### 3. Inkling-2 Graph & Dispatch Fusions
- **`GGML_OP_DEPTH_MIX` (`depth_mix.comp`)**: single-workgroup attention-residual depth mixing with contiguous `[n, T, nq]` layout and 2-barrier subgroup-shuffle softmax (plus `DEPTH_MIX_NORM_MUL` epilogue).
- **`GGML_OP_CONV_STEP` (`conv_step.comp`)**: tiled causal short-convolution + in-place state update (`T <= 8`) + fused `CONV_STEP_ADD` residual.
- **Loop controller fusions**: `loop_ctrl_down.comp` (single-pass dual-RMS dot linearity, 4 rows/WG) and `loop_ctrl_gain_mix.comp` (SIMD16 coalesced `f16vec4` gain+tanh+mix).
- **Normalization & activation fusions**: subgroup-parallel vec4 `l2_norm_sg_f32` (`MUL_L2_NORM`), fused `SITU` GLU and `MUL_MAT_ID_SITU`, specialized `topk_moe.comp` (63 GRFs, 0 spills), and elided-interior sync barrier skipping in `ggml_vk_build_graph`.
- **Load-time auto-folding (`src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`)**: automatically folds unmodified public GGUFs (`fold=1` shortconv residual/scale, lag-reversed dynamic conv projections, padded/pre-scaled relative-position bias, and F16 `[-ctrl_forget; ctrl_gain]` / `ctrl_down`) in memory in <50 ms at model load time. Disable with `LLAMA_INK_NO_AUTOFOLD=1` for parity checks.

### 4. Xe2/Xe3 Quantized Matmul & MoE Tuning
- Hoisted `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_NL` / `IQ4_XS` MMVQ shaders and Xe3 SIMD16 `MUL_MAT_ID` tiles with `MUL_MAT_ID+MUL` epilogue fusion.
- UMA zero-staging transfers and 64-byte alignment tuning for unified-memory Intel iGPUs.

## Building the Container Image

Mesa 26.2+ (`vulkan-intel`) is required for Intel Panther Lake / Arc B390 ANV support. The Arch Linux multi-stage Dockerfile builds `llama-server` with Vulkan enabled and packages a minimal runtime image:

```bash
docker build -t local-ai/inkling-2-mini-b390-vulkan -f .devops/intel-b390-vulkan.Dockerfile .
```

## Running with Official Weights

Recommended public weights: `lmstudio-community/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-Q4_K_M.gguf` + `mmproj-Inkling-2-Mini-BF16.gguf`, pinned at revision `23c938b028945d4b0fa9f71fb603b5cd1a683e71`). This build uses K-quant/Q5_0/Q8_0 weights throughout (avoiding NVFP4, which lacks hardware FP4 support on Mesa 26.2 ANV).

```bash
docker run --rm --device /dev/dri -p 8080:8080 --shm-size 4g \
  -e GGML_VK_MAX_NODES_PER_SUBMIT=500 \
  -v ~/models/Inkling-2-Mini-GGUF-23c938b0:/models:ro \
  local-ai/inkling-2-mini-b390-vulkan \
  -m /models/Inkling-2-Mini-Q4_K_M.gguf \
  --mmproj /models/mmproj-Inkling-2-Mini-BF16.gguf \
  --alias inkling-2-mini \
  --host 0.0.0.0 --port 8080 \
  --ctx-size 262144 --parallel 1 \
  --n-gpu-layers 999 --fit off \
  --flash-attn on -ctk q8_0 -ctv q8_0 \
  --batch-size 2048 --ubatch-size 1024 \
  --jinja --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --no-webui --metrics
```

## Verification

Measured on **Intel Arc B390** (Core Ultra X7 358H, Panther Lake / Xe3, 64 GB unified LPDDR5X, Mesa 26.2.5 ANV) with unmodified `lmstudio-community/Inkling-2-Mini-GGUF@23c938b0` (`Inkling-2-Mini-Q4_K_M.gguf`, `q8_0` KV, `-fa 1 -b 2048 -ub 1024 -ngl 99`, `GGML_VK_MAX_NODES_PER_SUBMIT=500`):

| Test | `LLAMA_INK_NO_AUTOFOLD=1` | Auto-fold ON (default) | Delta |
|---|---:|---:|---:|
| `llama-bench` `pp1024` (`d=0`) | `585.35 ± 4.89` tok/s | **`635.76 ± 3.19` tok/s** | **+8.6%** |
| `llama-bench` `tg128` (`d=0`) | `23.77 ± 0.03` tok/s | **`25.47 ± 0.17` tok/s** | **+7.2%** |
| `llama-bench` `pp1024` (`d=32768`) | — | **`349.70 ± 21.33` tok/s** | — |
| `llama-bench` `tg128` (`d=32768`) | — | **`22.40 ± 0.16` tok/s** | — |
| `llama-perplexity` (33 chunks, `c=2048`) | `2.6395 ± 0.02804` (`3.59 s/pass`) | **`2.6412 ± 0.02807`** (`3.24 s/pass`) | `+0.06σ` (`+10.8%` speed) |

- Prior Vulkan backend op tests on the base `b390-top3` shader stack: 13,161/13,161 `test-backend-ops` passed on `Vulkan0` (`spirv-val --target-env vulkan1.3` clean).
- Full 6-gate `local-ai-registry` Lab acceptance results, vision check, and host memory logs live in `local-ai-registry` under `data/sources/inkling2-mini-b390-vulkan/`.
