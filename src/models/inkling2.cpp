#include "models.h"
#include "../llama-impl.h"
#include "../llama-memory-hybrid-iswa.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

void llama_model_inkling2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_QK_CLIP,           hparams.f_qk_clip);
    ml.get_key(LLM_KV_ATTN_RES_BLOCK_SIZE,         hparams.attn_res_block_size);
    ml.get_key(LLM_KV_SHORTCONV_L_CACHE,           hparams.n_shortconv_l_cache);

    // relative-position bias, and the log-scaled positions of the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_LENGTH, hparams.n_relative);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_EXTENT, hparams.n_relative_extent);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_CLIP,   hparams.f_relative_clip);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_FLOOR, hparams.n_log_scale_floor);
    ml.get_key(LLM_KV_ATTENTION_LOG_SCALE_ALPHA, hparams.f_log_scale_alpha);

    // the embedding and output tensors are padded past the vocabulary
    ml.get_key(LLM_KV_VOCAB_SIZE,          hparams.n_vocab_padded);
    ml.get_key(LLM_KV_VOCAB_SIZE_UNPADDED, hparams.n_vocab_unpadded);

    // MoE
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    ml.get_key(LLM_KV_ACTIVATION_SITU_BETA,        hparams.situ_beta);
    ml.get_key(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, hparams.situ_linear_beta);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);

    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING, hparams.f_final_logit_softcapping, false);

    // sliding window
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,         hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    if (n_pattern != hparams.n_layer() || !hparams.n_relative || !hparams.n_relative_extent || !hparams.n_swa ||
        !hparams.attn_res_block_size || !hparams.n_log_scale_floor || hparams.n_shortconv_l_cache < 2 ||
        hparams.n_shortconv_l_cache > 64 || hparams.n_relative_extent > INT32_MAX || hparams.n_swa > INT32_MAX ||
        !hparams.n_vocab_unpadded || hparams.n_vocab_unpadded > hparams.n_vocab_padded) {
        throw std::runtime_error("inkling2: invalid dimensions, vocabulary, or layer pattern");
    }

    for (float value : {hparams.f_norm_rms_eps, hparams.f_qk_clip, hparams.f_relative_clip, hparams.situ_beta, hparams.situ_linear_beta}) {
        if (!std::isfinite(value) || value <= 0.0f) {
            throw std::runtime_error("inkling2: normalization, clipping and scaling parameters must be finite and positive");
        }
    }

    if (!std::isfinite(hparams.f_log_scale_alpha) || hparams.f_log_scale_alpha < 0.0f) {
        throw std::runtime_error("inkling2: invalid logarithmic scale");
    }

    {
        uint32_t f = 0;
        ml.get_key(std::string(llm_arch_name(ml.get_arch())) + ".fold", f, false);
        fold      = f >= 1;
        fold_proj = f >= 2;
    }

    hparams.swa_type                = LLAMA_SWA_TYPE_STANDARD;
    hparams.expert_router_f32       = true;
    hparams.expert_weights_norm_eps = 1e-20f;

    // no RoPE, the relative-position bias carries the positions
    hparams.rope_pattern.fill(false);

    // the convolution state keeps K, V, the attention output and the FFN output of the widest layer
    uint64_t n_channels_max = 0;

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (!hparams.n_head_kv(il) || hparams.n_head(il) % hparams.n_head_kv(il) ||
            hparams.n_embd_head_k(il) != hparams.n_embd_head_v(il) || !hparams.n_expert_used(il) ||
            hparams.n_expert_used(il) > hparams.n_expert || !hparams.n_ff_exp(il)) {
            throw std::runtime_error("inkling2: invalid attention or expert dimensions");
        }

        n_channels_max = std::max<uint64_t>(n_channels_max, 2ull * hparams.n_embd_k_gqa(il) + 2ull * hparams.n_embd);
    }

    if (n_channels_max * (hparams.n_shortconv_l_cache - 1) > UINT32_MAX) {
        throw std::runtime_error("inkling2: convolution state is too large");
    }

    hparams.n_sconv_channels = n_channels_max;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_inkling2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    if (hparams.n_vocab_unpadded != vocab.n_tokens()) {
        throw std::runtime_error("inkling2: tokenizer size must equal the unpadded vocabulary size");
    }

    const int64_t n_vocab_padded = hparams.n_vocab_padded;
    const int64_t n_rel          = hparams.n_relative;
    const int64_t n_conv         = hparams.n_shortconv_l_cache;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,      "weight"),    {n_embd, n_vocab_padded}, 0);
    tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);

    // output
    output           = create_tensor(tn(LLM_TENSOR_OUTPUT,           "weight"), {n_embd, n_vocab_padded}, 0);
    prec_policy.set_acc(output, GGML_PREC_F32);
    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    output_res_query = create_tensor(tn(LLM_TENSOR_OUTPUT_RES_QUERY, "weight"), {n_embd}, 0);

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];

        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_head_kv   = hparams.n_head_kv(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_ff_exp    = hparams.n_ff_exp(i);
        const int64_t n_extent    = hparams.is_swa(i) ? hparams.n_swa : hparams.n_relative_extent;

        // attention
        if (fold_proj) {
            // one matrix, rows [k; k_conv_proj; v; v_conv_proj; q; rel; gate; sink] (conv_proj in full-attention layers)
            const int64_t n_cp = hparams.is_swa(i) ? 0 : n_conv*n_head_kv;
            const int64_t n_kg = n_embd_head*n_head_kv + n_cp;
            const int64_t n_qg = 2*n_embd_head*n_head + n_rel*n_head + n_head;
            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, 2*n_kg + n_qg}, 0);
        } else {
            layer.wq             = create_tensor(tn(LLM_TENSOR_ATTN_Q,         "weight", i), {n_embd, n_embd_head*n_head}, 0);
            layer.wk             = create_tensor(tn(LLM_TENSOR_ATTN_K,         "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
            layer.wv             = create_tensor(tn(LLM_TENSOR_ATTN_V,         "weight", i), {n_embd, n_embd_head*n_head_kv}, 0);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), {n_embd, n_embd_head*n_head}, 0);
            layer.attn_sink_proj = create_tensor(tn(LLM_TENSOR_ATTN_SINK_PROJ, "weight", i), {n_embd, n_head}, 0);
            layer.attn_rel       = create_tensor(tn(LLM_TENSOR_ATTN_REL,       "weight", i), {n_embd, n_rel*n_head}, 0);
        }
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), {n_embd_head*n_head, n_embd}, 0);
        layer.attn_q_clip = create_tensor(tn(LLM_TENSOR_ATTN_Q_CLIP, "weight", i), {n_embd_head, n_head}, 0);

        // relative-position bias
        layer.attn_rel_bias = create_tensor(tn(LLM_TENSOR_ATTN_REL_BIAS, "weight", i), {n_rel, n_extent + (fold ? 1 : 0)}, 0);
        layer.attn_rel_clip = create_tensor(tn(LLM_TENSOR_ATTN_REL_CLIP, "weight", i), {n_rel, n_head}, 0);

        // short convolutions
        layer.attn_k_conv    = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_v_conv    = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV,    "weight", i), {n_conv, n_embd_head*n_head_kv}, 0);
        layer.attn_post_conv = create_tensor(tn(LLM_TENSOR_ATTN_POST_CONV, "weight", i), {n_conv, n_embd}, 0);
        layer.ffn_post_conv  = create_tensor(tn(LLM_TENSOR_FFN_POST_CONV,  "weight", i), {n_conv, n_embd}, 0);

        if (hparams.is_swa(i)) {
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        } else {
            // full-attention layers: separate Q, K and V input norms, and input-dependent taps for the K and V convolutions
            layer.attn_q_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_k_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_K_INP_NORM,  "weight", i), {n_embd}, 0);
            layer.attn_v_inp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_V_INP_NORM,  "weight", i), {n_embd}, 0);
            if (!fold_proj) {
                layer.attn_k_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_K_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
                layer.attn_v_conv_proj = create_tensor(tn(LLM_TENSOR_ATTN_V_CONV_PROJ, "weight", i), {n_embd, n_conv*n_head_kv}, 0);
            }
        }

        // block attention residuals
        if (i > 0) {
            layer.attn_res_query = create_tensor(tn(LLM_TENSOR_ATTN_RES_QUERY, "weight", i), {n_embd, hparams.is_swa(i) ? 1 : 3}, 0);
        }
        layer.ffn_res_query = create_tensor(tn(LLM_TENSOR_FFN_RES_QUERY, "weight", i), {n_embd}, 0);

        // MoE
        layer.ffn_norm         = create_tensor(tn(LLM_TENSOR_FFN_NORM,         "weight", i), {n_embd}, 0);
        layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", i), {n_embd, 2*n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
    }
}

void llama_model_inkling2::post_load_data() {
    auto_fold_tensors(nullptr);
}

bool llama_model_inkling2::auto_fold_tensors(std::vector<loop_layer> * loops) {
    if (fold) {
        return false;
    }
    if (split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return false;
    }
    if (const char * env = getenv("LLAMA_INK_NO_AUTOFOLD"); env && atoi(env) != 0) {
        return false;
    }

    auto safe_buft = [](const ggml_tensor * t) -> ggml_backend_buffer_type_t {
        if (!t || !t->buffer) {
            return nullptr;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft)) {
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                buft = ggml_backend_dev_buffer_type(dev);
            }
        }
        return buft;
    };

    auto read_as_f32 = [](const ggml_tensor * t, std::vector<float> & out) -> bool {
        if (!t || !t->buffer || !ggml_is_contiguous(t)) {
            return false;
        }
        const size_t n = (size_t) ggml_nelements(t);
        out.resize(n);
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
            return true;
        }
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> tmp(n);
            ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
            ggml_fp16_to_fp32_row(tmp.data(), out.data(), (int64_t) n);
            return true;
        }
        if (t->type == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> tmp(n);
            ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_bf16_t));
            ggml_bf16_to_fp32_row(tmp.data(), out.data(), (int64_t) n);
            return true;
        }
        return false;
    };

    auto to_f16_checked = [](const std::vector<float> & src, ggml_fp16_t * dst, float sign) -> bool {
        for (size_t i = 0; i < src.size(); ++i) {
            const float v = sign * src[i];
            if (!std::isfinite(v) || std::fabs(v) > 65504.0f) {
                return false;
            }
            dst[i] = ggml_fp32_to_fp16(v);
        }
        return true;
    };

    struct pending_tensor {
        ggml_tensor ** slot       = nullptr;
        ggml_tensor ** clear_slot = nullptr;
        ggml_type      type       = GGML_TYPE_F32;
        int64_t        ne0        = 0;
        int64_t        ne1        = 0;
        std::string    name;
        std::vector<uint8_t> bytes;
        ggml_tensor *  created    = nullptr;
    };

    std::map<ggml_backend_buffer_type_t, std::vector<pending_tensor>> by_buft;

    const int64_t n_conv   = hparams.n_shortconv_l_cache;
    const float   s_static = 1.0f / sqrtf((float) (n_conv + 1));
    const float   rel_clip = hparams.f_relative_clip;

    auto add_conv = [&](ggml_tensor *& slot, bool is_dynamic) -> bool {
        const ggml_tensor * t = slot;
        ggml_backend_buffer_type_t buft = safe_buft(t);
        if (!buft || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != n_conv) {
            return false;
        }
        const int64_t n_ch = t->ne[1];
        std::vector<float> w((size_t) (n_conv * n_ch));
        ggml_backend_tensor_get(t, w.data(), 0, w.size() * sizeof(float));
        for (int64_t c = 0; c < n_ch; ++c) {
            w[(size_t) (c * n_conv + (n_conv - 1))] += 1.0f;
            if (!is_dynamic) {
                for (int64_t k = 0; k < n_conv; ++k) {
                    w[(size_t) (c * n_conv + k)] *= s_static;
                }
            }
        }
        pending_tensor pt;
        pt.slot = &slot;
        pt.type = GGML_TYPE_F32;
        pt.ne0  = t->ne[0];
        pt.ne1  = t->ne[1];
        pt.name = std::string(t->name) + ".folded";
        pt.bytes.resize(w.size() * sizeof(float));
        std::memcpy(pt.bytes.data(), w.data(), pt.bytes.size());
        by_buft[buft].push_back(std::move(pt));
        return true;
    };

    auto add_conv_proj = [&](ggml_tensor *& slot) -> bool {
        const ggml_tensor * t = slot;
        ggml_backend_buffer_type_t buft = safe_buft(t);
        if (!buft || !ggml_is_contiguous(t) || t->ne[1] % n_conv != 0) {
            return false;
        }
        const int64_t n_rows    = t->ne[1];
        const size_t  row_bytes = ggml_row_size(t->type, t->ne[0]);
        if (t->nb[1] != row_bytes) {
            return false;
        }
        std::vector<uint8_t> src_raw((size_t) n_rows * row_bytes);
        ggml_backend_tensor_get(t, src_raw.data(), 0, src_raw.size());

        pending_tensor pt;
        pt.slot = &slot;
        pt.type = t->type;
        pt.ne0  = t->ne[0];
        pt.ne1  = t->ne[1];
        pt.name = std::string(t->name) + ".folded";
        pt.bytes.resize(src_raw.size());
        for (int64_t r = 0; r < n_rows; ++r) {
            const int64_t src_r = (n_conv - 1 - (r % n_conv)) + n_conv * (r / n_conv);
            std::memcpy(pt.bytes.data() + (size_t) r * row_bytes, src_raw.data() + (size_t) src_r * row_bytes, row_bytes);
        }
        by_buft[buft].push_back(std::move(pt));
        return true;
    };

    for (int i = 0; i < n_layer_phys(); ++i) {
        auto & layer = layers[i];
        const bool is_dyn_k = layer.attn_k_conv_proj != nullptr;
        const bool is_dyn_v = layer.attn_v_conv_proj != nullptr;
        if (!add_conv(layer.attn_k_conv, is_dyn_k) ||
            !add_conv(layer.attn_v_conv, is_dyn_v) ||
            !add_conv(layer.attn_post_conv, false) ||
            !add_conv(layer.ffn_post_conv,  false)) {
            return false;
        }
        if (is_dyn_k && !add_conv_proj(layer.attn_k_conv_proj)) {
            return false;
        }
        if (is_dyn_v && !add_conv_proj(layer.attn_v_conv_proj)) {
            return false;
        }

        // relative-position bias: append zero row and pre-scale by f_relative_clip
        const ggml_tensor * rb = layer.attn_rel_bias;
        ggml_backend_buffer_type_t rb_buft = safe_buft(rb);
        if (!rb_buft || rb->type != GGML_TYPE_F32 || !ggml_is_contiguous(rb)) {
            return false;
        }
        const int64_t n_rel    = rb->ne[0];
        const int64_t n_extent = rb->ne[1];
        std::vector<float> rb_in((size_t) (n_rel * n_extent));
        ggml_backend_tensor_get(rb, rb_in.data(), 0, rb_in.size() * sizeof(float));
        std::vector<float> rb_out((size_t) (n_rel * (n_extent + 1)), 0.0f);
        for (size_t j = 0; j < rb_in.size(); ++j) {
            rb_out[j] = rb_in[j] * rel_clip;
        }
        pending_tensor pt_rb;
        pt_rb.slot = &layer.attn_rel_bias;
        pt_rb.type = GGML_TYPE_F32;
        pt_rb.ne0  = n_rel;
        pt_rb.ne1  = n_extent + 1;
        pt_rb.name = std::string(rb->name) + ".folded";
        pt_rb.bytes.resize(rb_out.size() * sizeof(float));
        std::memcpy(pt_rb.bytes.data(), rb_out.data(), pt_rb.bytes.size());
        by_buft[rb_buft].push_back(std::move(pt_rb));
    }

    size_t n_ctrl_folded = 0;
    if (loops != nullptr) {
        for (auto & l : *loops) {
            for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
                ggml_tensor *& td = l.ctrl_down[c];
                ggml_tensor *& tg = l.ctrl_gain[c];
                ggml_tensor *& tf = l.ctrl_forget[c];
                ggml_backend_buffer_type_t buft_d = safe_buft(td);
                ggml_backend_buffer_type_t buft_g = safe_buft(tg);
                ggml_backend_buffer_type_t buft_f = safe_buft(tf);
                if (!buft_d || !buft_g || !buft_f || buft_g != buft_f) {
                    return false;
                }
                if (tg->ne[0] != tf->ne[0] || tg->ne[1] != tf->ne[1]) {
                    return false;
                }
                std::vector<float> vd, vg, vf;
                if (!read_as_f32(td, vd) || !read_as_f32(tg, vg) || !read_as_f32(tf, vf)) {
                    return false;
                }

                // ctrl_down -> F16
                pending_tensor pt_d;
                pt_d.slot = &td;
                pt_d.type = GGML_TYPE_F16;
                pt_d.ne0  = td->ne[0];
                pt_d.ne1  = td->ne[1];
                pt_d.name = std::string(td->name) + ".f16";
                pt_d.bytes.resize(vd.size() * sizeof(ggml_fp16_t));
                if (!to_f16_checked(vd, reinterpret_cast<ggml_fp16_t *>(pt_d.bytes.data()), 1.0f)) {
                    return false;
                }
                by_buft[buft_d].push_back(std::move(pt_d));

                // ctrl_gain = [-forget; gain] -> F16 {rank, 2*n_embd}
                pending_tensor pt_g;
                pt_g.slot       = &tg;
                pt_g.clear_slot = &tf;
                pt_g.type       = GGML_TYPE_F16;
                pt_g.ne0        = tg->ne[0];
                pt_g.ne1        = 2 * tg->ne[1];
                pt_g.name       = std::string(tg->name) + ".folded_f16";
                pt_g.bytes.resize((vf.size() + vg.size()) * sizeof(ggml_fp16_t));
                auto * dst_f16 = reinterpret_cast<ggml_fp16_t *>(pt_g.bytes.data());
                if (!to_f16_checked(vf, dst_f16, -1.0f) ||
                    !to_f16_checked(vg, dst_f16 + vf.size(), 1.0f)) {
                    return false;
                }
                by_buft[buft_g].push_back(std::move(pt_g));
                n_ctrl_folded++;
            }
        }
    }

    std::vector<std::pair<ggml_context *, ggml_backend_buffer_t>> allocated;
    allocated.reserve(by_buft.size());
    size_t total_bytes = 0;

    auto cleanup_alloc = [&]() {
        for (auto & [ctx, buf] : allocated) {
            if (buf) {
                ggml_backend_buffer_free(buf);
            }
            if (ctx) {
                ggml_free(ctx);
            }
        }
    };

    for (auto & [buft, items] : by_buft) {
        ggml_init_params init_p = {
            /*.mem_size   =*/ (items.size() + 1) * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(init_p);
        if (!ctx) {
            cleanup_alloc();
            return false;
        }
        for (auto & item : items) {
            item.created = ggml_new_tensor_2d(ctx, item.type, item.ne0, item.ne1);
            ggml_set_name(item.created, item.name.c_str());
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            ggml_free(ctx);
            cleanup_alloc();
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto & item : items) {
            ggml_backend_tensor_set(item.created, item.bytes.data(), 0, item.bytes.size());
            total_bytes += item.bytes.size();
        }
        allocated.emplace_back(ctx, buf);
    }

    // Commit atomically
    for (auto & [ctx, buf] : allocated) {
        add_aux_buffer(ctx, buf);
    }
    for (auto & [_, items] : by_buft) {
        for (auto & item : items) {
            *item.slot = item.created;
            if (item.clear_slot) {
                *item.clear_slot = nullptr;
            }
        }
    }
    fold = true;

    LLAMA_LOG_INFO("%s: inkling2 auto-folded %d physical layers (%zu loop controllers -> F16, %.2f MiB aux)\n",
            __func__, n_layer_phys(), n_ctrl_folded, total_bytes / (1024.0 * 1024.0));
    return true;
}

std::unique_ptr<llm_graph_context> llama_model_inkling2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// scale each row down to an L2 norm of at most threshold, after the optional per-channel scale
ggml_tensor * llama_model_inkling2::graph::clip(ggml_tensor * cur, ggml_tensor * scale, float threshold, bool scaled) {
    if (scale) {
        cur = ggml_mul(ctx0, cur, scale);
    }

    // x*min(1, t/|x|) = t*x/max(|x|, t), and l2_norm(x, eps) = x/max(|x|, eps)
    // unscaled, the result is clip(x)/t: q and k take their t into the attention scale
    cur = ggml_l2_norm(ctx0, cur, threshold);
    return scaled ? ggml_scale(ctx0, cur, threshold) : cur;
}

// attention over the depth: mix the earlier block outputs and cur with learned queries
// The scores are a softmax over the states and the result a weighted sum, so the state order does not matter:
// each block is normalized once and the stacks (and their transposes) are shared by every mix over the same blocks.
ggml_tensor * llama_model_inkling2::graph::mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query) {
    // one fused op (normalize cur, score every state, softmax, weighted sum) when the backend kernel's limits allow
    if (blocks.size() + 1 <= 8 && query->ne[1] <= 4) {
        ggml_tensor * stack = nullptr; // normalized blocks [n_embd, k, n_tokens], shared by every mix over the same prefix
        std::vector<ggml_tensor *> key;
        for (ggml_tensor * block : blocks) {
            key.push_back(block);
            auto it = mix_stack_cache.find(key);
            if (it == mix_stack_cache.end()) {
                ggml_tensor * nb = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens), 1e-6f);
                it = mix_stack_cache.emplace(key, stack ? ggml_concat(ctx0, stack, nb, 1) : nb).first;
            }
            stack = it->second;
        }
        ggml_tensor * c = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur);
        return ggml_depth_mix(ctx0, stack, ggml_reshape_2d(ctx0, c, n_embd, n_tokens), query, 1e-6f, 1.0f/sqrtf(n_embd));
    }

    ggml_tensor * stack  = nullptr; // [n_embd, k, n_tokens]
    ggml_tensor * stackT = nullptr; // [k, n_embd, n_tokens]
    std::vector<ggml_tensor *> key;
    for (ggml_tensor * block : blocks) {
        key.push_back(block);
        auto it = mix_cache.find(key);
        if (it == mix_cache.end()) {
            ggml_tensor * nb = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, block, n_embd, 1, n_tokens), 1e-6f);
            ggml_tensor * nt = ggml_reshape_3d(ctx0, nb, 1, n_embd, n_tokens);
            ggml_tensor * s  = stack  ? ggml_concat(ctx0, stack,  nb, 1) : nb;
            ggml_tensor * sT = stackT ? ggml_concat(ctx0, stackT, nt, 0) : nt;
            it = mix_cache.emplace(key, std::make_pair(s, sT)).first;
        }
        stack  = it->second.first;
        stackT = it->second.second;
    }
    ggml_tensor * nc  = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), 1e-6f);
    ggml_tensor * states  = stack  ? ggml_concat(ctx0, stack,  nc, 1) : nc;
    ggml_tensor * statesT = stackT ? ggml_concat(ctx0, stackT, ggml_reshape_3d(ctx0, nc, 1, n_embd, n_tokens), 0)
                                   : ggml_reshape_3d(ctx0, nc, 1, n_embd, n_tokens);

    // a single token needs no repeat: the queries broadcast over the one state stack
    ggml_tensor * queries = n_tokens == 1 ? query :
        ggml_repeat(ctx0, query, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, query->ne[1], n_tokens));

    ggml_tensor * scores = ggml_mul_mat(ctx0, states, queries); // [k, n_queries, n_tokens]
    scores = ggml_soft_max_ext(ctx0, scores, nullptr, 1.0f/sqrtf(n_embd), 0.0f);

    // [n_embd, n_queries, n_tokens]: the mix of each query is a contiguous row
    return ggml_mul_mat(ctx0, statesT, scores);
}

// the mix of query j of a mix() result, [n_embd, n_tokens]
ggml_tensor * llama_model_inkling2::graph::mixed_row(ggml_tensor * mixed, int64_t j) {
    if (mixed->op == GGML_OP_DEPTH_MIX) {
        // GGML_OP_DEPTH_MIX outputs [n_embd, n_tokens, n_queries]: each query slice is contiguous for any n_tokens
        return ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[1], j*mixed->nb[2]);
    }
    ggml_tensor * row = ggml_view_2d(ctx0, mixed, n_embd, n_tokens, mixed->nb[2], j*mixed->nb[1]);
    // rows of different tokens are strided by the other queries; one token or one query is contiguous already
    return (n_tokens == 1 || mixed->ne[1] == 1) ? row : ggml_cont(ctx0, row);
}

// causal short convolution with a residual; dynamic adds input-dependent taps per head
// the last n_conv - 1 inputs of each sequence live in the recurrent state at channel offset `offset`
ggml_tensor * llama_model_inkling2::graph::convolve(
        ggml_tensor * cur,
        ggml_tensor * weight,
        ggml_tensor * dynamic,
        ggml_tensor * state,
        ggml_tensor * history,
        llm_graph_input_rs * inp,
        int64_t offset) {
    const int64_t n_conv       = hparams.n_shortconv_l_cache;
    const int64_t n_channels   = cur->ne[0];
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    const int64_t n_seqs       = ubatch.n_seqs;

    // add the taps input first and the result right after the state store, so the conv ops are consecutive and backends can fuse them
    if (dynamic) {
        ggml_build_forward_expand(gf, dynamic);
    }

    ggml_tensor * past = ggml_view_3d(ctx0, history, n_conv - 1, n_channels, n_seqs, history->nb[1], history->nb[2], offset*history->nb[1]);

    // folded weights: one fused tiled conv step (conv + history store, dynamic taps added per token in the kernel).
    if (folded() && can_conv_step()) {
        ggml_tensor * c3 = ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs);
        const size_t offs = offset*(n_conv - 1)*ggml_element_size(state);
        ggml_tensor * out;
        if (dynamic) {
            const int64_t n_heads = dynamic->ne[0]/n_conv;
            out = build_conv_step(inp, state, past, c3, weight, 1.0f/sqrtf(2*n_conv + 1), false, offs,
                    ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens));
        } else {
            out = build_conv_step(inp, state, past, c3, weight, 1.0f, false, offs);
        }
        return ggml_reshape_2d(ctx0, out, n_channels, n_tokens);
    }

    ggml_tensor * x = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, cur, n_channels, n_seq_tokens, n_seqs));
    x = ggml_concat(ctx0, past, x, 0);

    build_conv_state_store(inp, state, x, n_conv - 1, offset*(n_conv - 1)*ggml_element_size(state));

    const float scale = 1.0f/sqrtf((dynamic ? 2 : 1)*n_conv + 1);

    if (folded()) {
        // the weights hold the residual (last tap +1) and, without dynamic taps, the scale (tools/inkfold.py)
        if (!dynamic) {
            return ggml_reshape_2d(ctx0, ggml_ssm_conv(ctx0, x, weight), n_channels, n_tokens);
        }

        const int64_t n_heads = dynamic->ne[0]/n_conv;

        if (n_tokens == 1) {
            // one token: its taps are the static ones plus the per-head dynamic ones (stored in tap order)
            ggml_tensor * taps = ggml_add(ctx0,
                    ggml_reshape_3d(ctx0, weight, n_conv, n_channels/n_heads, n_heads),
                    ggml_reshape_3d(ctx0, dynamic, n_conv, 1, n_heads));
            taps = ggml_reshape_2d(ctx0, taps, n_conv, n_channels);
            return ggml_scale(ctx0, ggml_reshape_2d(ctx0, ggml_ssm_conv(ctx0, x, taps), n_channels, n_tokens), scale);
        }

        ggml_tensor * out = ggml_reshape_2d(ctx0, ggml_ssm_conv(ctx0, x, weight), n_channels, n_tokens);
        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);
        for (int64_t k = 0; k < n_conv; ++k) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], k*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], k*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            out = ggml_add(ctx0, out, ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens));
        }
        return ggml_scale(ctx0, out, scale);
    }

    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
    out = ggml_reshape_2d(ctx0, out, n_channels, n_tokens);

    if (dynamic) {
        const int64_t n_heads = dynamic->ne[0]/n_conv;

        dynamic = ggml_reshape_3d(ctx0, dynamic, n_conv, n_heads, n_tokens);

        for (int64_t lag = 0; lag < n_conv; ++lag) {
            ggml_tensor * tap    = ggml_view_3d(ctx0, dynamic, 1, n_heads, n_tokens, dynamic->nb[1], dynamic->nb[2], lag*dynamic->nb[0]);
            ggml_tensor * window = ggml_view_3d(ctx0, x, n_seq_tokens, n_channels, n_seqs, x->nb[1], x->nb[2], (n_conv - 1 - lag)*x->nb[0]);

            window = ggml_cont(ctx0, ggml_transpose(ctx0, window));
            window = ggml_reshape_3d(ctx0, window, n_channels/n_heads, n_heads, n_tokens);

            ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, window, tap), n_channels, n_tokens);

            out = ggml_add(ctx0, out, term);
        }
    }

    out = ggml_scale(ctx0, ggml_add(ctx0, cur, out), scale);
    ggml_build_forward_expand(gf, out);

    return out;
}

// mix a cross-pass message into a looped layer input: (1 - forget)*cur + gain*message, both gated on cur and message
ggml_tensor * llama_model_inkling2::graph::control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl) {
    if (folded()) {
        // [cur; message] as rows: one rms_norm normalizes both, and the normalized rows are the gate input in order
        cur     = ggml_is_contiguous(cur)     ? cur     : ggml_cont(ctx0, cur);
        message = ggml_is_contiguous(message) ? message : ggml_cont(ctx0, message);
        if (n_tokens <= 8) {
            // Decode / verify path: keep both single-consumer so backends can fuse
            // CONCAT+RMS_NORM+ctrl_down and ctrl_gain+TANH+cur/msg residual mix cleanly.
            ggml_build_forward_expand(gf, cur);
            ggml_build_forward_expand(gf, message);
            ggml_tensor * both = ggml_concat(ctx0,
                    ggml_reshape_3d(ctx0, cur,     n_embd, 1, n_tokens),
                    ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1); // [n_embd, 2, n_tokens]

            ggml_tensor * gate = build_lora_mm(loop.ctrl_down[ctrl],
                    ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, both, 1e-6f), 2*n_embd, n_tokens));
            ggml_build_forward_expand(gf, gate);

            ggml_tensor * t  = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl], gate));
            ggml_tensor * t0 = ggml_view_2d(ctx0, t, n_embd, n_tokens, t->nb[1], 0);
            ggml_tensor * t1 = ggml_view_2d(ctx0, t, n_embd, n_tokens, t->nb[1], n_embd*ggml_element_size(t));
            ggml_tensor * y0 = ggml_mul(ctx0, t0, cur);
            ggml_tensor * y1 = ggml_mul(ctx0, t1, message);
            ggml_tensor * out = ggml_add(ctx0, ggml_add(ctx0, cur, y0), y1);
            ggml_build_forward_expand(gf, out);
            return out;
        }
        ggml_tensor * both = ggml_concat(ctx0,
                ggml_reshape_3d(ctx0, cur,     n_embd, 1, n_tokens),
                ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1); // [n_embd, 2, n_tokens]

        ggml_tensor * gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, both, 1e-6f), 2*n_embd, n_tokens);
        gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

        // ctrl_gain = [-forget; gain]: y = [-forget*cur; gain*message]
        ggml_tensor * y = ggml_mul(ctx0, ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl], gate)), ggml_reshape_2d(ctx0, both, 2*n_embd, n_tokens));

        ggml_tensor * y0 = ggml_view_2d(ctx0, y, n_embd, n_tokens, y->nb[1], 0);
        ggml_tensor * y1 = ggml_view_2d(ctx0, y, n_embd, n_tokens, y->nb[1], n_embd*ggml_element_size(y));
        // the views go into the graph first, so the two adds are adjacent nodes and fuse into one MULTI_ADD
        ggml_build_forward_expand(gf, y0);
        ggml_build_forward_expand(gf, y1);
        return ggml_add(ctx0, ggml_add(ctx0, cur, y0), y1);
    }

    // cur and message as two rows of one rms_norm, then side by side: [norm(cur); norm(message)]
    ggml_tensor * gate = ggml_concat(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1);
    gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
    gate = build_lora_mm(loop.ctrl_down[ctrl], gate);

    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));

    return ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message));
}

ggml_tensor * llama_model_inkling2::graph::build_inputs() {
    inp  = build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    attn = inp->get_attn();
    recr = inp->get_recr();

    ggml_tensor * inp_pos = build_inp_pos();
    inp_out_ids = build_inp_out_ids();

    // log-scaled positions: 1 + alpha*log(max(1, (pos + 1)/floor)), multiplies q and r of the full-attention layers
    tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
    tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
    tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
    ggml_build_forward_expand(gf, tau);

    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    // important: do not normalize raw embeddings input (i.e. encoded image embeddings)
    if (ubatch.token) {
        cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    return cur;
}

ggml_tensor * llama_model_inkling2::graph::build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
        ggml_tensor * messages, const loop_layer * loop) {
    GGML_ASSERT(!messages == !loop);

    const auto & layer = model.layers[il];

    const bool    is_swa       = hparams.is_swa(il);
    const int64_t n_head       = hparams.n_head(il);
    const int64_t n_head_kv    = hparams.n_head_kv(il);
    const int64_t n_embd_head  = hparams.n_embd_head_k(il);
    const int64_t n_embd_k_gqa = n_embd_head*n_head_kv;

    // the message of controller ctrl, [n_embd, n_tokens]
    auto message = [&](int ctrl) {
        return mixed_row(messages, ctrl);
    };

    ggml_tensor * state   = recr->mctx->get_r_l(il);
    ggml_tensor * history = build_rs(recr, state, hparams.n_embd_r(), ubatch.n_seqs);
    history = ggml_reshape_3d(ctx0, history, hparams.n_shortconv_l_cache - 1, hparams.n_sconv_channels, ubatch.n_seqs);

    ggml_tensor * inpSA = cur;

    // attention inputs: SWA layers mix one, full-attention layers one each for Q, K and V
    ggml_tensor * inputs[3] = {cur, cur, cur};
    if (layer.attn_res_query) {
        ggml_tensor * mixed = mix(blocks, cur, layer.attn_res_query);
        if (is_swa) {
            inputs[0] = inputs[1] = inputs[2] = mixed_row(mixed, 0);
        } else {
            for (int j = 0; j < 3; ++j) {
                inputs[j] = mixed_row(mixed, j);
            }
        }
    }

    if (messages) {
        // the messages make the Q, K and V inputs of a SWA layer differ
        for (int j = 0; j < 3; ++j) {
            inputs[j] = control(inputs[j], message(LOOP_CTRL_Q + j), *loop, LOOP_CTRL_Q + j);
        }
    }

    if (is_swa && messages) {
        for (int j = 0; j < 3; ++j) {
            inputs[j] = build_norm(inputs[j], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        }
    } else if (is_swa) {
        inputs[0] = build_norm(inputs[0], layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = inputs[2] = inputs[0];
    } else {
        inputs[0] = build_norm(inputs[0], layer.attn_q_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[1] = build_norm(inputs[1], layer.attn_k_inp_norm, nullptr, LLM_NORM_RMS, il);
        inputs[2] = build_norm(inputs[2], layer.attn_v_inp_norm, nullptr, LLM_NORM_RMS, il);
    }

    // self-attention
    {
        ggml_tensor * Qcur;
        ggml_tensor * Kraw;
        ggml_tensor * Vraw;
        ggml_tensor * Rcur;
        ggml_tensor * Graw;
        ggml_tensor * Sraw;
        ggml_tensor * Kdyn = nullptr;
        ggml_tensor * Vdyn = nullptr;
        if (folded_proj()) {
            // rows [k; k_conv_proj; v; v_conv_proj | q; rel; gate; sink]: one GEMV when q, k and v share their input,
            // else the K group, V group and Q group as row views (they start at multiples of 16 rows: aligned)
            const int64_t n_q  = n_embd_head*n_head;
            const int64_t n_r  = hparams.n_relative*n_head;
            const int64_t n_cp = is_swa ? 0 : hparams.n_shortconv_l_cache*n_head_kv;
            const int64_t n_kg = n_embd_k_gqa + n_cp;
            const int64_t n_qg = 2*n_q + n_r + n_head;
            ggml_tensor * W = layer.wq;
            auto rows = [&](int64_t off, int64_t n) {
                return ggml_view_2d(ctx0, W, W->ne[0], n, W->nb[1], off*W->nb[1]);
            };
            auto part = [&](ggml_tensor * P, int64_t off, int64_t n) {
                ggml_tensor * v = ggml_view_2d(ctx0, P, n, n_tokens, P->nb[1], off*ggml_element_size(P));
                return n_tokens == 1 ? v : ggml_cont(ctx0, v);
            };
            ggml_tensor * PK;
            ggml_tensor * PV;
            ggml_tensor * PQ;
            int64_t oK = 0, oV = 0, oQ = 0;
            if (inputs[0] == inputs[1] && inputs[1] == inputs[2]) {
                // one input: the K and V groups in one GEMV and the Q group in another, each at most 8192 rows
                // (above that the Vulkan GEMV drops to small workgroups, measured slower on the B390)
                PK = PV = build_lora_mm(rows(0, 2*n_kg), inputs[0]);
                PQ = build_lora_mm(rows(2*n_kg, n_qg), inputs[0]);
                oV = n_kg;
            } else {
                PK = build_lora_mm(rows(0,      n_kg), inputs[1]);
                PV = build_lora_mm(rows(n_kg,   n_kg), inputs[2]);
                PQ = build_lora_mm(rows(2*n_kg, n_qg), inputs[0]);
            }
            Kraw = part(PK, oK, n_embd_k_gqa);
            Vraw = part(PV, oV, n_embd_k_gqa);
            if (n_cp) {
                Kdyn = part(PK, oK + n_embd_k_gqa, n_cp);
                Vdyn = part(PV, oV + n_embd_k_gqa, n_cp);
            }
            Qcur = part(PQ, oQ,               n_q);
            Rcur = part(PQ, oQ + n_q,         n_r);
            Graw = part(PQ, oQ + n_q + n_r,   n_q);
            Sraw = part(PQ, oQ + 2*n_q + n_r, n_head);
        } else {
            Qcur = build_lora_mm(layer.wq, inputs[0]);
            Kraw = build_lora_mm(layer.wk, inputs[1]);
            Vraw = build_lora_mm(layer.wv, inputs[2]);
            if (!is_swa) {
                Kdyn = build_lora_mm(layer.attn_k_conv_proj, inputs[1]);
                Vdyn = build_lora_mm(layer.attn_v_conv_proj, inputs[2]);
            }
            Rcur = build_lora_mm(layer.attn_rel, inputs[0]);
            Graw = nullptr; // built after the attention, as before
            Sraw = nullptr;
        }
        ggml_tensor * Kcur = convolve(Kraw, layer.attn_k_conv, Kdyn, state, history, recr, 0);
        ggml_tensor * Vcur = convolve(Vraw, layer.attn_v_conv, Vdyn, state, history, recr, n_embd_k_gqa);

        // q and k are clipped to norm t, which goes into the attention scale (t^2/sqrt(d)) instead of two scale ops
        Qcur = clip(ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens), layer.attn_q_clip, hparams.f_qk_clip, false);
        Kcur = clip(ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens), nullptr,           hparams.f_qk_clip, false);
        Vcur = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens), hparams.f_norm_rms_eps);
        // folded: the bias holds the clip threshold, r stays at norm <= 1
        Rcur = clip(ggml_reshape_3d(ctx0, Rcur, hparams.n_relative, n_head, n_tokens), layer.attn_rel_clip, hparams.f_relative_clip, !folded());

        if (!is_swa) {
            Qcur = ggml_mul(ctx0, Qcur, tau);
            Rcur = ggml_mul(ctx0, Rcur, tau);
        }

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
        cb(Rcur, "Rcur", il);

        ggml_tensor * rel_pos = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;
        const int64_t n_stream = (is_swa ? attn->self_attn_mask_swa.raw : attn->self_attn_mask.raw)->ne[3];
        const int64_t n_kv    = rel_pos->ne[0];

        ggml_tensor * sinks = Sraw ? Sraw : build_lora_mm(layer.attn_sink_proj, inputs[0]);

        static const bool use_rel_mask = getenv("LLAMA_INK_USE_REL_MASK") != nullptr && atoi(getenv("LLAMA_INK_USE_REL_MASK")) != 0;
        ggml_tensor * rel_bias = folded() ? layer.attn_rel_bias : ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0);
        const float kq_scale = hparams.f_qk_clip*hparams.f_qk_clip/sqrtf(n_embd_head);
        if (cparams.flash_attn && !use_rel_mask) {
            // Flatten [n_rel, n_head, n_tokens] -> 2D [n_rel, n_head * n_tokens] for one dense GEMM (avoids n=24 tile waste).
            const bool flat_r = n_tokens > 1 && ggml_is_contiguous(Rcur);
            ggml_tensor * R_mm  = flat_r ? ggml_reshape_2d(ctx0, Rcur, hparams.n_relative, n_head * n_tokens) : Rcur;
            ggml_tensor * table = ggml_mul_mat(ctx0, rel_bias, R_mm); // [n_bins, n_head * n_tokens] or [n_bins, n_head, 1]
            if (flat_r) {
                table = ggml_reshape_3d(ctx0, table, table->ne[0], n_head, n_tokens);
            }
            ggml_tensor * sinks_arg = n_tokens == 1
                ? ggml_reshape_1d(ctx0, sinks, n_head)
                : ggml_reshape_2d(ctx0, sinks, n_head, n_tokens);
            cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, table, sinks_arg,
                    kq_scale, il, false);
        } else if (n_tokens == 1) {
            // one token: its sink logit is per head, so it goes to the attention as the sink (exp(s)/(exp(t) + sum exp(s)))
            // instead of being subtracted from the table; the bias plus the mask is built in the head-major gather
            // layout and transposed once by the F16 cast: gather -> add -> cast instead of sub -> gather -> cont -> add -> cast
            ggml_tensor * table = ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, Rcur, hparams.n_relative, n_head), rel_bias); // [n_head, n_rel]

            // gather + mask add + convert in one op: [n_kv, 1, n_head] in the attention's mask type
            const auto & mask_in = is_swa ? attn->self_attn_mask_swa.raw : attn->self_attn_mask.raw; // [n_kv, 1, 1, 1]
            ggml_tensor * kq_mask = ggml_rel_mask(ctx0, table, rel_pos, mask_in, nullptr,
                    cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32);
            cb(kq_mask, "kq_mask_rel_pos", il);

            cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, kq_mask, ggml_reshape_1d(ctx0, sinks, n_head),
                    kq_scale, il, true);
        } else if (n_stream == 1) {
            // a batch: the bias of every token gathered, its sink subtracted and the mask added in one op, written in
            // the attention's mask type (was get_rows -> cont -> add -> cast over [n_kv, n_tokens, n_head] in f32)
            ggml_tensor * table = ggml_mul_mat(ctx0, rel_bias, Rcur);                                    // [n_rel, n_head, T]
            const auto & mask_in = is_swa ? attn->self_attn_mask_swa.raw : attn->self_attn_mask.raw;  // [n_kv, T, 1, 1]
            const ggml_type mask_type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
            ggml_tensor * sinks_t = ggml_reshape_2d(ctx0, sinks, n_head, n_tokens);

            ggml_tensor *& zero = zero_sinks[n_head];
            if (!zero) {
                zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
            }

            // the per-head mask is n_kv x T x n_head: past ~3 GB (a 1024-token ubatch beyond ~65K of context) it no longer
            // fits one GPU buffer and the op falls back to the CPU, so the queries go through the attention in chunks
            // (the K/V of the whole ubatch are stored by the first chunk). LLAMA_INK_MASK_MAX_MB overrides the 3072 MB cap.
            static const int64_t mask_max = (getenv("LLAMA_INK_MASK_MAX_MB") ? atoll(getenv("LLAMA_INK_MASK_MAX_MB")) : 3072) << 20;
            const int64_t mask_row = n_kv * n_head * (int64_t) ggml_type_size(mask_type);
            // equal chunks (each one re-reads the whole cache, so no small tail chunk)
            int64_t chunk = n_tokens;
            if (mask_row * n_tokens > mask_max) {
                const int64_t n_chunks = (mask_row * n_tokens + mask_max - 1) / mask_max;
                chunk = std::max<int64_t>(32, ((n_tokens + n_chunks - 1) / n_chunks + 31) / 32 * 32);
            }

            cur = nullptr;
            for (int64_t t0 = 0; t0 < n_tokens; t0 += chunk) {
                const int64_t nt = std::min(chunk, n_tokens - t0);
                ggml_tensor * table_c = nt == n_tokens ? table :
                    ggml_view_3d(ctx0, table, table->ne[0], table->ne[1], nt, table->nb[1], table->nb[2], t0*table->nb[2]);
                ggml_tensor * rel_c   = nt == n_tokens ? rel_pos :
                    ggml_view_2d(ctx0, rel_pos, n_kv, nt, rel_pos->nb[1], t0*rel_pos->nb[1]);
                ggml_tensor * mask_c  = nt == n_tokens ? mask_in :
                    ggml_view_2d(ctx0, mask_in, n_kv, nt, mask_in->nb[1], t0*mask_in->nb[1]);
                ggml_tensor * sinks_c = nt == n_tokens ? sinks_t :
                    ggml_view_2d(ctx0, sinks_t, n_head, nt, sinks_t->nb[1], t0*sinks_t->nb[1]);
                ggml_tensor * q_c     = nt == n_tokens ? Qcur :
                    ggml_view_3d(ctx0, Qcur, Qcur->ne[0], Qcur->ne[1], nt, Qcur->nb[1], Qcur->nb[2], t0*Qcur->nb[2]);

                ggml_tensor * kq_mask = ggml_rel_mask(ctx0, ggml_permute(ctx0, table_c, 1, 0, 2, 3), rel_c, mask_c, sinks_c, mask_type);
                cb(kq_mask, "kq_mask_rel_pos", il);

                ggml_tensor * out = build_attn(inp,
                        nullptr, nullptr, nullptr,
                        q_c, t0 == 0 ? Kcur : nullptr, t0 == 0 ? Vcur : nullptr, kq_mask, zero, kq_scale, il, true);
                cur = cur ? ggml_concat(ctx0, cur, out, 1) : out;
            }
        } else {
            ggml_tensor * table = ggml_mul_mat(ctx0, rel_bias, Rcur);
            table = ggml_sub(ctx0, table, ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens));

            ggml_tensor *& zero = zero_sinks[n_head];
            if (!zero) {
                zero = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_head), 0.0f);
            }

            cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, table, zero, hparams.f_qk_clip*hparams.f_qk_clip/sqrtf(n_embd_head), il);
        }

        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, Graw ? Graw : build_lora_mm(layer.wqkv_gate, inputs[0])));
        cur = convolve(build_lora_mm(layer.wo, cur), layer.attn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa);
        cb(cur, "attn_out", il);
    }

    // the first layer of each block starts a new residual stream, the earlier one joins the mixed blocks
    if (ip % hparams.attn_res_block_size == 0) {
        blocks.push_back(inpSA);
    } else {
        cur = ggml_add(ctx0, inpSA, cur);
        ggml_build_forward_expand(gf, cur); // right after the conv, so backends can fuse the add into it
    }

    ggml_tensor * ffn_inp = cur;
    cb(ffn_inp, "ffn_inp", il);

    // MoE
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, layer.ffn_res_query), n_embd, n_tokens);
    if (messages) {
        cur = control(cur, message(LOOP_CTRL_FFN), *loop, LOOP_CTRL_FFN);
    }
    cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

    cur = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            nullptr,
            nullptr,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            hparams.n_expert,
            hparams.n_expert_used(il),
            LLM_FFN_SITU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID,
            il,
            nullptr,
            layer.ffn_gate_up_exps);

    cur = convolve(cur, layer.ffn_post_conv, nullptr, state, history, recr, 2*n_embd_k_gqa + n_embd);
    cb(cur, "ffn_out", il);

    cur = ggml_add(ctx0, ffn_inp, cur);
    ggml_build_forward_expand(gf, cur);
    cb(cur, "l_out", il);

    return cur;
}

void llama_model_inkling2::graph::build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks) {
    cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    // DSpark target features: the last one is the final norm output of every token
    res->t_layer_inp[n_layer] = cur;

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping != 0.0f) {
        const float cap = hparams.f_final_logit_softcapping;

        cur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/cap)), cap);
    }

    // drop the padded vocabulary
    cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, hparams.n_vocab_unpadded, cur->ne[1], cur->nb[1], 0));

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_inkling2::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inputs();

    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < n_layer; ++il) {
        // DSpark target features: the partial block at the layer input
        res->t_layer_inp[il] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    build_output(cur, blocks);
}
