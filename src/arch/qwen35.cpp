// Qwen3.5 dense (GGUF architecture "qwen35"): 3 Gated DeltaNet layers followed by 1 gated attention layer, repeated
// the graph follows llama.cpp src/models/qwen35.cpp so that both produce the same logits

#include "arch/arch.h"

#include "core/log.h"

#include <cmath>
#include <cstring>

namespace tc::detail {

namespace {

struct Qwen35Layer {
    bool recurrent = false;

    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * post_norm = nullptr;
    ggml_tensor * ffn_gate  = nullptr;
    ggml_tensor * ffn_up    = nullptr;
    ggml_tensor * ffn_down  = nullptr;

    // gated attention
    ggml_tensor * wq     = nullptr;  // [n_embd, n_head * head_dim * 2], per head [query | gate]
    ggml_tensor * wk     = nullptr;
    ggml_tensor * wv     = nullptr;
    ggml_tensor * wqkv   = nullptr;  // fused q | k | v (optional)
    ggml_tensor * wo     = nullptr;
    ggml_tensor * q_norm = nullptr;
    ggml_tensor * k_norm = nullptr;

    // gated delta net
    ggml_tensor * ssm_qkv    = nullptr;  // [n_embd, conv_dim]
    ggml_tensor * ssm_z      = nullptr;  // [n_embd, value_dim]
    ggml_tensor * ssm_qkvz   = nullptr;  // fused qkv | z (optional)
    ggml_tensor * ssm_beta   = nullptr;  // [n_embd, n_v_heads]
    ggml_tensor * ssm_alpha  = nullptr;
    ggml_tensor * ssm_ba     = nullptr;  // fused beta | alpha (optional)
    ggml_tensor * ssm_conv1d = nullptr;  // [conv_kernel, conv_dim]
    ggml_tensor * ssm_dt     = nullptr;  // [n_v_heads]
    ggml_tensor * ssm_a      = nullptr;  // [n_v_heads], -exp(A_log)
    ggml_tensor * ssm_norm   = nullptr;  // [head_v_dim]
    ggml_tensor * ssm_out    = nullptr;  // [value_dim, n_embd]
};

class Qwen35 final : public Arch {
  public:
    explicit Qwen35(ModelFile & f);

    const ModelSummary & summary() const override { return summary_; }
    ggml_tensor * tok_embd() const override { return tok_embd_; }
    ggml_tensor * output() const override { return output_ ? output_ : tok_embd_; }

    ggml_tensor * build_layer(BuildCtx & b, int il, ggml_tensor * x) const override;
    ggml_tensor * build_output_norm(BuildCtx & b, ggml_tensor * x) const override;
    std::vector<ggml_tensor *> lora_targetable() const override;
    std::vector<CarrySpec> carry_specs(int il) const override;
    size_t layer_graph_nodes() const override { return 256; }
    size_t layer_work_bytes(int64_t n_tokens, int64_t n_past, int64_t n_seqs) const override;

  private:
    ggml_tensor * norm(BuildCtx & b, ggml_tensor * x, ggml_tensor * w) const;
    ggml_tensor * l2_norm(BuildCtx & b, ggml_tensor * x) const;
    ggml_tensor * build_attn(BuildCtx & b, const Qwen35Layer & L, ggml_tensor * cur) const;
    ggml_tensor * build_linear_attn(BuildCtx & b, const Qwen35Layer & L, ggml_tensor * cur) const;
    ggml_tensor * build_ffn(BuildCtx & b, const Qwen35Layer & L, ggml_tensor * cur) const;

    ModelSummary summary_;

    int64_t n_layer_ = 0;
    int64_t n_embd_  = 0;
    int64_t n_ff_    = 0;
    int64_t n_head_  = 0;
    int64_t n_head_kv_ = 0;
    int64_t head_dim_  = 0;
    float   eps_       = 1e-6f;
    float   rope_base_ = 1e7f;
    int     n_rot_     = 64;
    int     sections_[4] = {11, 11, 10, 0};
    int64_t n_ctx_train_ = 0;
    int64_t conv_kernel_ = 4;
    int64_t d_state_     = 128;  // head_k_dim = head_v_dim
    int64_t n_k_heads_   = 0;
    int64_t n_v_heads_   = 0;
    int64_t d_inner_     = 0;    // value_dim

    ggml_tensor * tok_embd_    = nullptr;
    ggml_tensor * output_norm_ = nullptr;
    ggml_tensor * output_      = nullptr;
    std::vector<Qwen35Layer> layers_;
};

int64_t first_nonzero(const std::vector<int64_t> & v) {
    for (int64_t x : v) {
        if (x != 0) {
            return x;
        }
    }
    return 0;
}

void check_shape(const ggml_tensor * t, int64_t ne0, int64_t ne1) {
    if (t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != 1 || t->ne[3] != 1) {
        throw Error("tensor '" + std::string(ggml_get_name(t)) + "' has shape [" + std::to_string(t->ne[0]) + ", " +
                    std::to_string(t->ne[1]) + ", " + std::to_string(t->ne[2]) + "], expected [" + std::to_string(ne0) +
                    ", " + std::to_string(ne1) + "]");
    }
}

void check_f32(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32) {
        throw Error("tensor '" + std::string(ggml_get_name(t)) + "' has type " + ggml_type_name(t->type) +
                    ", expected f32");
    }
}

Qwen35::Qwen35(ModelFile & f) {
    const std::string p = "qwen35.";

    const int64_t n_block = f.get_int(p + "block_count");
    const int64_t n_nextn = f.get_int(p + "nextn_predict_layers", 0);
    n_layer_ = n_block - n_nextn;
    if (n_layer_ <= 0) {
        throw Error("invalid layer count in '" + f.path() + "'");
    }

    n_embd_    = f.get_int(p + "embedding_length");
    n_ff_      = first_nonzero(f.get_int_array(p + "feed_forward_length"));
    n_head_    = first_nonzero(f.get_int_array(p + "attention.head_count"));
    n_head_kv_ = first_nonzero(f.get_int_array(p + "attention.head_count_kv"));
    head_dim_  = f.get_int(p + "attention.key_length", n_embd_ / std::max<int64_t>(1, n_head_));
    if (f.get_int(p + "attention.value_length", head_dim_) != head_dim_) {
        throw Error("qwen35: attention key and value head sizes differ");
    }
    eps_         = (float) f.get_float(p + "attention.layer_norm_rms_epsilon", 1e-6);
    rope_base_   = (float) f.get_float(p + "rope.freq_base", 1e7);
    n_rot_       = (int) f.get_int(p + "rope.dimension_count", head_dim_);
    n_ctx_train_ = f.get_int(p + "context_length", 262144);
    if (f.has(p + "rope.dimension_sections")) {
        const auto s = f.get_int_array(p + "rope.dimension_sections");
        for (size_t i = 0; i < 4; ++i) {
            sections_[i] = i < s.size() ? (int) s[i] : 0;
        }
    }

    conv_kernel_ = f.get_int(p + "ssm.conv_kernel");
    d_state_     = f.get_int(p + "ssm.state_size");
    n_k_heads_   = f.get_int(p + "ssm.group_count");
    n_v_heads_   = f.get_int(p + "ssm.time_step_rank");
    d_inner_     = f.get_int(p + "ssm.inner_size");
    if (d_inner_ != d_state_ * n_v_heads_) {
        throw Error("qwen35: ssm.inner_size != ssm.state_size * ssm.time_step_rank");
    }
    if (n_v_heads_ % n_k_heads_ != 0) {
        throw Error("qwen35: value heads must be a multiple of key heads");
    }

    std::vector<bool> recurrent(n_layer_);
    if (f.has(p + "attention.recurrent_layers")) {
        const auto arr = f.get_bool_array(p + "attention.recurrent_layers");
        for (int64_t i = 0; i < n_layer_; ++i) {
            recurrent[i] = i < (int64_t) arr.size() && arr[i];
        }
    } else {
        const int64_t interval = f.get_int(p + "full_attention_interval", 4);
        for (int64_t i = 0; i < n_layer_; ++i) {
            recurrent[i] = (i + 1) % interval != 0;
        }
    }

    tok_embd_    = f.require("token_embd.weight");
    output_norm_ = f.require("output_norm.weight");
    output_      = f.find("output.weight");
    const int64_t n_vocab = tok_embd_->ne[1];
    check_shape(tok_embd_, n_embd_, n_vocab);
    check_f32(output_norm_);
    if (output_) {
        check_shape(output_, n_embd_, n_vocab);
    }

    const int64_t key_dim  = d_state_ * n_k_heads_;
    const int64_t conv_dim = 2 * key_dim + d_inner_;

    layers_.resize(n_layer_);
    std::string pattern;
    for (int64_t il = 0; il < n_layer_; ++il) {
        auto & L = layers_[il];
        auto name = [&](const char * s) { return "blk." + std::to_string(il) + "." + s; };

        if (f.find(name("ffn_gate_inp.weight"))) {
            throw Error("qwen35: layer " + std::to_string(il) + " has a MoE router; only dense models are supported");
        }

        L.recurrent = recurrent[il];
        pattern += L.recurrent ? 'R' : 'A';
        L.attn_norm = f.require(name("attn_norm.weight"));
        L.post_norm = f.require(name("post_attention_norm.weight"));
        L.ffn_gate  = f.require(name("ffn_gate.weight"));
        L.ffn_up    = f.require(name("ffn_up.weight"));
        L.ffn_down  = f.require(name("ffn_down.weight"));
        check_f32(L.attn_norm);
        check_f32(L.post_norm);
        check_shape(L.ffn_gate, n_embd_, n_ff_);
        check_shape(L.ffn_up, n_embd_, n_ff_);
        check_shape(L.ffn_down, n_ff_, n_embd_);

        if (L.recurrent) {
            L.ssm_qkvz = f.find(name("attn_qkv_gate.weight"));
            if (L.ssm_qkvz) {
                check_shape(L.ssm_qkvz, n_embd_, conv_dim + d_inner_);
            } else {
                L.ssm_qkv = f.require(name("attn_qkv.weight"));
                L.ssm_z   = f.require(name("attn_gate.weight"));
                check_shape(L.ssm_qkv, n_embd_, conv_dim);
                check_shape(L.ssm_z, n_embd_, d_inner_);
            }
            L.ssm_ba = f.find(name("ssm_beta_alpha.weight"));
            if (L.ssm_ba) {
                check_shape(L.ssm_ba, n_embd_, 2 * n_v_heads_);
            } else {
                L.ssm_beta  = f.require(name("ssm_beta.weight"));
                L.ssm_alpha = f.require(name("ssm_alpha.weight"));
                check_shape(L.ssm_beta, n_embd_, n_v_heads_);
                check_shape(L.ssm_alpha, n_embd_, n_v_heads_);
            }
            L.ssm_conv1d = f.require(name("ssm_conv1d.weight"));
            L.ssm_dt     = f.require(name("ssm_dt.bias"));
            L.ssm_a      = f.require(name("ssm_a"));
            L.ssm_norm   = f.require(name("ssm_norm.weight"));
            L.ssm_out    = f.require(name("ssm_out.weight"));
            check_shape(L.ssm_conv1d, conv_kernel_, conv_dim);
            check_shape(L.ssm_out, d_inner_, n_embd_);
            check_f32(L.ssm_conv1d);
            check_f32(L.ssm_dt);
            check_f32(L.ssm_a);
            check_f32(L.ssm_norm);
        } else {
            L.wqkv = f.find(name("attn_qkv.weight"));
            if (L.wqkv) {
                check_shape(L.wqkv, n_embd_, n_head_ * head_dim_ * 2 + 2 * n_head_kv_ * head_dim_);
            } else {
                L.wq = f.require(name("attn_q.weight"));
                L.wk = f.require(name("attn_k.weight"));
                L.wv = f.require(name("attn_v.weight"));
                check_shape(L.wq, n_embd_, n_head_ * head_dim_ * 2);
                check_shape(L.wk, n_embd_, n_head_kv_ * head_dim_);
                check_shape(L.wv, n_embd_, n_head_kv_ * head_dim_);
            }
            if (f.find(name("attn_q.bias")) || f.find(name("attn_qkv.bias"))) {
                throw Error("qwen35: attention biases are not supported");
            }
            L.wo     = f.require(name("attn_output.weight"));
            L.q_norm = f.require(name("attn_q_norm.weight"));
            L.k_norm = f.require(name("attn_k_norm.weight"));
            check_shape(L.wo, n_head_ * head_dim_, n_embd_);
            check_f32(L.q_norm);
            check_f32(L.k_norm);
        }
    }

    summary_.arch          = "qwen35";
    summary_.name          = f.get_str("general.name");
    summary_.n_layer       = n_layer_;
    summary_.n_embd        = n_embd_;
    summary_.n_ff          = n_ff_;
    summary_.n_vocab       = n_vocab;
    summary_.n_ctx_train   = n_ctx_train_;
    summary_.tied_output   = output_ == nullptr;
    summary_.layer_pattern = pattern;
}

ggml_tensor * Qwen35::norm(BuildCtx & b, ggml_tensor * x, ggml_tensor * w) const {
    return ggml_mul(b.ctx, ggml_rms_norm(b.ctx, x, eps_), w);
}

ggml_tensor * Qwen35::l2_norm(BuildCtx & b, ggml_tensor * x) const {
    const float n = (float) x->ne[0];
    return ggml_scale(b.ctx, ggml_rms_norm(b.ctx, x, eps_ / n), 1.0f / sqrtf(n));
}

ggml_tensor * Qwen35::build_layer(BuildCtx & b, int il, ggml_tensor * x) const {
    const Qwen35Layer & L = layers_.at(il);

    ggml_tensor * cur = norm(b, x, L.attn_norm);
    cur = L.recurrent ? build_linear_attn(b, L, cur) : build_attn(b, L, cur);
    cur = ggml_add(b.ctx, cur, x);

    ggml_tensor * ffn_res = cur;
    cur = norm(b, cur, L.post_norm);
    cur = build_ffn(b, L, cur);
    return ggml_add(b.ctx, cur, ffn_res);
}

ggml_tensor * Qwen35::build_output_norm(BuildCtx & b, ggml_tensor * x) const {
    return norm(b, x, output_norm_);
}

ggml_tensor * Qwen35::build_ffn(BuildCtx & b, const Qwen35Layer & L, ggml_tensor * cur) const {
    ggml_tensor * up   = b.mm(L.ffn_up, cur);
    ggml_tensor * gate = b.mm(L.ffn_gate, cur);
    return b.mm(L.ffn_down, ggml_swiglu_split(b.ctx, gate, up));
}

ggml_tensor * Qwen35::build_attn(BuildCtx & b, const Qwen35Layer & L, ggml_tensor * cur) const {
    ggml_context * ctx = b.ctx;
    const int64_t T  = b.n_tokens;
    const int64_t S  = b.n_seqs;
    const int64_t N  = b.n_rows();
    const int64_t hd = head_dim_;

    ggml_tensor * q_full;
    ggml_tensor * k;
    ggml_tensor * v;
    if (L.wqkv) {
        ggml_tensor * qkv = b.mm(L.wqkv, cur);
        const int64_t nq = n_head_ * hd * 2;
        const int64_t nk = n_head_kv_ * hd;
        q_full = qkv;  // query | gate are the first nq values of every row
        k      = ggml_cont(ctx, ggml_view_2d(ctx, qkv, nk, N, qkv->nb[1], ggml_row_size(qkv->type, nq)));
        v      = ggml_cont(ctx, ggml_view_2d(ctx, qkv, nk, N, qkv->nb[1], ggml_row_size(qkv->type, nq + nk)));
    } else {
        q_full = b.mm(L.wq, cur);
        k      = b.mm(L.wk, cur);
        v      = b.mm(L.wv, cur);
    }

    // views are taken from the contiguous projection output, ggml's view backward needs a contiguous source
    const size_t es = ggml_element_size(q_full);
    ggml_tensor * q = ggml_view_3d(ctx, q_full, hd, n_head_, N, es * hd * 2, q_full->nb[1], 0);
    q = norm(b, q, L.q_norm);

    k = ggml_reshape_3d(ctx, k, hd, n_head_kv_, N);
    k = norm(b, k, L.k_norm);

    ggml_tensor * gate = ggml_view_3d(ctx, q_full, hd, n_head_, N, es * hd * 2, q_full->nb[1], es * hd);
    gate = ggml_cont_2d(ctx, gate, hd * n_head_, N);

    v = ggml_reshape_3d(ctx, v, hd, n_head_kv_, N);

    // tokens of earlier chunks of the same sequences
    const int64_t P = b.chunked ? b.pos0 : 0;

    // text positions [p, p, p, 0], p restarts for every sequence
    ggml_tensor * pos = b.input_i32("pos", 4 * N, [T, S, N, P](int32_t * d) {
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t t = 0; t < T; ++t) {
                const int64_t i = s * T + t;
                d[0 * N + i] = (int32_t) (P + t);
                d[1 * N + i] = (int32_t) (P + t);
                d[2 * N + i] = (int32_t) (P + t);
                d[3 * N + i] = 0;
            }
        }
    });

    int sections[4] = {sections_[0], sections_[1], sections_[2], sections_[3]};
    q = ggml_rope_multi(ctx, q, pos, nullptr, n_rot_, sections, GGML_ROPE_TYPE_IMROPE, (int) n_ctx_train_, rope_base_, 1.0f,
                        0.0f, 1.0f, 32.0f, 1.0f);
    k = ggml_rope_multi(ctx, k, pos, nullptr, n_rot_, sections, GGML_ROPE_TYPE_IMROPE, (int) n_ctx_train_, rope_base_, 1.0f,
                        0.0f, 1.0f, 32.0f, 1.0f);

    // [hd, heads, T, S] -> [hd, T, heads * S]
    // heads and sequences share one dimension so that the GQA broadcast of mul_mat (q head h reads kv head h / r)
    // stays 3D, which its backward pass requires; (h + n_head * s) / r == h / r + n_kv * s
    auto to_3d = [&](ggml_tensor * t, int64_t nh) {
        t = ggml_permute(ctx, ggml_reshape_4d(ctx, t, hd, nh, T, S), 0, 2, 1, 3);
        return ggml_reshape_3d(ctx, ggml_cont(ctx, t), hd, T, nh * S);
    };
    ggml_tensor * q3 = to_3d(q, n_head_);
    ggml_tensor * k3;  // [hd, T_k, n_head_kv * S]
    ggml_tensor * vt;  // [T_k, hd, n_head_kv * S]
    if (!b.chunked) {
        k3 = to_3d(k, n_head_kv_);
        vt = ggml_cont(ctx, ggml_transpose(ctx, to_3d(v, n_head_kv_)));
    } else {
        // carried layout [hd * n_kv, S, T]: the keys (values) of all sequences at one position are contiguous, so the
        // keys of the earlier chunks are a prefix of the carry buffer
        const int64_t nk = hd * n_head_kv_;
        auto to_carry = [&](ggml_tensor * t) {
            return ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, t, nk, T, S), 0, 2, 1, 3));
        };
        ggml_tensor * k_all = to_carry(k);
        ggml_tensor * v_all = to_carry(v);
        b.carry_out = {k_all, v_all};
        if (P > 0) {
            if (b.carry_in.size() != 2 || !b.carry_in[0] || !b.carry_in[1]) {
                throw Error("qwen35: attention layer without the keys and values of the earlier chunks");
            }
            k_all = ggml_concat(ctx, b.carry_in[0], k_all, 2);
            v_all = ggml_concat(ctx, b.carry_in[1], v_all, 2);
        }
        const int64_t Tk = P + T;
        // [hd, n_kv, S, T_k] -> [hd, T_k, n_kv, S] and [T_k, hd, n_kv, S]
        k3 = ggml_permute(ctx, ggml_reshape_4d(ctx, k_all, hd, n_head_kv_, S, Tk), 0, 2, 3, 1);
        k3 = ggml_reshape_3d(ctx, ggml_cont(ctx, k3), hd, Tk, n_head_kv_ * S);
        vt = ggml_permute(ctx, ggml_reshape_4d(ctx, v_all, hd, n_head_kv_, S, Tk), 1, 2, 3, 0);
        vt = ggml_reshape_3d(ctx, ggml_cont(ctx, vt), Tk, hd, n_head_kv_ * S);
    }
    const int64_t Tk = P + T;

    // query i (position P + i) sees keys j <= P + i
    const int64_t mask_ne[2] = {Tk, T};
    ggml_tensor * mask = b.input_f32("kq_mask", mask_ne, 2, [T, Tk, P](float * d) {
        for (int64_t i = 0; i < T; ++i) {
            for (int64_t j = 0; j < Tk; ++j) {
                d[i * Tk + j] = j <= P + i ? 0.0f : -INFINITY;
            }
        }
    });

    ggml_tensor * kq = b.mm_f32(k3, q3);  // [T_k, T_q, n_head * S]
    kq = ggml_soft_max_ext(ctx, kq, mask, 1.0f / sqrtf((float) hd), 0.0f);

    ggml_tensor * kqv = b.mm_f32(vt, kq);  // [hd, T_q, n_head * S]
    kqv = ggml_permute(ctx, ggml_reshape_4d(ctx, kqv, hd, T, n_head_, S), 0, 2, 1, 3);  // [hd, n_head, T, S]
    kqv = ggml_cont_2d(ctx, kqv, hd * n_head_, N);

    cur = ggml_mul(ctx, kqv, ggml_sigmoid(ctx, gate));
    return b.mm(L.wo, cur);
}

ggml_tensor * Qwen35::build_linear_attn(BuildCtx & b, const Qwen35Layer & L, ggml_tensor * cur) const {
    ggml_context * ctx = b.ctx;
    const int64_t T = b.n_tokens;
    const int64_t S = b.n_seqs;
    const int64_t N = b.n_rows();

    const int64_t head_k_dim = d_state_;
    const int64_t head_v_dim = d_state_;
    const int64_t key_dim    = head_k_dim * n_k_heads_;
    const int64_t conv_dim   = 2 * key_dim + d_inner_;

    ggml_tensor * qkv;
    ggml_tensor * z;        // base tensor of z, contiguous
    size_t        z_offs = 0;
    if (L.ssm_qkvz) {
        ggml_tensor * qkvz = b.mm(L.ssm_qkvz, cur);
        qkv = ggml_view_2d(ctx, qkvz, conv_dim, N, qkvz->nb[1], 0);
        z      = qkvz;
        z_offs = ggml_row_size(qkvz->type, conv_dim);
    } else {
        qkv = b.mm(L.ssm_qkv, cur);
        z   = b.mm(L.ssm_z, cur);
    }

    ggml_tensor * beta;
    ggml_tensor * alpha;
    if (L.ssm_ba) {
        ggml_tensor * ba = b.mm(L.ssm_ba, cur);
        beta  = ggml_view_4d(ctx, ba, 1, n_v_heads_, T, S, ggml_element_size(ba), ba->nb[1], ba->nb[1] * T, 0);
        alpha = ggml_view_3d(ctx, ba, n_v_heads_, T, S, ba->nb[1], ba->nb[1] * T, ggml_row_size(ba->type, n_v_heads_));
    } else {
        beta  = ggml_reshape_4d(ctx, b.mm(L.ssm_beta, cur), 1, n_v_heads_, T, S);
        alpha = ggml_reshape_3d(ctx, b.mm(L.ssm_alpha, cur), n_v_heads_, T, S);
    }
    beta = ggml_sigmoid(ctx, ggml_is_contiguous(beta) ? beta : ggml_cont(ctx, beta));  // sigmoid backward needs rows

    ggml_tensor * g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, L.ssm_dt)), L.ssm_a);
    g = ggml_reshape_4d(ctx, g, 1, n_v_heads_, T, S);

    // carried state of a chunked sequence: the recurrent state and the last conv_kernel - 1 conv inputs
    const int64_t K1 = conv_kernel_ - 1;
    ggml_tensor * state_in = nullptr;
    ggml_tensor * tail_in  = nullptr;
    if (b.chunked && !b.carry_in.empty()) {
        if (b.carry_in.size() != 2 || !b.carry_in[0] != !b.carry_in[1]) {
            throw Error("qwen35: invalid carried state of a delta net layer");
        }
        if (b.carry_in[0]) {
            state_in = ggml_reshape_4d(ctx, b.carry_in[0], head_v_dim, head_v_dim, n_v_heads_, S);
            tail_in  = ggml_reshape_3d(ctx, b.carry_in[1], K1, conv_dim, S);
        }
    }

    // causal depthwise conv over [zeros(conv_kernel - 1) | qkv] per sequence (the previous chunk's inputs, when chunked)
    ggml_tensor * qkv3 = ggml_reshape_3d(ctx, ggml_is_contiguous(qkv) ? qkv : ggml_cont(ctx, qkv), conv_dim, T, S);
    const int64_t zne[3] = {K1, conv_dim, S};
    ggml_tensor * conv_in = ggml_concat(ctx, tail_in ? tail_in : b.zeros(zne, 3), ggml_transpose(ctx, qkv3), 0);
    ggml_tensor * conv = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, L.ssm_conv1d));  // [conv_dim, T, S]

    const size_t es  = ggml_element_size(conv);
    const size_t nb1 = es * conv_dim;
    ggml_tensor * q = ggml_view_4d(ctx, conv, head_k_dim, n_k_heads_, T, S, es * head_k_dim, nb1, nb1 * T, 0);
    ggml_tensor * k = ggml_view_4d(ctx, conv, head_k_dim, n_k_heads_, T, S, es * head_k_dim, nb1, nb1 * T, es * key_dim);
    ggml_tensor * v = ggml_view_4d(ctx, conv, head_v_dim, n_v_heads_, T, S, es * head_v_dim, nb1, nb1 * T, es * 2 * key_dim);

    q = l2_norm(b, q);
    k = l2_norm(b, k);

    const int64_t sne[4] = {head_v_dim, head_v_dim, n_v_heads_, S};
    ggml_tensor * state = state_in ? state_in : b.zeros(sne, 4);

    ggml_tensor * res = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * out = ggml_view_4d(ctx, res, head_v_dim, n_v_heads_, T, S, ggml_row_size(res->type, head_v_dim),
                                     ggml_row_size(res->type, head_v_dim * n_v_heads_),
                                     ggml_row_size(res->type, head_v_dim * n_v_heads_ * T), 0);

    if (b.chunked) {
        // the final state follows the outputs in res; the next chunk's conv window is the last K1 columns of conv_in
        const int64_t n_state = head_v_dim * head_v_dim * n_v_heads_;
        ggml_tensor * state_out = ggml_view_2d(ctx, res, n_state, S, ggml_row_size(res->type, n_state),
                                               ggml_row_size(res->type, head_v_dim * n_v_heads_ * T * S));
        ggml_tensor * tail_out = ggml_view_3d(ctx, conv_in, K1, conv_dim, S, conv_in->nb[1], conv_in->nb[2], T * conv_in->nb[0]);
        tail_out = ggml_reshape_2d(ctx, ggml_cont(ctx, tail_out), K1 * conv_dim, S);
        b.carry_out = {state_out, tail_out};
    }

    ggml_tensor * z4 = ggml_view_4d(ctx, z, head_v_dim, n_v_heads_, T, S, ggml_row_size(z->type, head_v_dim), z->nb[1],
                                    z->nb[1] * T, z_offs);
    ggml_tensor * o = ggml_mul(ctx, norm(b, out, L.ssm_norm), ggml_silu(ctx, z4));
    o = ggml_reshape_2d(ctx, o, d_inner_, N);
    return b.mm(L.ssm_out, o);
}

std::vector<ggml_tensor *> Qwen35::lora_targetable() const {
    std::vector<ggml_tensor *> out;
    for (const auto & L : layers_) {
        for (ggml_tensor * t : {L.ssm_qkvz, L.ssm_qkv, L.ssm_z, L.ssm_ba, L.ssm_beta, L.ssm_alpha, L.ssm_out, L.wqkv, L.wq,
                                L.wk, L.wv, L.wo, L.ffn_gate, L.ffn_up, L.ffn_down}) {
            if (t) {
                out.push_back(t);
            }
        }
    }
    return out;
}

std::vector<CarrySpec> Qwen35::carry_specs(int il) const {
    const Qwen35Layer & L = layers_.at(il);
    if (L.recurrent) {
        const int64_t conv_dim = 2 * d_state_ * n_k_heads_ + d_inner_;
        return {{CarryKind::Replace, d_state_ * d_state_ * n_v_heads_}, {CarryKind::Replace, (conv_kernel_ - 1) * conv_dim}};
    }
    return {{CarryKind::Append, head_dim_ * n_head_kv_}, {CarryKind::Append, head_dim_ * n_head_kv_}};
}

size_t Qwen35::layer_work_bytes(int64_t n_tokens, int64_t n_past, int64_t n_seqs) const {
    const int64_t N = n_tokens * n_seqs;
    const int64_t n_keys = n_past + n_tokens;
    const int64_t conv_dim = 2 * d_state_ * n_k_heads_ + d_inner_;
    // widest per-token activations of a layer, each kept a few times (forward, gradient, temporaries)
    const int64_t per_token = std::max<int64_t>({n_head_ * head_dim_ * 2 + 2 * n_head_kv_ * head_dim_, 2 * conv_dim + 2 * d_inner_,
                                                 3 * n_ff_}) +
                              6 * n_embd_;
    size_t bytes = (size_t) N * per_token * sizeof(float) * 6;
    // attention scores, softmax and their gradients
    bytes += (size_t) n_keys * n_tokens * n_head_ * n_seqs * sizeof(float) * 4;
    if (n_past > 0) {
        // keys and values of all positions, concatenated and permuted, and their gradients
        bytes += (size_t) n_keys * n_seqs * 2 * head_dim_ * n_head_kv_ * sizeof(float) * 4;
    }
    // delta net backward checkpoints and gradients of the state
    const int64_t n_ck = (n_tokens + 63) / 64;
    bytes += (size_t) (n_ck + 65) * d_state_ * d_state_ * sizeof(float) * 16;
    return bytes;
}

}  // namespace

std::unique_ptr<Arch> create_arch_qwen35(ModelFile & file) {
    return std::make_unique<Qwen35>(file);
}

}  // namespace tc::detail
