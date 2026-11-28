#include "tiny_model.h"

#include "gguf.h"

#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace tc::tiny {

namespace {

// GPT-2 byte to unicode mapping, as UTF-8 strings
std::vector<std::string> byte_tokens() {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cp(256, -1);
    for (int b : bs) cp[b] = b;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (cp[b] < 0) {
            cp[b] = 256 + n++;
        }
    }
    std::vector<std::string> out(256);
    for (int b = 0; b < 256; ++b) {
        const int c = cp[b];
        std::string s;
        if (c < 0x80) {
            s += (char) c;
        } else {
            s += (char) (0xC0 | (c >> 6));
            s += (char) (0x80 | (c & 0x3F));
        }
        out[b] = s;
    }
    return out;
}

const char * const k_merges[][2] = {
    {"Ġ", "t"}, {"Ġ", "a"}, {"h", "e"}, {"i", "n"}, {"r", "e"}, {"o", "n"}, {"Ġt", "he"}, {"e", "r"},
    {"Ġ", "s"}, {"a", "t"}, {"e", "n"}, {"o", "u"}, {"Ġ", "w"}, {"i", "s"}, {"Ġ", "o"}, {"Ġ", "c"},
    {"e", "s"}, {"Ġ", "b"}, {"Ġ", "f"}, {"Ġ", "m"}, {"in", "g"}, {"Ġ", "i"}, {"o", "r"}, {"a", "n"},
};

const char * const k_specials[] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"};

constexpr int k_n_merges   = (int) (sizeof(k_merges) / sizeof(k_merges[0]));
constexpr int k_n_specials = (int) (sizeof(k_specials) / sizeof(k_specials[0]));

const char * const k_chat_template =
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";

struct Writer {
    ggml_type                      roundtrip = GGML_TYPE_COUNT;
    gguf_context *                 g;
    ggml_context *                 ctx;
    std::mt19937_64                rng;
    std::vector<std::vector<char>> storage;

    void add(const std::string & name, ggml_type type, std::vector<int64_t> ne, std::vector<float> data, bool quantizable = false) {
        if (quantizable && roundtrip != GGML_TYPE_COUNT) {
            data = round_trip(data, ne[0]);
        }
        int64_t n = 1;
        for (int64_t x : ne) n *= x;
        if ((int64_t) data.size() != n) {
            throw std::runtime_error("tiny model: size mismatch for " + name);
        }
        ggml_tensor * t = ggml_new_tensor(ctx, type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        storage.emplace_back(ggml_nbytes(t));
        char * dst = storage.back().data();
        if (type == GGML_TYPE_F32) {
            memcpy(dst, data.data(), n * sizeof(float));
        } else if (type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(data.data(), (ggml_fp16_t *) dst, n);
        } else if (type == GGML_TYPE_BF16) {
            ggml_fp32_to_bf16_row(data.data(), (ggml_bf16_t *) dst, n);
        } else {
            if (ne[0] % ggml_blck_size(type) != 0) {
                throw std::runtime_error("tiny model: " + name + " row size is not a multiple of the block size");
            }
            ggml_quantize_chunk(type, data.data(), dst, 0, n / ne[0], ne[0], nullptr);
        }
        t->data = dst;
        gguf_add_tensor(g, t);
    }

    std::vector<float> round_trip(const std::vector<float> & x, int64_t n_per_row) {
        const auto * traits = ggml_get_type_traits(roundtrip);
        std::vector<char> q(ggml_row_size(roundtrip, n_per_row) * (x.size() / n_per_row));
        ggml_quantize_chunk(roundtrip, x.data(), q.data(), 0, (int64_t) x.size() / n_per_row, n_per_row, nullptr);
        std::vector<float> y(x.size());
        traits->to_float(q.data(), y.data(), (int64_t) x.size());
        return y;
    }

    std::vector<float> uniform(int64_t n, float lo, float hi) {
        std::uniform_real_distribution<float> d(lo, hi);
        std::vector<float> v(n);
        for (auto & x : v) x = d(rng);
        return v;
    }

    void weight(const std::string & name, ggml_type type, int64_t n_in, int64_t n_out, float scale) {
        const float a = scale / std::sqrt((float) n_in);
        add(name, type, {n_in, n_out}, uniform(n_in * n_out, -a, a), true);
    }

    // RMS norm weights are stored as 1 + w
    void norm(const std::string & name, int64_t n) { add(name, GGML_TYPE_F32, {n}, uniform(n, 0.8f, 1.2f)); }
};

}  // namespace

TinyVocab tiny_vocab() {
    const int base = 256 + k_n_merges;
    return {base + k_n_specials, base + 0, base + 1, base + 2};
}

int write_tiny_model(const std::string & path, const TinyModelOptions & o) {
    if (o.n_layer < 1 || o.n_head % o.n_head_kv != 0 || o.n_v_heads % o.n_k_heads != 0) {
        throw std::runtime_error("tiny model: invalid options");
    }
    const int n_block = o.n_layer + (o.mtp ? 1 : 0);

    Writer w;
    w.roundtrip = o.roundtrip_type;
    w.g = gguf_init_empty();
    w.rng.seed(o.seed);
    ggml_init_params ip = {ggml_tensor_overhead() * (size_t) (n_block * 32 + 64), nullptr, true};
    w.ctx = ggml_init(ip);

    gguf_context * g = w.g;
    gguf_set_val_str(g, "general.architecture", "qwen35");
    gguf_set_val_str(g, "general.name", "tiny-qwen35");
    gguf_set_val_u32(g, "qwen35.block_count", (uint32_t) n_block);
    gguf_set_val_u32(g, "qwen35.context_length", (uint32_t) o.n_ctx_train);
    gguf_set_val_u32(g, "qwen35.embedding_length", (uint32_t) o.n_embd);
    gguf_set_val_u32(g, "qwen35.feed_forward_length", (uint32_t) o.n_ff);
    gguf_set_val_u32(g, "qwen35.attention.head_count", (uint32_t) o.n_head);
    gguf_set_val_u32(g, "qwen35.attention.head_count_kv", (uint32_t) o.n_head_kv);
    gguf_set_val_u32(g, "qwen35.attention.key_length", (uint32_t) o.head_dim);
    gguf_set_val_u32(g, "qwen35.attention.value_length", (uint32_t) o.head_dim);
    gguf_set_val_f32(g, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(g, "qwen35.rope.freq_base", 1e7f);
    gguf_set_val_u32(g, "qwen35.rope.dimension_count", (uint32_t) o.n_rot);
    const int32_t sections[4] = {11, 11, 10, 0};
    gguf_set_arr_data(g, "qwen35.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);
    gguf_set_val_u32(g, "qwen35.ssm.conv_kernel", (uint32_t) o.conv_kernel);
    gguf_set_val_u32(g, "qwen35.ssm.state_size", (uint32_t) o.d_state);
    gguf_set_val_u32(g, "qwen35.ssm.group_count", (uint32_t) o.n_k_heads);
    gguf_set_val_u32(g, "qwen35.ssm.time_step_rank", (uint32_t) o.n_v_heads);
    gguf_set_val_u32(g, "qwen35.ssm.inner_size", (uint32_t) (o.d_state * o.n_v_heads));
    if (o.mtp) {
        gguf_set_val_u32(g, "qwen35.nextn_predict_layers", 1);
    }
    std::vector<bool> recurrent(n_block);
    for (int i = 0; i < n_block; ++i) {
        recurrent[i] = i < o.n_layer && (i + 1) % 4 != 0;
    }
    if (o.recurrent_layers_array) {
        std::vector<int8_t> arr(n_block);
        for (int i = 0; i < n_block; ++i) arr[i] = recurrent[i] ? 1 : 0;
        gguf_set_arr_data(g, "qwen35.attention.recurrent_layers", GGUF_TYPE_BOOL, arr.data(), arr.size());
    } else {
        gguf_set_val_u32(g, "qwen35.full_attention_interval", 4);
    }

    // vocabulary
    const auto bytes = byte_tokens();
    std::vector<std::string> tokens(bytes.begin(), bytes.end());
    std::vector<std::string> merges;
    for (const auto & m : k_merges) {
        merges.push_back(std::string(m[0]) + " " + m[1]);
        tokens.push_back(std::string(m[0]) + m[1]);
    }
    std::vector<int32_t> types(tokens.size(), 1);
    for (int i = 0; i < k_n_specials; ++i) {
        tokens.push_back(k_specials[i]);
        types.push_back(i < 3 ? 3 : 4);  // control, user defined
    }
    std::vector<const char *> tok_ptrs, merge_ptrs;
    for (const auto & t : tokens) tok_ptrs.push_back(t.c_str());
    for (const auto & m : merges) merge_ptrs.push_back(m.c_str());
    const TinyVocab tv = tiny_vocab();
    gguf_set_val_str(g, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "qwen35");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(g, "tokenizer.ggml.merges", merge_ptrs.data(), merge_ptrs.size());
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", (uint32_t) tv.im_end);
    gguf_set_val_u32(g, "tokenizer.ggml.padding_token_id", (uint32_t) tv.endoftext);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_str(g, "tokenizer.chat_template", o.chat_template.empty() ? k_chat_template : o.chat_template.c_str());

    const int64_t n_vocab   = (int64_t) tokens.size();
    const int64_t E         = o.n_embd;
    const int64_t hd        = o.head_dim;
    const int64_t key_dim   = (int64_t) o.d_state * o.n_k_heads;
    const int64_t value_dim = (int64_t) o.d_state * o.n_v_heads;
    const int64_t conv_dim  = 2 * key_dim + value_dim;
    const float   s         = o.init_scale;
    const ggml_type wt      = o.weight_type;

    w.add("token_embd.weight", o.embd_type, {E, n_vocab}, w.uniform(E * n_vocab, -1.0f, 1.0f), true);
    w.norm("output_norm.weight", E);
    if (!o.tied_output) {
        w.weight("output.weight", o.embd_type, E, n_vocab, s);
    }

    for (int il = 0; il < n_block; ++il) {
        auto nm = [il](const char * x) { return "blk." + std::to_string(il) + "." + x; };
        const bool is_mtp = il >= o.n_layer;
        w.norm(nm("attn_norm.weight"), E);
        w.norm(nm("post_attention_norm.weight"), E);
        if (recurrent[il]) {
            if (o.fused_ssm) {
                w.weight(nm("attn_qkv_gate.weight"), wt, E, conv_dim + value_dim, s);
                w.weight(nm("ssm_beta_alpha.weight"), wt, E, 2 * o.n_v_heads, s);
            } else {
                w.weight(nm("attn_qkv.weight"), wt, E, conv_dim, s);
                w.weight(nm("attn_gate.weight"), wt, E, value_dim, s);
                w.weight(nm("ssm_beta.weight"), wt, E, o.n_v_heads, s);
                w.weight(nm("ssm_alpha.weight"), wt, E, o.n_v_heads, s);
            }
            w.add(nm("ssm_conv1d.weight"), GGML_TYPE_F32, {o.conv_kernel, conv_dim},
                  w.uniform(o.conv_kernel * conv_dim, -0.5f, 0.5f));
            w.add(nm("ssm_dt.bias"), GGML_TYPE_F32, {o.n_v_heads}, w.uniform(o.n_v_heads, -1.0f, 1.0f));
            std::vector<float> a = w.uniform(o.n_v_heads, std::log(1.0f), std::log(16.0f));
            for (auto & x : a) x = -std::exp(x);
            w.add(nm("ssm_a"), GGML_TYPE_F32, {o.n_v_heads}, a);
            w.add(nm("ssm_norm.weight"), GGML_TYPE_F32, {o.d_state}, w.uniform(o.d_state, 0.8f, 1.2f));
            w.weight(nm("ssm_out.weight"), wt, value_dim, E, s);
        } else {
            const int64_t nq = (int64_t) o.n_head * hd * 2;
            const int64_t nk = (int64_t) o.n_head_kv * hd;
            if (o.fused_attn_qkv && !is_mtp) {
                w.weight(nm("attn_qkv.weight"), wt, E, nq + 2 * nk, s);
            } else {
                w.weight(nm("attn_q.weight"), wt, E, nq, s);
                w.weight(nm("attn_k.weight"), wt, E, nk, s);
                w.weight(nm("attn_v.weight"), wt, E, nk, s);
            }
            w.weight(nm("attn_output.weight"), wt, (int64_t) o.n_head * hd, E, s);
            w.norm(nm("attn_q_norm.weight"), hd);
            w.norm(nm("attn_k_norm.weight"), hd);
        }
        w.weight(nm("ffn_gate.weight"), wt, E, o.n_ff, s);
        w.weight(nm("ffn_up.weight"), wt, E, o.n_ff, s);
        w.weight(nm("ffn_down.weight"), wt, o.n_ff, E, s);
        if (is_mtp) {
            w.weight(nm("nextn.eh_proj.weight"), wt, 2 * E, E, s);
            w.norm(nm("nextn.enorm.weight"), E);
            w.norm(nm("nextn.hnorm.weight"), E);
        }
    }

    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(w.ctx);
    if (!ok) {
        throw std::runtime_error("tiny model: failed to write " + path);
    }
    return (int) n_vocab;
}

}  // namespace tc::tiny
