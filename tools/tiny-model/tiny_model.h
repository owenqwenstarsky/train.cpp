#pragma once

// writes small random Qwen3.5 dense GGUF files (architecture "qwen35") with a byte-level BPE vocabulary and a ChatML
// template; used by the tests and by the make-tiny-model tool

#include "ggml.h"

#include <cstdint>
#include <string>

namespace tc::tiny {

struct TinyModelOptions {
    int n_layer     = 4;     // trunk layers, every 4th layer is full attention
    int n_embd      = 256;
    int n_ff        = 512;
    int n_head      = 2;
    int n_head_kv   = 1;
    int head_dim    = 256;
    int n_rot       = 64;
    int n_k_heads   = 2;     // gated delta net key heads (ssm.group_count)
    int n_v_heads   = 4;     // value heads (ssm.time_step_rank)
    int d_state     = 128;   // head_k_dim = head_v_dim
    int conv_kernel = 4;
    int n_ctx_train = 4096;

    bool fused_attn_qkv = false;  // blk.N.attn_qkv instead of attn_q / attn_k / attn_v in attention layers
    bool fused_ssm      = false;  // attn_qkv_gate and ssm_beta_alpha instead of the separate tensors
    bool tied_output    = true;   // no output.weight
    bool mtp            = false;  // add one MTP block (nextn_predict_layers = 1)
    bool recurrent_layers_array = false;  // write attention.recurrent_layers instead of full_attention_interval

    ggml_type weight_type = GGML_TYPE_F32;  // 2D projection weights
    ggml_type embd_type   = GGML_TYPE_F32;  // token_embd (and output)
    // when set, weights are quantized to this type and stored dequantized as weight_type / embd_type
    // (an F32 model with exactly the values of a quantized one)
    ggml_type roundtrip_type = GGML_TYPE_COUNT;
    uint64_t  seed        = 1;
    float     init_scale  = 1.0f;           // multiplies the default weight scale 1/sqrt(n_in)
    std::string chat_template;              // tokenizer.chat_template, empty = a plain ChatML template
};

// returns the number of tokens in the vocabulary
int write_tiny_model(const std::string & path, const TinyModelOptions & opts);

// token ids of the special tokens of the tiny vocabulary
struct TinyVocab {
    int n_vocab;
    int endoftext;
    int im_start;
    int im_end;
};
TinyVocab tiny_vocab();

}  // namespace tc::tiny
