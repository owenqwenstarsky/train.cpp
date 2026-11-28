#pragma once

#include "traincpp/trainer.h"

#include "lora/lora_impl.h"
#include "model_impl.h"
#include "train/graph.h"

#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tc::detail {

struct ParamState {
    ggml_tensor * p = nullptr;  // LoRA A or B
    ggml_tensor * g = nullptr;  // gradient accumulator
    ggml_tensor * m = nullptr;  // AdamW first moment
    ggml_tensor * v = nullptr;  // AdamW second moment
};

// activation buffers for one batch shape
struct Activations {
    int64_t                    n_tokens = 0;
    int64_t                    n_seqs   = 0;
    ggml_context *             ctx = nullptr;
    ggml_backend_buffer_t      buf = nullptr;
    std::vector<ggml_tensor *> ckpt;      // layer inputs, ckpt[n_layer] is the final hidden state, [n_embd, N]
    ggml_tensor *              dy[2] = {nullptr, nullptr};

    ~Activations();
};

// state carried between the chunks of the sequences of one batch shape (chunked sequences)
struct SeqState {
    struct Carry {
        CarrySpec     spec;
        // Append:  [n * n_seqs, n_pos] values of positions [0, n_pos), n_pos = (n_chunks - 1) * chunk
        // Replace: [n * n_seqs, n_cols] state at the start of chunk c in column col(c)
        ggml_tensor * val  = nullptr;
        // training only, for the layers that the backward reaches:
        // Append:  [n * n_seqs, n_pos] gradients accumulated from the later chunks
        // Replace: [n * n_seqs, 2] gradient of the state left by chunk c in column c % 2
        ggml_tensor * grad = nullptr;
    };

    int64_t n_tokens = 0;  // tokens per sequence of the batch
    int64_t n_seqs   = 0;
    int64_t chunk    = 0;  // tokens per chunk (the last one may be shorter)
    int64_t n_chunks = 0;
    bool    training = false;  // states of every chunk start and gradients, else only what the forward needs

    ggml_context *          ctx      = nullptr;
    ggml_backend_buffer_t   buf      = nullptr;
    ggml_context *          grad_ctx = nullptr;
    ggml_backend_buffer_t   grad_buf = nullptr;
    std::vector<std::vector<Carry>> layers;

    // column of the state at the start of chunk c >= 1: every chunk's while training, two alternating otherwise
    int64_t col(int64_t c) const { return training ? c - 1 : (c - 1) % 2; }
    int64_t chunk_tokens(int64_t c) const { return std::min(chunk, n_tokens - c * chunk); }

    ~SeqState();
};

struct TrainerImpl {
    BaseModel &   model;
    LoraAdapter & adapter;
    TrainConfig   cfg;

    ModelImpl & m;
    LoraImpl &  lora;
    Backend &   be;
    Arch &      arch;

    ggml_context *          state_ctx = nullptr;
    ggml_backend_buffer_t   grad_buf  = nullptr;
    ggml_backend_buffer_t   moment_buf = nullptr;
    ggml_context *          grad_ctx  = nullptr;
    std::vector<ParamState> params;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> grad_of;  // param -> accumulator

    int64_t step = 0;
    std::unique_ptr<Activations> act;
    std::unique_ptr<SeqState>    seq;

    TrainerImpl(BaseModel & model, LoraAdapter & adapter, const TrainConfig & cfg);
    ~TrainerImpl();

    void ensure_activations(int64_t n_tokens, int64_t n_seqs);
    void ensure_seq_state(int64_t n_tokens, int64_t n_seqs, int64_t chunk, bool training);
    void zero_grads();

    // tokens per chunk for batches of n_tokens tokens per sequence (n_tokens when they are not chunked)
    int64_t chunk_len_for(int64_t n_tokens) const;

    // forward of all layers of whole sequences, stores the layer inputs
    void forward_checkpoints(const Batch & b);

    // forward of chunk c (the batch b holds its tokens); stores the layer inputs and/or the carried state for the
    // later chunks
    void forward_chunk(const Batch & b, int64_t c, bool store_ckpt, bool store_carry);

    // LM head over all chunks; returns the summed (scaled) loss; writes dL/dx_L into act->dy[0] when backward
    double head(const Batch & b, double loss_scale, bool backward);

    // backward through the layers, accumulating the LoRA gradients; c is the chunk of a chunked batch, -1 otherwise
    void backward_layers(const Batch & b, int64_t c = -1);

    // full graph without checkpointing (testing)
    double full_graph(const Batch & b, double loss_scale);

    double micro_batch(const Batch & b, double loss_scale, bool backward);
    double micro_batch_chunked(const Batch & b, int64_t chunk, double loss_scale, bool backward);

    double grad_norm();
    void   optimizer_step(double lr, double clip_scale);

    // graph builders (also used by the audit)
    ggml_tensor * build_embed(BuildCtx & bc, const Batch * b);

    // forward of all layers; c is the chunk when bc.chunked; layer inputs go to act->ckpt when store_ckpt, the
    // carried state to seq when store_carry
    void build_forward(GraphCtx & g, BuildCtx & bc, const Batch * b, int64_t c, bool store_ckpt, bool store_carry);

    struct LayerGraph {
        ggml_tensor * loss = nullptr;
        ggml_tensor * dx   = nullptr;
    };
    // when bc.chunked, c is the chunk: the carried state of the earlier chunks is an input whose gradient is
    // accumulated into seq, and the gradient of the state this chunk carries forward enters the loss
    LayerGraph build_layer_backward(GraphCtx & g, BuildCtx & bc, int il, bool need_dx, ggml_tensor * dy_in,
                                    ggml_tensor * dy_out, int64_t c = -1);
    ggml_tensor * build_head_chunk(GraphCtx & g, BuildCtx & bc, int64_t n_rows, const int32_t * labels, double loss_scale,
                                   bool backward, ggml_tensor * dx_out);

    // carried state of the earlier chunks for layer il of chunk c, as leaves aliasing seq (nullptr in chunk 0)
    // with params, the leaves are parameters; Append gradients accumulate in place (accs), Replace gradients go to
    // the targets listed in replace_grads
    std::vector<ggml_tensor *> carry_inputs(ggml_context * ctx, int il, int64_t c, bool params,
                                            std::unordered_map<const ggml_tensor *, ggml_tensor *> * accs,
                                            std::vector<std::pair<ggml_tensor *, ggml_tensor *>> * replace_grads);

    // extra_accs: gradient accumulators of further parameters (carried state)
    void build_backward(GraphCtx & g, ggml_tensor * loss,
                        const std::unordered_map<const ggml_tensor *, ggml_tensor *> * extra_accs = nullptr);
};

}  // namespace tc::detail
