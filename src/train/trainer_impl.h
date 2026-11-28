#pragma once

#include "traincpp/trainer.h"

#include "lora/lora_impl.h"
#include "model_impl.h"
#include "train/graph.h"

#include <memory>
#include <string>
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

    TrainerImpl(BaseModel & model, LoraAdapter & adapter, const TrainConfig & cfg);
    ~TrainerImpl();

    void ensure_activations(int64_t n_tokens, int64_t n_seqs);
    void zero_grads();

    // forward of all layers, stores the layer inputs; returns nothing
    void forward_checkpoints(const Batch & b);

    // LM head over all chunks; returns the summed (scaled) loss; writes dL/dx_L into act->dy[0] when backward
    double head(const Batch & b, double loss_scale, bool backward);

    // backward through the layers, accumulating the LoRA gradients
    void backward_layers(const Batch & b);

    // full graph without checkpointing (testing)
    double full_graph(const Batch & b, double loss_scale);

    double micro_batch(const Batch & b, double loss_scale, bool backward);

    double grad_norm();
    void   optimizer_step(double lr, double clip_scale);

    // graph builders (also used by the audit)
    ggml_tensor * build_embed(BuildCtx & bc, const Batch * b);
    struct LayerGraph {
        ggml_tensor * loss = nullptr;
        ggml_tensor * dx   = nullptr;
    };
    LayerGraph build_layer_backward(GraphCtx & g, BuildCtx & bc, int il, bool need_dx, ggml_tensor * dy_in,
                                    ggml_tensor * dy_out);
    ggml_tensor * build_head_chunk(GraphCtx & g, BuildCtx & bc, int64_t n_rows, const int32_t * labels, double loss_scale,
                                   bool backward, ggml_tensor * dx_out);

    void build_backward(GraphCtx & g, ggml_tensor * loss);
};

}  // namespace tc::detail
