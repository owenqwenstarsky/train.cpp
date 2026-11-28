#pragma once

#include "traincpp/model.h"

#include "gguf/model_file.h"

#include "ggml.h"

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace tc::detail {

struct LoraPair {
    ggml_tensor * a     = nullptr;  // [n_in, rank]
    ggml_tensor * b     = nullptr;  // [rank, n_out]
    float         scale = 1.0f;
};

using LoraMap = std::unordered_map<const ggml_tensor *, LoraPair>;

// state that a layer carries from one chunk of a sequence to the next, when a long sequence is processed in chunks
enum class CarryKind {
    Append,   // values per token (attention keys and values): a chunk reads the values of all earlier tokens
    Replace,  // fixed-size state (recurrent state, convolution window): a chunk reads the state left by the previous one
};

struct CarrySpec {
    CarryKind kind;
    int64_t   n;  // floats per token and sequence (Append) or per sequence (Replace)
};

// state shared by the graph builders of one compute graph
class BuildCtx {
  public:
    BuildCtx(ggml_context * ctx, int64_t n_tokens, int64_t n_seqs, const LoraMap * lora)
        : ctx(ctx), n_tokens(n_tokens), n_seqs(n_seqs), lora(lora) {}

    ggml_context * ctx;
    int64_t        n_tokens;  // tokens per sequence
    int64_t        n_seqs;
    const LoraMap * lora;

    int64_t n_rows() const { return n_tokens * n_seqs; }

    // input of the graph section being built (set by the caller, used by the trainer)
    ggml_tensor * input_x = nullptr;

    // chunked sequences: the tokens of this graph are positions [pos0, pos0 + n_tokens) of every sequence
    // when chunked is false, the sequences start at position 0, nothing is carried and carry_in/carry_out are unused
    bool    chunked = false;
    int64_t pos0    = 0;

    // carried state of the layer being built, one entry per CarrySpec of the layer (set by the caller):
    //   Append:  [n, n_seqs, pos0] values of the earlier tokens, nullptr when pos0 == 0
    //   Replace: [n, n_seqs] state left by the previous chunk, nullptr for the first chunk (zero state)
    std::vector<ggml_tensor *> carry_in;
    // set by build_layer when chunked, one entry per CarrySpec:
    //   Append:  [n, n_seqs, n_tokens] contiguous values of the tokens of this chunk
    //   Replace: [n, n_seqs] contiguous state after the last token of this chunk
    std::vector<ggml_tensor *> carry_out;

    // W x, plus the LoRA delta when W has an adapter
    ggml_tensor * mm(ggml_tensor * w, ggml_tensor * x);

    // matrix product of two activations (or LoRA parameters) that must not be staged in half precision
    ggml_tensor * mm_f32(ggml_tensor * a, ggml_tensor * x);

    // graph inputs, created on first use and filled by fill_inputs() after the graph is allocated
    ggml_tensor * input_i32(const std::string & name, int64_t n, std::function<void(int32_t *)> fill);
    ggml_tensor * input_f32(const std::string & name, const int64_t * ne, int n_dims, std::function<void(float *)> fill);
    ggml_tensor * zeros(const int64_t * ne, int n_dims);

    void fill_inputs();

  private:
    struct Input {
        ggml_tensor * t;
        std::function<void(ggml_tensor *)> fill;
    };
    std::unordered_map<std::string, ggml_tensor *> named_;
    std::vector<Input> inputs_;
};

// one supported architecture
class Arch {
  public:
    virtual ~Arch() = default;

    virtual const ModelSummary & summary() const = 0;

    virtual ggml_tensor * tok_embd() const = 0;
    virtual ggml_tensor * output() const = 0;  // LM head [n_embd, n_vocab], may be tok_embd

    // x: [n_embd, n_tokens * n_seqs] F32, rows ordered by sequence
    virtual ggml_tensor * build_layer(BuildCtx & b, int il, ggml_tensor * x) const = 0;
    virtual ggml_tensor * build_output_norm(BuildCtx & b, ggml_tensor * x) const = 0;

    // 2D weights that can carry a LoRA adapter, in layer order
    virtual std::vector<ggml_tensor *> lora_targetable() const = 0;

    // index of the layer that owns a weight, -1 for global weights
    virtual int layer_of(const ggml_tensor * w) const;

    // state a layer carries between the chunks of a sequence
    virtual std::vector<CarrySpec> carry_specs(int il) const = 0;

    // upper bound of graph nodes for one layer forward (the backward graph uses a multiple)
    virtual size_t layer_graph_nodes() const { return 512; }

    // rough bytes of the activations of one layer forward + backward for n_tokens tokens per sequence that follow
    // n_past earlier tokens of the same sequences (chunked sequences)
    virtual size_t layer_work_bytes(int64_t n_tokens, int64_t n_past, int64_t n_seqs) const = 0;
};

std::unique_ptr<Arch> create_arch(ModelFile & file);
std::vector<std::string> registered_archs();

std::unique_ptr<Arch> create_arch_qwen35(ModelFile & file);

}  // namespace tc::detail
