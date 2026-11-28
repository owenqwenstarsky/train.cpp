#pragma once

#include "traincpp/common.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tc {

struct ModelParams {
    std::string path;                               // GGUF file of the base model
    BackendKind backend   = default_backend_kind();
    int         n_threads = 0;                      // CPU threads, 0 = number of performance cores
};

struct TensorInfo {
    std::string          name;
    std::string          type;   // ggml type name, e.g. "q4_K"
    std::vector<int64_t> ne;
    size_t               nbytes = 0;
};

// architecture-independent summary of the hyperparameters
struct ModelSummary {
    std::string arch;           // GGUF general.architecture
    std::string name;           // GGUF general.name, may be empty
    int64_t     n_layer = 0;    // decoder layers that are executed (MTP blocks excluded)
    int64_t     n_embd  = 0;
    int64_t     n_ff    = 0;
    int64_t     n_vocab = 0;
    int64_t     n_ctx_train = 0;
    bool        tied_output = false;
    std::string layer_pattern;  // one character per layer, e.g. "RRRARRRA" (R = recurrent, A = attention)
    size_t      weights_bytes = 0;
};

namespace detail { struct ModelImpl; }

// frozen base model, memory-mapped from its GGUF file
// the quantized weights are used in place and are never converted to F32
class BaseModel {
  public:
    static std::unique_ptr<BaseModel> load(const ModelParams & params);

    ~BaseModel();
    BaseModel(const BaseModel &) = delete;
    BaseModel & operator=(const BaseModel &) = delete;

    const ModelSummary & summary() const;
    BackendKind          backend() const;
    const std::string &  path() const;

    // names of the 2D weights that can carry a LoRA adapter
    std::vector<std::string> lora_targetable() const;

    // every tensor in the file (including tensors that are not used, e.g. MTP blocks)
    std::vector<TensorInfo> tensors() const;

    detail::ModelImpl & impl() { return *impl_; }
    const detail::ModelImpl & impl() const { return *impl_; }

  private:
    explicit BaseModel(std::unique_ptr<detail::ModelImpl> impl);
    std::unique_ptr<detail::ModelImpl> impl_;
};

// throws tc::Error with a readable reason when the file cannot be trained by this framework
void check_model_supported(const std::string & gguf_path);

// list of architectures this build can train
std::vector<std::string> supported_architectures();

}  // namespace tc
