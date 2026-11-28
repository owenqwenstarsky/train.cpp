#pragma once

#include "traincpp/lora.h"

#include "arch/arch.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <string>
#include <vector>

namespace tc::detail {

struct LoraWeight {
    std::string   name;            // base tensor name
    ggml_tensor * base = nullptr;  // frozen weight [n_in, n_out]
    ggml_tensor * a    = nullptr;  // [n_in, rank] F32
    ggml_tensor * b    = nullptr;  // [rank, n_out] F32
};

struct LoraImpl {
    BaseModel *             model = nullptr;
    LoraConfig              config;
    float                   scale = 1.0f;
    ggml_context *          ctx   = nullptr;
    ggml_backend_buffer_t   buf   = nullptr;
    std::vector<LoraWeight> weights;
    LoraMap                 map;

    ~LoraImpl();

    // params of the layers in [il0, il1), plus global ones when il0 < 0
    std::vector<const LoraWeight *> weights_of_layer(int il) const;
    int lowest_layer() const;  // lowest layer index with an adapter, n_layer when none
};

// allocates A/B for the given targets on the model's main backend (zero-initialized)
std::unique_ptr<LoraImpl> make_lora_impl(BaseModel & model, const LoraConfig & config,
                                         const std::vector<std::string> & targets);

}  // namespace tc::detail
