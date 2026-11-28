#pragma once

#include "traincpp/common.h"
#include "traincpp/model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tc {

struct LoraConfig {
    int   rank  = 16;
    float alpha = 32.0f;
    // glob patterns matched against base tensor names (e.g. "blk.*.ffn_*", "*attn_q.weight")
    // a pattern without '*' or '?' matches the short name of a weight, e.g. "ffn_up" or "attn_qkv"
    std::vector<std::string> targets = {"all"};
    // patterns removed from the selection
    std::vector<std::string> exclude;
    uint64_t seed = 42;
};

enum class AdapterDType { F32, F16 };

struct LoraTargetInfo {
    std::string name;     // base tensor name, e.g. "blk.3.attn_q.weight"
    int64_t     n_in  = 0;
    int64_t     n_out = 0;
};

namespace detail { struct LoraImpl; }

// trainable LoRA adapter for a base model: for every target W, y = W x + (alpha / rank) * B (A x)
class LoraAdapter {
  public:
    static std::unique_ptr<LoraAdapter> create(BaseModel & model, const LoraConfig & config);

    // loads a GGUF LoRA adapter (as written by save_gguf or by llama.cpp's converter)
    static std::unique_ptr<LoraAdapter> load_gguf(BaseModel & model, const std::string & path);

    ~LoraAdapter();
    LoraAdapter(const LoraAdapter &) = delete;
    LoraAdapter & operator=(const LoraAdapter &) = delete;

    // writes a llama.cpp compatible adapter (load it with llama.cpp --lora)
    void save_gguf(const std::string & path, AdapterDType dtype = AdapterDType::F32) const;

    const LoraConfig & config() const;
    float scale() const;  // alpha / rank
    int64_t n_params() const;
    std::vector<LoraTargetInfo> targets() const;

    detail::LoraImpl & impl() { return *impl_; }
    const detail::LoraImpl & impl() const { return *impl_; }

  private:
    explicit LoraAdapter(std::unique_ptr<detail::LoraImpl> impl);
    std::unique_ptr<detail::LoraImpl> impl_;
};

// expands the target patterns against the model, used by LoraAdapter::create and `traincpp info`
std::vector<std::string> resolve_lora_targets(const BaseModel & model, const LoraConfig & config);

}  // namespace tc
