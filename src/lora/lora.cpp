#include "lora/lora_impl.h"

#include "core/log.h"
#include "core/util.h"
#include "model_impl.h"

#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <set>

namespace tc {

namespace detail {

LoraImpl::~LoraImpl() {
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
    if (ctx) {
        ggml_free(ctx);
    }
}

std::vector<const LoraWeight *> LoraImpl::weights_of_layer(int il) const {
    std::vector<const LoraWeight *> out;
    const Arch & arch = *model->impl().arch;
    for (const auto & w : weights) {
        if (arch.layer_of(w.base) == il) {
            out.push_back(&w);
        }
    }
    return out;
}

int LoraImpl::lowest_layer() const {
    const Arch & arch = *model->impl().arch;
    int lo = (int) model->summary().n_layer;
    for (const auto & w : weights) {
        lo = std::min(lo, arch.layer_of(w.base));
    }
    return lo;
}

std::unique_ptr<LoraImpl> make_lora_impl(BaseModel & model, const LoraConfig & config,
                                         const std::vector<std::string> & targets) {
    if (config.rank <= 0) {
        throw Error("LoRA rank must be positive");
    }
    if (targets.empty()) {
        throw Error("no LoRA targets selected");
    }

    auto impl = std::make_unique<LoraImpl>();
    impl->model  = &model;
    impl->config = config;
    impl->scale  = config.alpha / (float) config.rank;

    ggml_init_params ip = {ggml_tensor_overhead() * (2 * targets.size() + 8), nullptr, true};
    impl->ctx = ggml_init(ip);

    ModelFile & file = *model.impl().file;
    for (const auto & name : targets) {
        ggml_tensor * base = file.require(name);
        LoraWeight w;
        w.name = name;
        w.base = base;
        w.a = ggml_new_tensor_2d(impl->ctx, GGML_TYPE_F32, base->ne[0], config.rank);
        w.b = ggml_new_tensor_2d(impl->ctx, GGML_TYPE_F32, config.rank, base->ne[1]);
        ggml_set_name(w.a, (name + ".lora_a").c_str());
        ggml_set_name(w.b, (name + ".lora_b").c_str());
        impl->weights.push_back(w);
    }

    impl->buf = model.impl().backend->alloc_ctx_tensors(impl->ctx);
    for (const auto & w : impl->weights) {
        impl->map[w.base] = LoraPair{w.a, w.b, impl->scale};
    }
    return impl;
}

static std::string short_name(const std::string & name) {
    std::string s = name;
    if (starts_with(s, "blk.")) {
        const size_t dot = s.find('.', 4);
        if (dot != std::string::npos) {
            s = s.substr(dot + 1);
        }
    }
    if (ends_with(s, ".weight")) {
        s = s.substr(0, s.size() - 7);
    }
    return s;
}

static bool pattern_matches(const std::string & pattern, const std::string & name) {
    if (pattern == "all" || pattern == "*") {
        return true;
    }
    if (glob_match(pattern, name)) {
        return true;
    }
    return glob_match(pattern, short_name(name));
}

}  // namespace detail

std::vector<std::string> resolve_lora_targets(const BaseModel & model, const LoraConfig & config) {
    std::vector<std::string> out;
    std::set<std::string> unmatched(config.targets.begin(), config.targets.end());
    for (const auto & name : model.lora_targetable()) {
        bool sel = false;
        for (const auto & p : config.targets) {
            if (detail::pattern_matches(p, name)) {
                sel = true;
                unmatched.erase(p);
            }
        }
        for (const auto & p : config.exclude) {
            if (detail::pattern_matches(p, name)) {
                sel = false;
            }
        }
        if (sel) {
            out.push_back(name);
        }
    }
    for (const auto & p : unmatched) {
        TC_LOG_WARN("LoRA target pattern '%s' matches no weight", p.c_str());
    }
    return out;
}

LoraAdapter::LoraAdapter(std::unique_ptr<detail::LoraImpl> impl) : impl_(std::move(impl)) {}
LoraAdapter::~LoraAdapter() = default;

std::unique_ptr<LoraAdapter> LoraAdapter::create(BaseModel & model, const LoraConfig & config) {
    const auto targets = resolve_lora_targets(model, config);
    auto impl = detail::make_lora_impl(model, config, targets);

    // A ~ U(-1/sqrt(n_in), 1/sqrt(n_in)) (PEFT's kaiming_uniform with a = sqrt(5)), B = 0
    std::mt19937_64 rng(config.seed);
    for (const auto & w : impl->weights) {
        const float bound = 1.0f / sqrtf((float) w.base->ne[0]);
        std::uniform_real_distribution<float> dist(-bound, bound);
        std::vector<float> data(ggml_nelements(w.a));
        for (auto & v : data) {
            v = dist(rng);
        }
        ggml_backend_tensor_set(w.a, data.data(), 0, ggml_nbytes(w.a));
    }

    TC_LOG_INFO("LoRA: rank %d, alpha %.3g, %zu targets, %lld trainable parameters", config.rank, config.alpha,
                impl->weights.size(), (long long) [&] {
                    int64_t n = 0;
                    for (const auto & w : impl->weights) {
                        n += ggml_nelements(w.a) + ggml_nelements(w.b);
                    }
                    return n;
                }());

    return std::unique_ptr<LoraAdapter>(new LoraAdapter(std::move(impl)));
}

std::unique_ptr<LoraAdapter> LoraAdapter::load_gguf(BaseModel & model, const std::string & path) {
    ggml_context * meta = nullptr;
    gguf_init_params gp = {false, &meta};
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        throw Error("failed to read adapter '" + path + "'");
    }
    struct Guard {
        gguf_context * g;
        ggml_context * m;
        ~Guard() {
            gguf_free(g);
            ggml_free(m);
        }
    } guard{g, meta};

    auto get_str = [&](const char * key) -> std::string {
        const int64_t id = gguf_find_key(g, key);
        return id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_STRING ? gguf_get_val_str(g, id) : "";
    };
    if (get_str("general.type") != "adapter" || get_str("adapter.type") != "lora") {
        throw Error("'" + path + "' is not a LoRA adapter");
    }
    if (get_str("general.architecture") != model.summary().arch) {
        throw Error("adapter '" + path + "' is for architecture '" + get_str("general.architecture") + "', the model is '" +
                    model.summary().arch + "'");
    }
    float alpha = 0.0f;
    {
        const int64_t id = gguf_find_key(g, "adapter.lora.alpha");
        if (id >= 0) {
            alpha = gguf_get_val_f32(g, id);
        }
    }

    std::vector<std::string> targets;
    int rank = 0;
    // the data context also holds an internal blob tensor, so the names come from the GGUF tensor list
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const std::string name = gguf_get_tensor_name(g, i);
        const ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
        if (detail::ends_with(name, ".lora_a")) {
            targets.push_back(name.substr(0, name.size() - 7));
        } else if (detail::ends_with(name, ".lora_b")) {
            const int r = (int) t->ne[0];
            if (rank != 0 && rank != r) {
                throw Error("adapter '" + path + "' mixes ranks; only a single rank is supported");
            }
            rank = r;
        } else {
            throw Error("unexpected tensor '" + name + "' in adapter '" + path + "'");
        }
    }
    const auto targetable = model.lora_targetable();
    for (const auto & t : targets) {
        if (std::find(targetable.begin(), targetable.end(), t) == targetable.end()) {
            throw Error("adapter '" + path + "' has a LoRA for '" + t + "', which this framework cannot train");
        }
    }

    LoraConfig config;
    config.rank    = rank;
    config.alpha   = alpha == 0.0f ? (float) rank : alpha;  // llama.cpp uses scale 1 when alpha is missing
    config.targets = targets;
    auto impl = detail::make_lora_impl(model, config, targets);

    for (const auto & w : impl->weights) {
        for (ggml_tensor * dst : {w.a, w.b}) {
            ggml_tensor * src = ggml_get_tensor(meta, ggml_get_name(dst));
            if (!src || !ggml_are_same_shape(src, dst)) {
                throw Error(std::string("adapter tensor '") + ggml_get_name(dst) + "' is missing or has a wrong shape");
            }
            std::vector<float> data(ggml_nelements(src));
            if (src->type == GGML_TYPE_F32) {
                memcpy(data.data(), src->data, ggml_nbytes(src));
            } else {
                const auto * tr = ggml_get_type_traits(src->type);
                if (!tr->to_float) {
                    throw Error(std::string("adapter tensor '") + ggml_get_name(src) + "' has unsupported type " +
                                ggml_type_name(src->type));
                }
                tr->to_float(src->data, data.data(), ggml_nelements(src));
            }
            ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
        }
    }
    return std::unique_ptr<LoraAdapter>(new LoraAdapter(std::move(impl)));
}

void LoraAdapter::save_gguf(const std::string & path, AdapterDType dtype) const {
    const auto & impl = *impl_;
    gguf_context * g = gguf_init_empty();

    gguf_set_val_str(g, "general.architecture", impl.model->summary().arch.c_str());
    gguf_set_val_str(g, "general.type", "adapter");
    gguf_set_val_str(g, "general.name", "traincpp LoRA");
    gguf_set_val_str(g, "adapter.type", "lora");
    gguf_set_val_f32(g, "adapter.lora.alpha", impl.config.alpha);
    gguf_set_val_u32(g, "traincpp.lora.rank", (uint32_t) impl.config.rank);

    const ggml_type type = dtype == AdapterDType::F16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    size_t mem = ggml_tensor_overhead() * (2 * impl.weights.size() + 8);
    for (const auto & w : impl.weights) {
        mem += ggml_row_size(type, ggml_nelements(w.a)) + ggml_row_size(type, ggml_nelements(w.b)) + 64;
    }
    ggml_init_params ip = {mem, nullptr, false};
    ggml_context * ctx = ggml_init(ip);

    std::vector<float> tmp;
    for (const auto & w : impl.weights) {
        for (ggml_tensor * src : {w.a, w.b}) {
            ggml_tensor * dst = ggml_new_tensor(ctx, type, 2, src->ne);
            ggml_set_name(dst, ggml_get_name(src));
            tmp.resize(ggml_nelements(src));
            ggml_backend_tensor_get(src, tmp.data(), 0, ggml_nbytes(src));
            if (type == GGML_TYPE_F32) {
                memcpy(dst->data, tmp.data(), ggml_nbytes(dst));
            } else {
                ggml_fp32_to_fp16_row(tmp.data(), (ggml_fp16_t *) dst->data, ggml_nelements(src));
            }
            gguf_add_tensor(g, dst);
        }
    }

    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    if (!ok) {
        throw Error("failed to write adapter '" + path + "'");
    }
}

const LoraConfig & LoraAdapter::config() const {
    return impl_->config;
}

float LoraAdapter::scale() const {
    return impl_->scale;
}

int64_t LoraAdapter::n_params() const {
    int64_t n = 0;
    for (const auto & w : impl_->weights) {
        n += ggml_nelements(w.a) + ggml_nelements(w.b);
    }
    return n;
}

std::vector<LoraTargetInfo> LoraAdapter::targets() const {
    std::vector<LoraTargetInfo> out;
    for (const auto & w : impl_->weights) {
        out.push_back({w.name, w.base->ne[0], w.base->ne[1]});
    }
    return out;
}

}  // namespace tc
