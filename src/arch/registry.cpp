#include "arch/arch.h"

#include <cstdlib>
#include <cstring>

namespace tc::detail {

ggml_tensor * BuildCtx::mm_f32(ggml_tensor * a, ggml_tensor * x) {
    ggml_tensor * y = ggml_mul_mat(ctx, a, x);
    // Metal stages both operands of its tiled kernel in half unless F32 is requested
    ggml_prec_set_src(y, GGML_PREC_F32, 1);
    return y;
}

// base weights use the fast kernels, the LoRA path keeps F32
ggml_tensor * BuildCtx::mm(ggml_tensor * w, ggml_tensor * x) {
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (lora) {
        auto it = lora->find(w);
        if (it != lora->end()) {
            ggml_tensor * ab = mm_f32(it->second.b, mm_f32(it->second.a, x));
            y = ggml_add(ctx, y, ggml_scale(ctx, ab, it->second.scale));
        }
    }
    return y;
}

ggml_tensor * BuildCtx::input_i32(const std::string & name, int64_t n, std::function<void(int32_t *)> fill) {
    auto it = named_.find(name);
    if (it != named_.end()) {
        return it->second;
    }
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ggml_set_name(t, name.c_str());
    ggml_set_input(t);
    named_[name] = t;
    inputs_.push_back({t, [fill](ggml_tensor * t) {
        std::vector<int32_t> data(ggml_nelements(t));
        fill(data.data());
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }});
    return t;
}

ggml_tensor * BuildCtx::input_f32(const std::string & name, const int64_t * ne, int n_dims, std::function<void(float *)> fill) {
    auto it = named_.find(name);
    if (it != named_.end()) {
        return it->second;
    }
    ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, n_dims, ne);
    ggml_set_name(t, name.c_str());
    ggml_set_input(t);
    named_[name] = t;
    inputs_.push_back({t, [fill](ggml_tensor * t) {
        std::vector<float> data(ggml_nelements(t));
        fill(data.data());
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }});
    return t;
}

ggml_tensor * BuildCtx::zeros(const int64_t * ne, int n_dims) {
    std::string name = "zeros";
    for (int i = 0; i < n_dims; ++i) {
        name += "_" + std::to_string(ne[i]);
    }
    auto it = named_.find(name);
    if (it != named_.end()) {
        return it->second;
    }
    ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, n_dims, ne);
    ggml_set_name(t, name.c_str());
    ggml_set_input(t);
    named_[name] = t;
    inputs_.push_back({t, [](ggml_tensor * t) { ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t)); }});
    return t;
}

void BuildCtx::fill_inputs() {
    for (auto & in : inputs_) {
        // inputs of graph sections that nothing computed depends on are not allocated
        if (!in.t->buffer) {
            continue;
        }
        in.fill(in.t);
    }
}

int Arch::layer_of(const ggml_tensor * w) const {
    const char * name = ggml_get_name(w);
    if (strncmp(name, "blk.", 4) != 0) {
        return -1;
    }
    return atoi(name + 4);
}

std::vector<std::string> registered_archs() {
    return {"qwen35"};
}

std::unique_ptr<Arch> create_arch(ModelFile & file) {
    const std::string arch = file.get_str("general.architecture");
    if (arch.empty()) {
        throw Error("'" + file.path() + "' has no general.architecture");
    }
    if (file.get_str("general.type") == "adapter") {
        throw Error("'" + file.path() + "' is a LoRA adapter, not a base model");
    }
    if (arch == "qwen35") {
        return create_arch_qwen35(file);
    }
    std::string list;
    for (const auto & a : registered_archs()) {
        list += (list.empty() ? "" : ", ") + a;
    }
    if (arch == "qwen35moe") {
        throw Error("architecture 'qwen35moe' (Qwen3.5 MoE) is not supported yet; supported: " + list);
    }
    throw Error("architecture '" + arch + "' is not supported; supported: " + list);
}

}  // namespace tc::detail
