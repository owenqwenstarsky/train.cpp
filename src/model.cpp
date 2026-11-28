#include "model_impl.h"

#include "core/log.h"
#include "core/util.h"

namespace tc {

BaseModel::BaseModel(std::unique_ptr<detail::ModelImpl> impl) : impl_(std::move(impl)) {}
BaseModel::~BaseModel() = default;

std::unique_ptr<BaseModel> BaseModel::load(const ModelParams & params) {
    auto impl = std::make_unique<detail::ModelImpl>();
    impl->params = params;
    impl->file   = std::make_unique<detail::ModelFile>(params.path);
    impl->arch   = detail::create_arch(*impl->file);

    impl->summary = impl->arch->summary();
    impl->summary.weights_bytes = impl->file->tensor_bytes();

    impl->backend = std::make_unique<detail::Backend>(params.backend, params.n_threads);
    impl->file->bind(*impl->backend);

    // every op that touches a weight must run on the main backend; report weights it cannot use
    for (ggml_tensor * w : impl->arch->lora_targetable()) {
        ggml_init_params ip = {ggml_tensor_overhead() * 8, nullptr, true};
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w->ne[0], 64);
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        const bool ok = impl->backend->supports_op(y);
        ggml_free(ctx);
        if (!ok) {
            throw Error(std::string("weight '") + ggml_get_name(w) + "' has type " + ggml_type_name(w->type) +
                        " which the " + backend_kind_name(params.backend) + " backend cannot multiply");
        }
    }

    TC_LOG_INFO("loaded %s: arch %s, %lld layers (%s), n_embd %lld, n_vocab %lld, %s of weights, backend %s",
                params.path.c_str(), impl->summary.arch.c_str(), (long long) impl->summary.n_layer,
                impl->summary.layer_pattern.c_str(), (long long) impl->summary.n_embd, (long long) impl->summary.n_vocab,
                detail::format_bytes(impl->summary.weights_bytes).c_str(), backend_kind_name(params.backend));

    return std::unique_ptr<BaseModel>(new BaseModel(std::move(impl)));
}

const ModelSummary & BaseModel::summary() const {
    return impl_->summary;
}

BackendKind BaseModel::backend() const {
    return impl_->backend->kind();
}

const std::string & BaseModel::path() const {
    return impl_->params.path;
}

std::vector<std::string> BaseModel::lora_targetable() const {
    std::vector<std::string> out;
    for (ggml_tensor * t : impl_->arch->lora_targetable()) {
        out.push_back(ggml_get_name(t));
    }
    return out;
}

std::vector<TensorInfo> BaseModel::tensors() const {
    std::vector<TensorInfo> out;
    ggml_context * meta = impl_->file->meta();
    for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
        TensorInfo info;
        info.name = ggml_get_name(t);
        info.type = ggml_type_name(t->type);
        for (int i = 0; i < ggml_n_dims(t); ++i) {
            info.ne.push_back(t->ne[i]);
        }
        info.nbytes = ggml_nbytes(t);
        out.push_back(std::move(info));
    }
    return out;
}

void check_model_supported(const std::string & gguf_path) {
    detail::ModelFile file(gguf_path);
    detail::create_arch(file);
}

std::vector<std::string> supported_architectures() {
    return detail::registered_archs();
}

}  // namespace tc
