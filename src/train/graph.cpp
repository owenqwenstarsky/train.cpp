#include "train/graph.h"

#include "traincpp/common.h"

#include "ggml-backend.h"

namespace tc::detail {

GraphCtx::GraphCtx(size_t n_nodes, bool grads) : n_nodes_(n_nodes) {
    // tensors: nodes + leafs + the gradient tensors created by the backward pass
    const size_t n_tensors = n_nodes * (grads ? 3 : 2) + 64;
    ggml_init_params ip = {ggml_tensor_overhead() * n_tensors + ggml_graph_overhead_custom(n_nodes, grads), nullptr, true};
    ctx_ = ggml_init(ip);
    if (!ctx_) {
        throw Error("failed to create a graph context");
    }
    gf_ = ggml_new_graph_custom(ctx_, n_nodes, grads);
}

GraphCtx::~GraphCtx() {
    ggml_free(ctx_);
}

void mark_loss_grad_input(ggml_cgraph * gb, ggml_tensor * loss) {
    ggml_tensor * g = ggml_graph_get_grad_acc(gb, loss);
    if (!g) {
        throw Error("backward graph has no loss gradient");
    }
    ggml_set_input(g);
}

void set_loss_grad_one(ggml_cgraph * gb, ggml_tensor * loss) {
    ggml_tensor * g = ggml_graph_get_grad_acc(gb, loss);
    if (!g) {
        throw Error("backward graph has no loss gradient");
    }
    const float one = 1.0f;
    ggml_backend_tensor_set(g, &one, 0, sizeof(float));
}

ggml_tensor * alias_rows(ggml_context * ctx, ggml_tensor * src, int64_t ne0, int64_t ne1, size_t offs) {
    return alias_3d(ctx, src, ne0, ne1, 1, offs);
}

ggml_tensor * alias_3d(ggml_context * ctx, ggml_tensor * src, int64_t ne0, int64_t ne1, int64_t ne2, size_t offs) {
    if (!src->buffer || !src->data || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src)) {
        throw Error("alias_rows needs an allocated contiguous F32 tensor");
    }
    ggml_tensor * t = ne2 == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    if (offs + ggml_nbytes(t) > ggml_nbytes(src)) {
        throw Error("alias_rows out of bounds");
    }
    ggml_format_name(t, "%s_alias", ggml_get_name(src));
    if (ggml_backend_tensor_alloc(src->buffer, t, (char *) src->data + offs) != GGML_STATUS_SUCCESS) {
        throw Error("alias_rows: tensor alloc failed");
    }
    return t;
}

}  // namespace tc::detail
