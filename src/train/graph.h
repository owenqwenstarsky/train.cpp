#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

namespace tc::detail {

// owns a no_alloc ggml context sized for a graph of n_nodes nodes
class GraphCtx {
  public:
    GraphCtx(size_t n_nodes, bool grads);
    ~GraphCtx();
    GraphCtx(const GraphCtx &) = delete;
    GraphCtx & operator=(const GraphCtx &) = delete;

    ggml_context * ctx() const { return ctx_; }
    ggml_cgraph *  graph() const { return gf_; }
    size_t         size() const { return n_nodes_; }

  private:
    size_t         n_nodes_;
    ggml_context * ctx_ = nullptr;
    ggml_cgraph *  gf_  = nullptr;
};

// sets the gradient of the loss node of a backward graph to 1 (ggml_graph_reset would also zero the accumulators)
void set_loss_grad_one(ggml_cgraph * gb, ggml_tensor * loss);

// flags the loss gradient as a graph input so that the allocator keeps it intact until it is set
void mark_loss_grad_input(ggml_cgraph * gb, ggml_tensor * loss);

// a new leaf tensor [ne0, ne1] F32 that aliases contiguous rows of an allocated tensor, starting at byte offset offs
// (unlike a view it has no op, so it can be flagged as a parameter of one graph without touching the source)
ggml_tensor * alias_rows(ggml_context * ctx, ggml_tensor * src, int64_t ne0, int64_t ne1, size_t offs);

// the same for a 3D leaf [ne0, ne1, ne2]
ggml_tensor * alias_3d(ggml_context * ctx, ggml_tensor * src, int64_t ne0, int64_t ne1, int64_t ne2, size_t offs);

}  // namespace tc::detail
