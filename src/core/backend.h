#pragma once

#include "traincpp/common.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <memory>

namespace tc::detail {

// compute backends of one model: the main backend (Metal or CPU) plus the CPU backend as fallback
class Backend {
  public:
    Backend(BackendKind kind, int n_threads);
    ~Backend();
    Backend(const Backend &) = delete;
    Backend & operator=(const Backend &) = delete;

    BackendKind kind() const { return kind_; }
    int         n_threads() const { return n_threads_; }

    ggml_backend_t             main() const { return main_; }
    ggml_backend_t             cpu() const { return cpu_; }
    ggml_backend_dev_t         main_dev() const { return main_dev_; }
    ggml_backend_buffer_type_t main_buft() const;

    // allocates a buffer for all tensors of ctx on the main backend, zero-initialized
    ggml_backend_buffer_t alloc_ctx_tensors(ggml_context * ctx) const;

    // allocates and runs a graph through the scheduler; inputs flagged with ggml_set_input are set by fill()
    // after allocation
    template <typename Fill>
    void compute(ggml_cgraph * gf, Fill && fill) {
        prepare(gf);
        fill();
        run(gf);
    }

    void compute(ggml_cgraph * gf) {
        prepare(gf);
        run(gf);
    }

    // number of backend splits of the last computed graph
    int last_n_splits() const { return last_n_splits_; }

    bool supports_op(const ggml_tensor * op) const;

  private:
    void prepare(ggml_cgraph * gf);
    void run(ggml_cgraph * gf);
    void ensure_sched(size_t graph_size);

    BackendKind          kind_;
    int                  n_threads_;
    ggml_backend_t       main_     = nullptr;
    ggml_backend_t       cpu_      = nullptr;
    ggml_backend_dev_t   main_dev_ = nullptr;
    ggml_backend_sched_t sched_    = nullptr;
    size_t               sched_graph_size_ = 0;
    int                  last_n_splits_ = 0;
};

}  // namespace tc::detail
