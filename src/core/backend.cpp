#include "core/backend.h"

#include "core/log.h"

#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <string>
#include <thread>

#ifdef TRAINCPP_METAL
#include "ggml-metal.h"
#endif

namespace tc {

const char * backend_kind_name(BackendKind kind) {
    switch (kind) {
        case BackendKind::CPU:   return "cpu";
        case BackendKind::Metal: return "metal";
    }
    return "?";
}

BackendKind parse_backend_kind(const std::string & s) {
    if (s == "cpu") {
        return BackendKind::CPU;
    }
    if (s == "metal") {
        return BackendKind::Metal;
    }
    throw Error("unknown backend '" + s + "' (expected cpu or metal)");
}

BackendKind default_backend_kind() {
#ifdef TRAINCPP_METAL
    return BackendKind::Metal;
#else
    return BackendKind::CPU;
#endif
}

namespace detail {

static int default_n_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    // leave the efficiency cores alone on Apple silicon, they slow down synchronized work
    return (int) std::max(1u, n > 4 ? n - 2 : n);
}

Backend::Backend(BackendKind kind, int n_threads) : kind_(kind), n_threads_(n_threads > 0 ? n_threads : default_n_threads()) {
    cpu_ = ggml_backend_cpu_init();
    if (!cpu_) {
        throw Error("failed to initialize the CPU backend");
    }
    ggml_backend_cpu_set_n_threads(cpu_, n_threads_);

    if (kind == BackendKind::Metal) {
#ifdef TRAINCPP_METAL
        main_ = ggml_backend_metal_init();
        if (!main_) {
            ggml_backend_free(cpu_);
            throw Error("failed to initialize the Metal backend");
        }
#else
        ggml_backend_free(cpu_);
        throw Error("this build of traincpp has no Metal support");
#endif
    } else {
        main_ = cpu_;
    }
    main_dev_ = ggml_backend_get_device(main_);
}

Backend::~Backend() {
    if (sched_) {
        ggml_backend_sched_free(sched_);
    }
    if (main_ && main_ != cpu_) {
        ggml_backend_free(main_);
    }
    if (cpu_) {
        ggml_backend_free(cpu_);
    }
}

ggml_backend_buffer_type_t Backend::main_buft() const {
    return ggml_backend_get_default_buffer_type(main_);
}

ggml_backend_buffer_t Backend::alloc_ctx_tensors(ggml_context * ctx) const {
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, main_buft());
    if (!buf) {
        throw Error("failed to allocate a backend buffer");
    }
    ggml_backend_buffer_clear(buf, 0);
    return buf;
}

bool Backend::supports_op(const ggml_tensor * op) const {
    return ggml_backend_supports_op(main_, op);
}

void Backend::ensure_sched(size_t graph_size) {
    if (sched_ && sched_graph_size_ >= graph_size) {
        return;
    }
    if (sched_) {
        ggml_backend_sched_free(sched_);
        sched_ = nullptr;
    }
    ggml_backend_t backends[2];
    int n = 0;
    backends[n++] = main_;
    if (main_ != cpu_) {
        backends[n++] = cpu_;
    }
    sched_graph_size_ = std::max<size_t>(graph_size, 8192);
    sched_ = ggml_backend_sched_new(backends, nullptr, n, sched_graph_size_, false, false);
    if (!sched_) {
        throw Error("failed to create the backend scheduler");
    }
}

void Backend::prepare(ggml_cgraph * gf) {
    ensure_sched((size_t) ggml_graph_size(gf));
    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, gf)) {
        throw Error("failed to allocate a compute graph (out of memory?)");
    }
    last_n_splits_ = ggml_backend_sched_get_n_splits(sched_);
}

void Backend::run(ggml_cgraph * gf) {
    const ggml_status st = ggml_backend_sched_graph_compute(sched_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        throw Error(std::string("graph compute failed: ") + ggml_status_to_string(st));
    }
}

}  // namespace detail
}  // namespace tc
