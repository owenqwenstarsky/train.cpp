#include "support.h"

#include "lora/lora_impl.h"
#include "model_impl.h"
#include "train/graph.h"

#include "llama.h"

#include <cmath>
#include <filesystem>
#include <map>
#include <mutex>
#include <random>
#include <unistd.h>

namespace fs = std::filesystem;

namespace tct {

namespace {

struct TempDir {
    std::string path;
    TempDir() {
        path = (fs::temp_directory_path() / ("traincpp-tests-" + std::to_string(getpid()))).string();
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string key_of(const tc::tiny::TinyModelOptions & o) {
    char buf[512];
    snprintf(buf, sizeof(buf), "L%d-E%d-F%d-H%d-%d-%d-r%d-k%d-v%d-s%d-c%d-fa%d-fs%d-t%d-m%d-ra%d-w%d-e%d-rt%d-seed%llu-sc%g-",
             o.n_layer, o.n_embd, o.n_ff, o.n_head, o.n_head_kv, o.head_dim, o.n_rot, o.n_k_heads, o.n_v_heads, o.d_state,
             o.conv_kernel, o.fused_attn_qkv, o.fused_ssm, o.tied_output, o.mtp, o.recurrent_layers_array,
             (int) o.weight_type, (int) o.embd_type, (int) o.roundtrip_type, (unsigned long long) o.seed, (double) o.init_scale);
    return buf + o.chat_template;
}

}  // namespace

const std::string & temp_dir() {
    static TempDir d;
    return d.path;
}

std::string tiny_model(const tc::tiny::TinyModelOptions & opts) {
    static std::mutex mu;
    static std::map<std::string, std::string> made;
    std::lock_guard<std::mutex> lock(mu);
    const std::string key = key_of(opts);
    auto it = made.find(key);
    if (it != made.end()) {
        return it->second;
    }
    const std::string path = temp_dir() + "/tiny-" + std::to_string(made.size()) + ".gguf";
    tc::tiny::write_tiny_model(path, opts);
    made[key] = path;
    return path;
}

bool have_metal() {
#ifdef TRAINCPP_METAL
    return true;
#else
    return false;
#endif
}

std::vector<tc::BackendKind> test_backends() {
    std::vector<tc::BackendKind> out = {tc::BackendKind::CPU};
    if (have_metal() && !getenv("TRAINCPP_TEST_NO_METAL")) {
        out.push_back(tc::BackendKind::Metal);
    }
    return out;
}

std::unique_ptr<tc::BaseModel> load(const std::string & path, tc::BackendKind backend) {
    tc::ModelParams mp;
    mp.path = path;
    mp.backend = backend;
    return tc::BaseModel::load(mp);
}

std::vector<float> our_logits(tc::BaseModel & model, tc::LoraAdapter * adapter, const tc::Batch & b) {
    auto & mi = model.impl();
    auto & arch = *mi.arch;
    const int64_t L = mi.summary.n_layer;
    const int64_t V = mi.summary.n_vocab;
    const int64_t N = b.n_seqs * b.n_tokens;

    tc::detail::GraphCtx g(arch.layer_graph_nodes() * L + 1024, false);
    tc::detail::BuildCtx bc(g.ctx(), b.n_tokens, b.n_seqs, adapter ? &adapter->impl().map : nullptr);
    ggml_tensor * ids = bc.input_i32("tokens", N, [&b](int32_t * d) {
        std::copy(b.tokens.begin(), b.tokens.end(), d);
    });
    ggml_tensor * x = ggml_get_rows(g.ctx(), arch.tok_embd(), ids);
    for (int64_t l = 0; l < L; ++l) {
        x = arch.build_layer(bc, (int) l, x);
    }
    ggml_tensor * logits = ggml_mul_mat(g.ctx(), arch.output(), arch.build_output_norm(bc, x));
    ggml_set_output(logits);
    ggml_build_forward_expand(g.graph(), logits);
    mi.backend->compute(g.graph(), [&] { bc.fill_inputs(); });

    std::vector<float> out(V * N);
    ggml_backend_tensor_get(logits, out.data(), 0, out.size() * sizeof(float));
    return out;
}

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

std::vector<float> llama_logits(const std::string & model_path, const std::vector<int32_t> & tokens,
                                const std::string & adapter_path, float adapter_scale) {
    static std::once_flag once;
    std::call_once(once, [] { llama_backend_init(); });

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        throw tc::Error("libllama failed to load " + model_path);
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) std::max<size_t>(256, tokens.size() + 16);
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = cp.n_ctx;
    cp.n_seq_max = 1;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        throw tc::Error("libllama failed to create a context");
    }
    llama_adapter_lora * ad = nullptr;
    if (!adapter_path.empty()) {
        ad = llama_adapter_lora_init(model, adapter_path.c_str());
        if (!ad) {
            llama_free(ctx);
            llama_model_free(model);
            throw tc::Error("libllama failed to load adapter " + adapter_path);
        }
        llama_set_adapters_lora(ctx, &ad, 1, &adapter_scale);
    }

    const int n = (int) tokens.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = n;
    const int rc = llama_decode(ctx, batch);
    const int V = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> out;
    if (rc == 0) {
        out.resize((size_t) n * V);
        for (int i = 0; i < n; ++i) {
            const float * l = llama_get_logits_ith(ctx, i);
            std::copy(l, l + V, out.begin() + (size_t) i * V);
        }
    }
    llama_batch_free(batch);
    if (ad) {
        llama_adapter_lora_free(ad);
    }
    llama_free(ctx);
    llama_model_free(model);
    if (rc != 0) {
        throw tc::Error("llama_decode failed with " + std::to_string(rc));
    }
    return out;
}

tc::Batch random_batch(int64_t n_seqs, int64_t n_tokens, int32_t n_vocab, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int32_t> d(0, n_vocab - 1);
    tc::Batch b;
    b.n_seqs = n_seqs;
    b.n_tokens = n_tokens;
    b.tokens.resize(n_seqs * n_tokens);
    b.labels.resize(n_seqs * n_tokens);
    for (auto & t : b.tokens) t = d(rng);
    for (auto & t : b.labels) t = d(rng);
    return b;
}

double max_abs(const std::vector<float> & a) {
    double m = 0.0;
    for (float x : a) m = std::max(m, (double) std::fabs(x));
    return m;
}

double rel_max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return INFINITY;
    }
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = std::fabs((double) a[i] - (double) b[i]);
        if (!(x <= d)) {
            d = std::isnan(x) ? INFINITY : x;
        }
    }
    return d / (max_abs(b) + 1e-12);
}

void randomize_adapter(tc::LoraAdapter & adapter, float scale, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    for (auto & w : adapter.impl().weights) {
        std::vector<float> v(ggml_nelements(w.b));
        for (auto & x : v) x = nd(rng);
        ggml_backend_tensor_set(w.b, v.data(), 0, ggml_nbytes(w.b));
    }
}

std::vector<float> get_params(tc::LoraAdapter & adapter) {
    std::vector<float> out;
    for (auto & w : adapter.impl().weights) {
        for (ggml_tensor * t : {w.a, w.b}) {
            std::vector<float> v(ggml_nelements(t));
            ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
            out.insert(out.end(), v.begin(), v.end());
        }
    }
    return out;
}

void set_params(tc::LoraAdapter & adapter, const std::vector<float> & p) {
    size_t off = 0;
    for (auto & w : adapter.impl().weights) {
        for (ggml_tensor * t : {w.a, w.b}) {
            const size_t n = ggml_nelements(t);
            ggml_backend_tensor_set(t, p.data() + off, 0, n * sizeof(float));
            off += n;
        }
    }
}

}  // namespace tct
