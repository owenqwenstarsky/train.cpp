// forward parity: our graph against libllama on the same GGUF

#include "doctest.h"
#include "support.h"

using tc::tiny::TinyModelOptions;

namespace {

// libllama switches to another delta net evaluation at 32 tokens and more, which changes its logits by ~1e-3
// relative (its prefix logits then depend on the total length); below that both graphs agree to rounding
void check_parity(const TinyModelOptions & o, double tol, tc::BackendKind backend = tc::BackendKind::CPU,
                  int n_tokens = 31) {
    const std::string path = tct::tiny_model(o);
    auto model = tct::load(path, backend);
    const int V = (int) model->summary().n_vocab;

    const tc::Batch b = tct::random_batch(1, n_tokens, V, 7);
    const auto ours = tct::our_logits(*model, nullptr, b);
    const auto ref  = tct::llama_logits(path, b.tokens);
    const double d = tct::rel_max_diff(ours, ref);
    INFO("relative max diff " << d << ", max |logit| " << tct::max_abs(ref));
    CHECK(d < tol);
}

}  // namespace

TEST_SUITE("forward") {

TEST_CASE("logits match libllama, f32 separate tensors") {
    check_parity({}, 1e-5);
}

TEST_CASE("logits match libllama, long sequence") {
    TinyModelOptions o;
    o.tied_output = false;
    check_parity(o, 3e-3, tc::BackendKind::CPU, 64);
}

TEST_CASE("logits match libllama, fused tensors, untied output") {
    TinyModelOptions o;
    o.fused_attn_qkv = true;
    o.fused_ssm = true;
    o.tied_output = false;
    check_parity(o, 1e-5);
}

TEST_CASE("logits match libllama, 8 layers with recurrent_layers array and MTP block") {
    TinyModelOptions o;
    o.n_layer = 8;
    o.mtp = true;
    o.recurrent_layers_array = true;
    check_parity(o, 1e-5);
}

TEST_CASE("logits match libllama, quantized weights") {
    for (ggml_type t : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        const std::string type_name = ggml_type_name(t);
        CAPTURE(type_name);
        TinyModelOptions o;
        o.weight_type = t;
        o.embd_type = t;
        check_parity(o, 2e-3);
    }
}

TEST_CASE("metal logits match libllama") {
    if (!tct::have_metal()) {
        return;
    }
    TinyModelOptions o;
    check_parity(o, 2e-3, tc::BackendKind::Metal);
    o.weight_type = GGML_TYPE_Q4_K;
    o.embd_type = GGML_TYPE_Q4_K;
    check_parity(o, 5e-3, tc::BackendKind::Metal);
}

TEST_CASE("sequences in one batch are independent") {
    auto model = tct::load(tct::tiny_model());
    const int V = (int) model->summary().n_vocab;
    const tc::Batch b2 = tct::random_batch(3, 20, V, 11);
    const auto all = tct::our_logits(*model, nullptr, b2);
    for (int s = 0; s < 3; ++s) {
        tc::Batch b1;
        b1.n_seqs = 1;
        b1.n_tokens = 20;
        b1.tokens.assign(b2.tokens.begin() + s * 20, b2.tokens.begin() + (s + 1) * 20);
        b1.labels.assign(20, -1);
        const auto one = tct::our_logits(*model, nullptr, b1);
        const std::vector<float> part(all.begin() + (size_t) s * 20 * V, all.begin() + (size_t) (s + 1) * 20 * V);
        CHECK(tct::rel_max_diff(part, one) < 1e-5);
    }
}

// opt-in: TRAINCPP_REAL_MODEL=/path/to/qwen35.gguf compares our logits with libllama on a real model
TEST_CASE("logits match libllama on a real model") {
    const char * path = getenv("TRAINCPP_REAL_MODEL");
    if (!path || !*path) {
        return;
    }
    auto tok = tc::Tokenizer::load(path);
    auto ids = tok->tokenize("The capital of France is Paris. The capital of Japan is Tokyo, and the capital of "
                             "Italy is Rome. Rivers: the Seine, the Sumida and the Tiber.", false);
    REQUIRE(ids.size() >= 31);
    ids.resize(31);  // below libllama's switch to another delta net evaluation
    tc::Batch b;
    b.n_seqs = 1;
    b.n_tokens = (int64_t) ids.size();
    b.tokens = ids;
    b.labels.assign(ids.size(), -1);
    const auto ref = tct::llama_logits(path, b.tokens);
    for (auto backend : tct::test_backends()) {
        const std::string backend_name = tc::backend_kind_name(backend);
        CAPTURE(backend_name);
        auto model = tct::load(path, backend);
        const auto ours = tct::our_logits(*model, nullptr, b);
        const double d = tct::rel_max_diff(ours, ref);
        MESSAGE(backend_name << ": relative max diff " << d << ", max |logit| " << tct::max_abs(ref));
        // with F32/F16/BF16 weights both graphs agree to rounding (0.8B F32: cpu 5e-7, metal 9e-4); quantized
        // weights make the CPU quantize activations to 8 bits, and tiny upstream differences flip that rounding
        // (0.8B Q8_0: about 1.5e-2 on both backends)
        bool quantized = false;
        for (const auto & t : model->tensors()) {
            quantized = quantized || (t.type != "f32" && t.type != "f16" && t.type != "bf16");
        }
        const double tol = quantized ? 3e-2 : (backend == tc::BackendKind::CPU ? 1e-5 : 3e-3);
        CHECK(d < tol);
    }
}

}  // TEST_SUITE
