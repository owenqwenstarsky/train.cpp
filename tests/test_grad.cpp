// end-to-end gradient checks of the LoRA parameters

#include "doctest.h"
#include "support.h"

#include "lora/lora_impl.h"

#include <cmath>
#include <random>

using tc::tiny::TinyModelOptions;

namespace {

TinyModelOptions grad_model() {
    TinyModelOptions o;
    o.tied_output = false;  // the tied random model has very large logits, which makes finite differences noisy
    return o;
}

struct Setup {
    std::unique_ptr<tc::BaseModel>   model;
    std::unique_ptr<tc::LoraAdapter> adapter;
    std::unique_ptr<tc::Trainer>     trainer;

    Setup(const std::string & path, tc::BackendKind backend, tc::TrainConfig cfg = {}, tc::LoraConfig lc = {}) {
        model = tct::load(path, backend);
        lc.rank = lc.rank == 16 ? 4 : lc.rank;
        adapter = tc::LoraAdapter::create(*model, lc);
        tct::randomize_adapter(*adapter, 0.05f, 3);
        trainer = std::make_unique<tc::Trainer>(*model, *adapter, cfg);
    }
};

// all gradients, in the order of get_params
std::vector<float> all_grads(tc::Trainer & tr, tc::LoraAdapter & ad) {
    std::vector<float> out;
    for (const auto & t : ad.targets()) {
        for (char w : {'a', 'b'}) {
            const auto g = tr.gradient(t.name, w);
            out.insert(out.end(), g.begin(), g.end());
        }
    }
    return out;
}

double dot(const std::vector<float> & a, const std::vector<float> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += (double) a[i] * b[i];
    return s;
}

// checks the directional derivative along random directions restricted to each target's A and B
void directional_check(Setup & s, const std::vector<tc::Batch> & batches, double tol) {
    auto & ad = *s.adapter;
    s.trainer->compute_gradients(batches);
    const auto g = all_grads(*s.trainer, ad);
    const auto p0 = tct::get_params(ad);

    std::mt19937_64 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    size_t off = 0;
    int n_checked = 0;
    for (const auto & t : ad.targets()) {
        for (char w : {'a', 'b'}) {
            const size_t n = (size_t) (w == 'a' ? t.n_in : t.n_out) * ad.config().rank;
            std::vector<float> d(p0.size(), 0.0f);
            for (size_t i = 0; i < n; ++i) d[off + i] = nd(rng);
            off += n;

            // direction with the norm of the parameter, so that h is a relative step
            double pn = 0.0, dn = 0.0;
            for (size_t k = off - n; k < off; ++k) {
                pn += (double) p0[k] * p0[k];
                dn += (double) d[k] * d[k];
            }
            const double sc = std::sqrt(std::max(pn, 1e-12) / dn);
            for (size_t k = off - n; k < off; ++k) d[k] = (float) (d[k] * sc);

            const double gd = dot(g, d);
            auto loss_at = [&](double step) {
                auto p = p0;
                for (size_t k = 0; k < p.size(); ++k) p[k] += (float) (step * d[k]);
                tct::set_params(ad, p);
                return s.trainer->evaluate(batches).loss;
            };
            // central differences at h and h/2 combined by Richardson extrapolation (error O(h^4))
            const double h = 1e-2;
            const double f1 = (loss_at(h) - loss_at(-h)) / (2.0 * h);
            const double f2 = (loss_at(h / 2) - loss_at(-h / 2)) / h;
            const double fd = (4.0 * f2 - f1) / 3.0;
            tct::set_params(ad, p0);
            CAPTURE(t.name);
            CAPTURE(w);
            CAPTURE(gd);
            CAPTURE(fd);
            CHECK(std::fabs(fd - gd) <= tol * std::fabs(gd) + 5e-4);
            ++n_checked;
        }
    }
    CHECK(n_checked == 2 * (int) ad.targets().size());
}

// loss and gradients with sequences processed in chunks of chunk tokens against whole sequences
void check_chunked(const std::string & path, tc::BackendKind backend, const std::vector<tc::Batch> & batches, int64_t chunk,
                   double tol, tc::LoraConfig lc = {}) {
    CAPTURE(chunk);
    tc::TrainConfig cc;
    cc.chunk_len = chunk;
    Setup whole(path, backend, {}, lc);
    Setup chunked(path, backend, cc, lc);
    const double lw = whole.trainer->compute_gradients(batches);
    const double lch = chunked.trainer->compute_gradients(batches);
    const double dg = tct::rel_max_diff(all_grads(*chunked.trainer, *chunked.adapter), all_grads(*whole.trainer, *whole.adapter));
    CAPTURE(lw);
    CAPTURE(lch);
    CAPTURE(dg);
    CHECK(lch == doctest::Approx(lw).epsilon(tol));
    CHECK(dg < tol);
    CHECK(tct::max_abs(all_grads(*whole.trainer, *whole.adapter)) > 0.0);
}

// sequences of different lengths, right-padded as the batcher does
tc::Batch padded_batch(const std::vector<int64_t> & lengths, int32_t n_vocab, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<tc::Sample> samples;
    int64_t T = 0;
    for (int64_t n : lengths) {
        tc::Sample s;
        for (int64_t i = 0; i < n; ++i) {
            s.tokens.push_back((int32_t) (rng() % n_vocab));
            s.mask.push_back(i % 4 != 1);  // some positions without loss
        }
        T = std::max(T, n);
        samples.push_back(std::move(s));
    }
    std::vector<const tc::Sample *> ptrs;
    for (const auto & s : samples) ptrs.push_back(&s);
    return tc::Batcher::make_batch(ptrs, T, 0);
}

}  // namespace

TEST_SUITE("grad") {

TEST_CASE("chunked sequences give the loss and gradients of whole sequences") {
    const std::string path = tct::tiny_model(grad_model());
    const auto V = (int32_t) tct::load(path)->summary().n_vocab;
    tc::Batch b = tct::random_batch(2, 70, V, 21);
    for (size_t i = 0; i < b.labels.size(); i += 3) b.labels[i] = -1;
    // > 64 tokens per chunk exercises the delta net backward checkpoints inside a chunk
    for (int64_t chunk : {3, 16, 33, 64, 69}) {
        check_chunked(path, tc::BackendKind::CPU, {b}, chunk, 1e-4);
    }
    // chunks shorter than the convolution window (conv_kernel - 1 = 3 tokens)
    const tc::Batch shorter = tct::random_batch(2, 9, V, 22);
    for (int64_t chunk : {1, 2}) {
        check_chunked(path, tc::BackendKind::CPU, {shorter}, chunk, 1e-4);
    }
}

TEST_CASE("chunked sequences: fused tensors, 8 layers, padding, accumulation over micro-batches") {
    TinyModelOptions o = grad_model();
    o.fused_attn_qkv = true;
    o.fused_ssm = true;
    o.n_layer = 8;
    const std::string path = tct::tiny_model(o);
    const auto V = (int32_t) tct::load(path)->summary().n_vocab;
    // the last chunks of the padded batch have no target; the second micro-batch has a single chunk
    const std::vector<tc::Batch> batches = {padded_batch({50, 23, 31}, V, 23), tct::random_batch(1, 9, V, 24)};
    for (int64_t chunk : {10, 20}) {
        check_chunked(path, tc::BackendKind::CPU, batches, chunk, 1e-4);
    }
}

TEST_CASE("chunked sequences with targets in upper layers only") {
    TinyModelOptions o = grad_model();
    o.n_layer = 8;
    const std::string path = tct::tiny_model(o);
    const auto V = (int32_t) tct::load(path)->summary().n_vocab;
    tc::LoraConfig lc;
    lc.targets = {"blk.5.*", "blk.7.ffn_*"};
    check_chunked(path, tc::BackendKind::CPU, {tct::random_batch(2, 30, V, 25)}, 7, 1e-4, lc);
}

TEST_CASE("chunked sequences with quantized base weights") {
    TinyModelOptions o = grad_model();
    o.weight_type = GGML_TYPE_Q4_K;
    const std::string path = tct::tiny_model(o);
    const auto V = (int32_t) tct::load(path)->summary().n_vocab;
    check_chunked(path, tc::BackendKind::CPU, {tct::random_batch(2, 40, V, 26)}, 12, 1e-4);
}

TEST_CASE("finite differences with chunked sequences") {
    tc::TrainConfig cfg;
    cfg.chunk_len = 5;
    Setup s(tct::tiny_model(grad_model()), tc::BackendKind::CPU, cfg);
    const auto V = (int32_t) s.model->summary().n_vocab;
    directional_check(s, {tct::random_batch(2, 17, V, 27)}, 2e-2);
}

TEST_CASE("metal: chunked sequences match whole sequences") {
    if (!tct::have_metal() || getenv("TRAINCPP_TEST_NO_METAL")) {
        return;
    }
    for (int n_head : {2, 8}) {
        CAPTURE(n_head);
        TinyModelOptions o = grad_model();
        o.n_head = n_head;
        o.n_head_kv = n_head / 2 > 1 ? 2 : 1;
        const std::string path = tct::tiny_model(o);
        const auto V = (int32_t) tct::load(path)->summary().n_vocab;
        tc::Batch b = tct::random_batch(2, 70, V, 28);
        for (size_t i = 0; i < b.labels.size(); i += 5) b.labels[i] = -1;
        // Metal stages the base matmuls in half precision, whose rounding depends on the batch shape
        for (int64_t chunk : {2, 24, 65}) {
            check_chunked(path, tc::BackendKind::Metal, {b}, chunk, 3e-3);
        }
    }
}

TEST_CASE("finite differences of every LoRA target, f32 model") {
    Setup s(tct::tiny_model(grad_model()), tc::BackendKind::CPU);
    const auto V = (int32_t) s.model->summary().n_vocab;
    directional_check(s, {tct::random_batch(2, 12, V, 1)}, 2e-2);
}

TEST_CASE("finite differences, fused tensors and 8 layers") {
    TinyModelOptions o = grad_model();
    o.fused_attn_qkv = true;
    o.fused_ssm = true;
    o.n_layer = 8;
    Setup s(tct::tiny_model(o), tc::BackendKind::CPU);
    const auto V = (int32_t) s.model->summary().n_vocab;
    directional_check(s, {tct::random_batch(1, 70, V, 2)}, 2e-2);  // > 64 tokens: two delta net backward chunks
}

TEST_CASE("checkpointed backward equals the full graph") {
    const std::string path = tct::tiny_model(grad_model());
    tc::TrainConfig full;
    full.checkpointing = false;
    Setup a(path, tc::BackendKind::CPU);
    Setup b(path, tc::BackendKind::CPU, full);
    const auto V = (int32_t) a.model->summary().n_vocab;
    const std::vector<tc::Batch> batches = {tct::random_batch(2, 33, V, 4)};
    const double la = a.trainer->compute_gradients(batches);
    const double lb = b.trainer->compute_gradients(batches);
    CHECK(la == doctest::Approx(lb).epsilon(1e-5));
    CHECK(tct::rel_max_diff(all_grads(*a.trainer, *a.adapter), all_grads(*b.trainer, *b.adapter)) < 1e-4);
}

TEST_CASE("loss and gradients do not depend on the head chunk size") {
    const std::string path = tct::tiny_model(grad_model());
    tc::TrainConfig c1;
    c1.head_chunk = 7;
    Setup a(path, tc::BackendKind::CPU, c1);
    Setup b(path, tc::BackendKind::CPU);
    const auto V = (int32_t) a.model->summary().n_vocab;
    tc::Batch batch = tct::random_batch(2, 20, V, 6);
    for (size_t i = 0; i < batch.labels.size(); i += 3) batch.labels[i] = -1;  // some positions without loss
    const double la = a.trainer->compute_gradients({batch});
    const double lb = b.trainer->compute_gradients({batch});
    CHECK(la == doctest::Approx(lb).epsilon(1e-5));
    CHECK(tct::rel_max_diff(all_grads(*a.trainer, *a.adapter), all_grads(*b.trainer, *b.adapter)) < 1e-4);
}

TEST_CASE("gradient accumulation equals one larger batch") {
    const std::string path = tct::tiny_model(grad_model());
    Setup s(path, tc::BackendKind::CPU);
    const auto V = (int32_t) s.model->summary().n_vocab;
    const tc::Batch both = tct::random_batch(2, 16, V, 8);
    tc::Batch b0, b1;
    for (auto * b : {&b0, &b1}) {
        b->n_seqs = 1;
        b->n_tokens = 16;
    }
    b0.tokens.assign(both.tokens.begin(), both.tokens.begin() + 16);
    b0.labels.assign(both.labels.begin(), both.labels.begin() + 16);
    b1.tokens.assign(both.tokens.begin() + 16, both.tokens.end());
    b1.labels.assign(both.labels.begin() + 16, both.labels.end());

    const double l_one = s.trainer->compute_gradients({both});
    const auto g_one = all_grads(*s.trainer, *s.adapter);
    const double l_acc = s.trainer->compute_gradients({b0, b1});
    const auto g_acc = all_grads(*s.trainer, *s.adapter);
    CHECK(l_one == doctest::Approx(l_acc).epsilon(1e-5));
    CHECK(tct::rel_max_diff(g_acc, g_one) < 1e-4);
}

TEST_CASE("targets in upper layers only: backward stops early with the same gradients") {
    const std::string path = tct::tiny_model(grad_model());
    auto model = tct::load(path);
    tc::LoraConfig all;
    all.rank = 4;
    auto ad_all = tc::LoraAdapter::create(*model, all);
    tc::LoraConfig top = all;
    top.targets = {"blk.3.*"};
    auto ad_top = tc::LoraAdapter::create(*model, top);

    // same A/B for blk.3 in both adapters; B = 0 elsewhere so that both models compute the same function
    tct::randomize_adapter(*ad_top, 0.05f, 9);
    auto & wa = ad_all->impl().weights;
    for (auto & w : wa) {
        std::vector<float> zero(ggml_nelements(w.b), 0.0f);
        ggml_backend_tensor_set(w.b, zero.data(), 0, ggml_nbytes(w.b));
        for (auto & t : ad_top->impl().weights) {
            if (t.name == w.name) {
                std::vector<float> v(ggml_nelements(t.a));
                ggml_backend_tensor_get(t.a, v.data(), 0, ggml_nbytes(t.a));
                ggml_backend_tensor_set(w.a, v.data(), 0, ggml_nbytes(w.a));
                v.resize(ggml_nelements(t.b));
                ggml_backend_tensor_get(t.b, v.data(), 0, ggml_nbytes(t.b));
                ggml_backend_tensor_set(w.b, v.data(), 0, ggml_nbytes(w.b));
            }
        }
    }
    const auto V = (int32_t) model->summary().n_vocab;
    const std::vector<tc::Batch> batches = {tct::random_batch(1, 24, V, 10)};
    tc::Trainer tr_all(*model, *ad_all, {});
    const double l_all = tr_all.compute_gradients(batches);
    std::vector<std::vector<float>> g_all;
    for (const auto & t : ad_top->targets()) {
        g_all.push_back(tr_all.gradient(t.name, 'a'));
        g_all.push_back(tr_all.gradient(t.name, 'b'));
    }
    tc::Trainer tr_top(*model, *ad_top, {});
    const double l_top = tr_top.compute_gradients(batches);
    CHECK(l_all == doctest::Approx(l_top).epsilon(1e-6));
    size_t i = 0;
    for (const auto & t : ad_top->targets()) {
        CAPTURE(t.name);
        CHECK(tct::rel_max_diff(tr_top.gradient(t.name, 'a'), g_all[i++]) < 1e-5);
        CHECK(tct::rel_max_diff(tr_top.gradient(t.name, 'b'), g_all[i++]) < 1e-5);
    }
}

TEST_CASE("quantized base weights: gradients match the dequantized f32 model") {
    for (ggml_type t : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        const std::string type_name = ggml_type_name(t);
        CAPTURE(type_name);
        TinyModelOptions q = grad_model();
        q.weight_type = t;
        q.embd_type = t;
        TinyModelOptions f = grad_model();
        f.roundtrip_type = t;
        Setup a(tct::tiny_model(q), tc::BackendKind::CPU);
        Setup b(tct::tiny_model(f), tc::BackendKind::CPU);
        const auto V = (int32_t) a.model->summary().n_vocab;
        const std::vector<tc::Batch> batches = {tct::random_batch(2, 16, V, 12)};
        const double la = a.trainer->compute_gradients(batches);
        const double lb = b.trainer->compute_gradients(batches);
        // the quantized forward also quantizes the activations, so only approximate agreement is expected
        CHECK(la == doctest::Approx(lb).epsilon(2e-2));
        CHECK(tct::rel_max_diff(all_grads(*a.trainer, *a.adapter), all_grads(*b.trainer, *b.adapter)) < 5e-2);
    }
}

TEST_CASE("metal gradients match cpu") {
    if (!tct::have_metal()) {
        return;
    }
    struct Variant {
        ggml_type type;
        int       n_head, n_head_kv;
    };
    // 8 query heads / 2 kv heads is the layout of Qwen3.5-0.8B (q rows longer than one Metal threadgroup)
    for (const Variant & var : {Variant{GGML_TYPE_F32, 2, 1}, Variant{GGML_TYPE_Q4_K, 2, 1}, Variant{GGML_TYPE_F32, 8, 2}}) {
        const ggml_type t = var.type;
        const std::string type_name = ggml_type_name(t);
        CAPTURE(type_name);
        CAPTURE(var.n_head);
        TinyModelOptions o = grad_model();
        o.weight_type = t;
        o.embd_type = t;
        o.n_head = var.n_head;
        o.n_head_kv = var.n_head_kv;
        const std::string path = tct::tiny_model(o);
        Setup c(path, tc::BackendKind::CPU);
        Setup m(path, tc::BackendKind::Metal);
        const auto V = (int32_t) c.model->summary().n_vocab;
        const std::vector<tc::Batch> batches = {tct::random_batch(2, 40, V, 13)};
        const double lc = c.trainer->compute_gradients(batches);
        const double lm = m.trainer->compute_gradients(batches);
        const double dg = tct::rel_max_diff(all_grads(*m.trainer, *m.adapter), all_grads(*c.trainer, *c.adapter));
        MESSAGE("loss cpu " << lc << " metal " << lm << ", gradient difference " << dg);
        CHECK(lc == doctest::Approx(lm).epsilon(2e-3));
        // base matmuls stage activations in half on Metal and in q8_K on the CPU for quantized weights
        CHECK(dg < (t == GGML_TYPE_F32 ? 3e-3 : 3e-2));
    }
}

}  // TEST_SUITE
