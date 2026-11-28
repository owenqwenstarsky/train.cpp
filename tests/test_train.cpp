// training loop, optimizer, resume and adapter files

#include "doctest.h"
#include "support.h"

#include "lora/lora_impl.h"

#include "gguf.h"

#include <cmath>

using tc::tiny::TinyModelOptions;

namespace {

TinyModelOptions untied() {
    TinyModelOptions o;
    o.tied_output = false;
    return o;
}

tc::LoraConfig small_lora() {
    tc::LoraConfig c;
    c.rank = 4;
    c.alpha = 8;
    return c;
}

}  // namespace

TEST_SUITE("train") {

TEST_CASE("a fixed batch is overfit") {
    for (auto backend : tct::test_backends()) {
        const std::string backend_name = tc::backend_kind_name(backend);
        CAPTURE(backend_name);
        auto model = tct::load(tct::tiny_model(untied()), backend);
        auto ad = tc::LoraAdapter::create(*model, small_lora());
        tc::TrainConfig cfg;
        cfg.lr = 1e-2;
        cfg.max_steps = 40;
        cfg.schedule = tc::LrSchedule::Constant;
        tc::Trainer tr(*model, *ad, cfg);
        const auto b = tct::random_batch(2, 16, (int32_t) model->summary().n_vocab, 21);
        const double first = tr.evaluate({b}).loss;
        double last = first;
        for (int i = 0; i < 40; ++i) {
            const auto m = tr.step({b});
            CHECK(std::isfinite(m.loss));
            last = m.loss;
        }
        last = tr.evaluate({b}).loss;
        MESSAGE("loss " << first << " -> " << last);
        CHECK(last < 0.25 * first);
        CHECK(tr.step_count() == 40);
    }
}

TEST_CASE("one AdamW step moves every parameter by about lr against its gradient") {
    auto model = tct::load(tct::tiny_model(untied()));
    auto ad = tc::LoraAdapter::create(*model, small_lora());
    tct::randomize_adapter(*ad, 0.05f, 1);
    tc::TrainConfig cfg;
    cfg.lr = 1e-3;
    cfg.grad_clip = 0.0;
    cfg.schedule = tc::LrSchedule::Constant;
    cfg.weight_decay = 0.1;
    tc::Trainer tr(*model, *ad, cfg);
    const auto b = tct::random_batch(1, 12, (int32_t) model->summary().n_vocab, 2);

    const auto p0 = tct::get_params(*ad);
    tr.compute_gradients({b});
    std::vector<float> g;
    for (const auto & t : ad->targets()) {
        for (char w : {'a', 'b'}) {
            const auto x = tr.gradient(t.name, w);
            g.insert(g.end(), x.begin(), x.end());
        }
    }
    tr.step({b});
    const auto p1 = tct::get_params(*ad);
    int n_checked = 0;
    for (size_t i = 0; i < p0.size(); ++i) {
        if (std::fabs(g[i]) < 1e-5) {
            continue;
        }
        // first step: m_hat = g, v_hat = g^2, decoupled weight decay
        const double expect = p0[i] * (1.0 - cfg.lr * cfg.weight_decay) - cfg.lr * (g[i] > 0 ? 1.0 : -1.0);
        if (std::fabs(p1[i] - expect) > 1e-6 + 1e-3 * cfg.lr) {
            FAIL_CHECK("param " << i << ": " << p1[i] << " expected " << expect);
            break;
        }
        ++n_checked;
    }
    CHECK(n_checked > 1000);
}

TEST_CASE("learning rate schedule") {
    auto model = tct::load(tct::tiny_model());
    auto ad = tc::LoraAdapter::create(*model, small_lora());
    tc::TrainConfig cfg;
    cfg.lr = 1.0;
    cfg.max_steps = 110;
    cfg.warmup_steps = 10;
    cfg.min_lr_ratio = 0.1;
    tc::Trainer tr(*model, *ad, cfg);
    CHECK(tr.lr_at(0) == doctest::Approx(0.1));
    CHECK(tr.lr_at(9) == doctest::Approx(1.0));
    CHECK(tr.lr_at(10) == doctest::Approx(1.0));
    CHECK(tr.lr_at(60) == doctest::Approx(0.55));
    CHECK(tr.lr_at(110) == doctest::Approx(0.1));
    CHECK(tr.lr_at(500) == doctest::Approx(0.1));
}

TEST_CASE("resuming from a saved state continues exactly") {
    const std::string path = tct::tiny_model(untied());
    const auto V = (int32_t) tc::tiny::tiny_vocab().n_vocab;
    std::vector<tc::Batch> batches;
    for (int i = 0; i < 6; ++i) batches.push_back(tct::random_batch(1, 10, V, 100 + i));
    tc::TrainConfig cfg;
    cfg.lr = 5e-3;
    cfg.max_steps = 6;

    auto m1 = tct::load(path);
    auto a1 = tc::LoraAdapter::create(*m1, small_lora());
    tc::Trainer t1(*m1, *a1, cfg);
    for (int i = 0; i < 6; ++i) t1.step({batches[i]});
    const auto ref = tct::get_params(*a1);

    auto m2 = tct::load(path);
    auto a2 = tc::LoraAdapter::create(*m2, small_lora());
    const std::string state = tct::temp_dir() + "/state.gguf";
    {
        tc::Trainer t2(*m2, *a2, cfg);
        for (int i = 0; i < 3; ++i) t2.step({batches[i]});
        t2.save_state(state, "{\"cursor\": 3}");
    }
    auto m3 = tct::load(path);
    tc::LoraConfig other = small_lora();
    other.seed = 999;  // the state overwrites the initial values
    auto a3 = tc::LoraAdapter::create(*m3, other);
    tc::Trainer t3(*m3, *a3, cfg);
    CHECK(t3.load_state(state) == "{\"cursor\": 3}");
    CHECK(t3.step_count() == 3);
    for (int i = 3; i < 6; ++i) t3.step({batches[i]});
    CHECK(tct::rel_max_diff(tct::get_params(*a3), ref) < 1e-6);

    tc::LoraConfig wrong = small_lora();
    wrong.rank = 8;
    auto a4 = tc::LoraAdapter::create(*m3, wrong);
    tc::Trainer t4(*m3, *a4, cfg);
    CHECK_THROWS_AS(t4.load_state(state), tc::Error);
}

TEST_CASE("adapter GGUF round trip") {
    auto model = tct::load(tct::tiny_model());
    auto ad = tc::LoraAdapter::create(*model, small_lora());
    tct::randomize_adapter(*ad, 0.1f, 4);
    const std::string p32 = tct::temp_dir() + "/rt32.gguf";
    const std::string p16 = tct::temp_dir() + "/rt16.gguf";
    ad->save_gguf(p32);
    ad->save_gguf(p16, tc::AdapterDType::F16);

    auto b32 = tc::LoraAdapter::load_gguf(*model, p32);
    CHECK(b32->config().rank == 4);
    CHECK(b32->config().alpha == doctest::Approx(8.0));
    CHECK(b32->targets().size() == ad->targets().size());
    CHECK(tct::get_params(*b32) == tct::get_params(*ad));
    auto b16 = tc::LoraAdapter::load_gguf(*model, p16);
    CHECK(tct::rel_max_diff(tct::get_params(*b16), tct::get_params(*ad)) < 1e-3);

    // llama.cpp layout and metadata
    gguf_init_params ip = {true, nullptr};
    gguf_context * g = gguf_init_from_file(p32.c_str(), ip);
    REQUIRE(g);
    CHECK(std::string(gguf_get_val_str(g, gguf_find_key(g, "general.type"))) == "adapter");
    CHECK(std::string(gguf_get_val_str(g, gguf_find_key(g, "adapter.type"))) == "lora");
    CHECK(gguf_find_tensor(g, "blk.0.ffn_up.weight.lora_a") >= 0);
    CHECK(gguf_find_tensor(g, "blk.0.ffn_up.weight.lora_b") >= 0);
    gguf_free(g);

    // an adapter for another model is rejected
    TinyModelOptions o;
    o.n_embd = 128;
    o.head_dim = 128;
    auto other = tct::load(tct::tiny_model(o));
    CHECK_THROWS_AS(tc::LoraAdapter::load_gguf(*other, p32), tc::Error);
    CHECK_THROWS_AS(tc::LoraAdapter::load_gguf(*model, tct::tiny_model()), tc::Error);
}

TEST_CASE("saved adapters give the same logits in libllama") {
    for (bool fused : {false, true}) {
        CAPTURE(fused);
        TinyModelOptions o = untied();
        o.fused_attn_qkv = fused;
        o.fused_ssm = fused;
        const std::string path = tct::tiny_model(o);
        auto model = tct::load(path);
        auto ad = tc::LoraAdapter::create(*model, small_lora());
        tct::randomize_adapter(*ad, 0.2f, 5);
        const std::string ap = tct::temp_dir() + "/llama-check-" + std::to_string(fused) + ".gguf";
        ad->save_gguf(ap);

        const tc::Batch b = tct::random_batch(1, 31, (int32_t) model->summary().n_vocab, 6);
        const auto base = tct::our_logits(*model, nullptr, b);
        const auto ours = tct::our_logits(*model, ad.get(), b);
        const auto ref  = tct::llama_logits(path, b.tokens, ap);
        CHECK(tct::rel_max_diff(ours, base) > 1e-2);  // the adapter changes the model
        CHECK(tct::rel_max_diff(ours, ref) < 1e-5);
    }
}

TEST_CASE("evaluate matches the training loss") {
    auto model = tct::load(tct::tiny_model(untied()));
    auto ad = tc::LoraAdapter::create(*model, small_lora());
    tct::randomize_adapter(*ad, 0.05f, 7);
    tc::Trainer tr(*model, *ad, {});
    const auto V = (int32_t) model->summary().n_vocab;
    const std::vector<tc::Batch> bs = {tct::random_batch(2, 9, V, 8), tct::random_batch(1, 17, V, 9)};
    const double lt = tr.compute_gradients(bs);
    const auto em = tr.evaluate(bs);
    CHECK(em.n_targets == 2 * 9 + 17);
    CHECK(lt == doctest::Approx(em.loss).epsilon(1e-5));
}

TEST_CASE("evaluate with chunked sequences matches whole sequences") {
    auto model = tct::load(tct::tiny_model(untied()));
    auto ad = tc::LoraAdapter::create(*model, small_lora());
    tct::randomize_adapter(*ad, 0.05f, 7);
    tc::TrainConfig cc;
    cc.chunk_len = 6;
    tc::Trainer whole(*model, *ad, {});
    tc::Trainer chunked(*model, *ad, cc);
    const auto V = (int32_t) model->summary().n_vocab;
    // 1, 2 and 5 chunks: evaluation keeps two alternating recurrent states
    const std::vector<tc::Batch> bs = {tct::random_batch(2, 5, V, 8), tct::random_batch(1, 9, V, 9), tct::random_batch(2, 29, V, 10)};
    const auto ew = whole.evaluate(bs);
    const auto ec = chunked.evaluate(bs);
    CHECK(ec.n_targets == ew.n_targets);
    CHECK(ec.loss == doctest::Approx(ew.loss).epsilon(1e-5));
    CHECK(chunked.compute_gradients(bs) == doctest::Approx(ew.loss).epsilon(1e-5));
}

TEST_CASE("training with chunked sequences follows training with whole sequences") {
    for (auto backend : tct::test_backends()) {
        const std::string backend_name = tc::backend_kind_name(backend);
        CAPTURE(backend_name);
        auto model = tct::load(tct::tiny_model(untied()), backend);
        auto ad_w = tc::LoraAdapter::create(*model, small_lora());
        auto ad_c = tc::LoraAdapter::create(*model, small_lora());
        tct::set_params(*ad_c, tct::get_params(*ad_w));
        tc::TrainConfig cfg;
        cfg.lr = 1e-2;
        cfg.max_steps = 10;
        cfg.schedule = tc::LrSchedule::Constant;
        tc::Trainer tw(*model, *ad_w, cfg);
        cfg.chunk_len = 7;
        tc::Trainer tc_(*model, *ad_c, cfg);
        const auto b = tct::random_batch(2, 30, (int32_t) model->summary().n_vocab, 22);
        const double first = tw.evaluate({b}).loss;
        double lw = 0.0, lc = 0.0;
        for (int i = 0; i < 10; ++i) {
            lw = tw.step({b}).loss;
            lc = tc_.step({b}).loss;
        }
        MESSAGE("loss " << first << " -> whole " << lw << ", chunked " << lc);
        CHECK(lw < 0.8 * first);
        CHECK(lc == doctest::Approx(lw).epsilon(backend == tc::BackendKind::CPU ? 1e-3 : 2e-2));
        // Adam moves every parameter by about lr whatever the size of its gradient, so the half precision staging of
        // Metal's matmuls (which depends on the batch shape) can flip the step of parameters with tiny gradients
        if (backend == tc::BackendKind::CPU) {
            CHECK(tct::rel_max_diff(tct::get_params(*ad_c), tct::get_params(*ad_w)) < 1e-3);
        }
    }
}

TEST_CASE("the loss is the mean cross entropy over the labelled tokens") {
    for (auto backend : tct::test_backends()) {
        const std::string backend_name = tc::backend_kind_name(backend);
        CAPTURE(backend_name);
        for (bool tied : {true, false}) {
            CAPTURE(tied);
            TinyModelOptions o;
            o.tied_output = tied;
            auto model = tct::load(tct::tiny_model(o), backend);
            auto ad = tc::LoraAdapter::create(*model, small_lora());
            tct::randomize_adapter(*ad, 0.05f, 11);
            const int64_t V = model->summary().n_vocab;
            tc::Batch b = tct::random_batch(2, 13, (int32_t) V, 12);
            for (size_t i = 0; i < b.labels.size(); ++i) {
                if (i % 3 != 1) b.labels[i] = -1;  // masked positions (prompt tokens and padding)
            }
            const auto logits = tct::our_logits(*model, ad.get(), b);
            double sum = 0;
            int64_t n = 0;
            for (size_t i = 0; i < b.labels.size(); ++i) {
                if (b.labels[i] < 0) continue;
                const float * x = logits.data() + i * V;
                double mx = -1e30, se = 0;
                for (int64_t j = 0; j < V; ++j) mx = std::max(mx, (double) x[j]);
                for (int64_t j = 0; j < V; ++j) se += std::exp(x[j] - mx);
                sum += std::log(se) + mx - x[b.labels[i]];
                ++n;
            }
            tc::Trainer tr(*model, *ad, {});
            const auto em = tr.evaluate({b});
            CHECK(em.n_targets == n);
            CHECK(em.loss == doctest::Approx(sum / n).epsilon(1e-4));
            CHECK(tr.compute_gradients({b}) == doctest::Approx(sum / n).epsilon(1e-4));
        }
    }
}

TEST_CASE("invalid batches are rejected") {
    auto model = tct::load(tct::tiny_model());
    auto ad = tc::LoraAdapter::create(*model, small_lora());
    tc::Trainer tr(*model, *ad, {});
    tc::Batch b = tct::random_batch(1, 4, 10, 1);
    b.tokens[0] = 1 << 20;
    CHECK_THROWS_AS(tr.step({b}), tc::Error);
    tc::Batch nolabels = tct::random_batch(1, 4, 10, 1);
    nolabels.labels.assign(4, -1);
    CHECK_THROWS_AS(tr.step({nolabels}), tc::Error);
}

}  // TEST_SUITE
