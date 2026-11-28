// GGUF loading, architecture checks and LoRA target selection

#include "doctest.h"
#include "support.h"

#include "gguf.h"

#include <cstring>
#include <functional>
#include <set>

using tc::tiny::TinyModelOptions;

namespace {

// copies a GGUF, letting edit() change the metadata and add tensors (in the returned context)
std::string rewrite_gguf(const std::string & src, const std::string & name,
                         const std::function<void(gguf_context *, ggml_context *)> & edit,
                         const std::set<std::string> & drop = {}) {
    ggml_context * data = nullptr;
    gguf_init_params ip = {false, &data};
    gguf_context * in = gguf_init_from_file(src.c_str(), ip);
    REQUIRE(in);
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    for (int64_t i = 0; i < gguf_get_n_tensors(in); ++i) {
        const char * tn = gguf_get_tensor_name(in, i);
        if (!drop.count(tn)) {
            gguf_add_tensor(out, ggml_get_tensor(data, tn));
        }
    }
    ggml_init_params cp = {16 * 1024 * 1024, nullptr, false};
    ggml_context * extra = ggml_init(cp);
    edit(out, extra);
    const std::string dst = tct::temp_dir() + "/" + name + ".gguf";
    REQUIRE(gguf_write_to_file(out, dst.c_str(), false));
    gguf_free(out);
    gguf_free(in);
    ggml_free(data);
    ggml_free(extra);
    return dst;
}

std::string load_error(const std::string & path) {
    try {
        tct::load(path);
    } catch (const tc::Error & e) {
        return e.what();
    }
    return "";
}

}  // namespace

TEST_SUITE("model") {

TEST_CASE("summary of the tiny models") {
    auto m = tct::load(tct::tiny_model());
    const auto & s = m->summary();
    CHECK(s.arch == "qwen35");
    CHECK(s.n_layer == 4);
    CHECK(s.layer_pattern == "RRRA");
    CHECK(s.n_embd == 256);
    CHECK(s.tied_output);
    CHECK(s.n_vocab == tc::tiny::tiny_vocab().n_vocab);

    TinyModelOptions o;
    o.n_layer = 8;
    o.mtp = true;
    o.tied_output = false;
    auto m8 = tct::load(tct::tiny_model(o));
    CHECK(m8->summary().n_layer == 8);  // the MTP block is not a decoder layer
    CHECK(m8->summary().layer_pattern == "RRRARRRA");
    CHECK_FALSE(m8->summary().tied_output);
    for (const auto & n : m8->lora_targetable()) {
        CHECK(n.rfind("blk.8.", 0) != 0);
    }
}

TEST_CASE("weights stay quantized and memory-mapped") {
    TinyModelOptions o;
    o.weight_type = GGML_TYPE_Q4_K;
    o.embd_type = GGML_TYPE_Q6_K;
    auto m = tct::load(tct::tiny_model(o));
    int n_q4 = 0;
    for (const auto & t : m->tensors()) {
        n_q4 += t.type == "q4_K";
    }
    CHECK(n_q4 > 20);
    CHECK(m->summary().weights_bytes < 4u * 1024 * 1024);
}

TEST_CASE("unsupported files are rejected with a reason") {
    const std::string base = tct::tiny_model();

    const auto moe_arch = rewrite_gguf(base, "moe-arch", [](gguf_context * g, ggml_context *) {
        gguf_set_val_str(g, "general.architecture", "qwen35moe");
    });
    CHECK(load_error(moe_arch).find("qwen35moe") != std::string::npos);

    const auto other = rewrite_gguf(base, "llama-arch", [](gguf_context * g, ggml_context *) {
        gguf_set_val_str(g, "general.architecture", "llama");
    });
    CHECK(load_error(other).find("not supported") != std::string::npos);
    CHECK_THROWS_AS(tc::check_model_supported(other), tc::Error);

    const auto adapter = rewrite_gguf(base, "adapter-type", [](gguf_context * g, ggml_context *) {
        gguf_set_val_str(g, "general.type", "adapter");
    });
    CHECK(load_error(adapter).find("adapter") != std::string::npos);

    const auto router = rewrite_gguf(base, "router", [](gguf_context * g, ggml_context * c) {
        ggml_tensor * t = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 8);
        memset(t->data, 0, ggml_nbytes(t));
        ggml_set_name(t, "blk.0.ffn_gate_inp.weight");
        gguf_add_tensor(g, t);
    });
    CHECK(load_error(router).find("MoE") != std::string::npos);

    const auto missing = rewrite_gguf(base, "missing", [](gguf_context *, ggml_context *) {}, {"blk.1.ssm_out.weight"});
    CHECK(load_error(missing).find("blk.1.ssm_out.weight") != std::string::npos);

    CHECK_THROWS_AS(tct::load(tct::temp_dir() + "/does-not-exist.gguf"), tc::Error);
    CHECK_NOTHROW(tc::check_model_supported(base));
    CHECK(tc::supported_architectures() == std::vector<std::string>{"qwen35"});
}

TEST_CASE("LoRA target patterns") {
    auto m = tct::load(tct::tiny_model());
    tc::LoraConfig c;
    CHECK(tc::resolve_lora_targets(*m, c).size() == m->lora_targetable().size());

    c.targets = {"ffn_up"};
    auto t = tc::resolve_lora_targets(*m, c);
    CHECK(t.size() == 4);
    for (const auto & n : t) CHECK(n.find("ffn_up.weight") != std::string::npos);

    c.targets = {"blk.*.ffn_*"};
    c.exclude = {"blk.0.*", "ffn_down"};
    t = tc::resolve_lora_targets(*m, c);
    CHECK(t.size() == 6);  // gate + up in layers 1..3

    c.targets = {"attn_q", "attn_k", "attn_v", "attn_output"};
    c.exclude = {};
    CHECK(tc::resolve_lora_targets(*m, c).size() == 4);  // only layer 3 is full attention

    c.targets = {"no_such_tensor"};
    CHECK_THROWS_AS(tc::LoraAdapter::create(*m, c), tc::Error);

    c.targets = {"output_norm"};
    CHECK(tc::resolve_lora_targets(*m, c).empty());  // norms are never targets
}

TEST_CASE("memory estimate grows with the batch") {
    auto m = tct::load(tct::tiny_model());
    tc::LoraConfig c;
    const auto a = tc::estimate_memory(*m, c, 1, 128, 256);
    const auto b = tc::estimate_memory(*m, c, 4, 512, 256);
    CHECK(a.weights == m->summary().weights_bytes);
    CHECK(a.lora > 0);
    CHECK(b.total() > a.total());
    CHECK(b.checkpoints == 16 * a.checkpoints);
}

TEST_CASE("memory estimate of chunked sequences") {
    auto m = tct::load(tct::tiny_model());
    tc::LoraConfig c;
    const auto whole = tc::estimate_memory(*m, c, 1, 8192, 256);
    const auto same  = tc::estimate_memory(*m, c, 1, 8192, 256, 8192);  // one chunk is whole sequences
    const auto ch    = tc::estimate_memory(*m, c, 1, 8192, 256, 1024);
    CHECK(whole.carried == 0);
    CHECK(same.total() == whole.total());
    CHECK(ch.carried > 0);
    CHECK(ch.checkpoints * 8 == whole.checkpoints);
    CHECK(ch.layer_work < whole.layer_work);  // attention scores of 1024 queries instead of 8192
    CHECK(ch.total() < whole.total());

    // the chosen chunk fits the budget, whole sequences when they fit
    CHECK(tc::choose_chunk_len(*m, c, 1, 8192, 256, whole.total()) == 8192);
    const size_t budget = (ch.total() + whole.total()) / 2;
    const int64_t chosen = tc::choose_chunk_len(*m, c, 1, 8192, 256, budget);
    CHECK(chosen < 8192);
    CHECK(chosen >= 1024);
    CHECK(tc::estimate_memory(*m, c, 1, 8192, 256, chosen).total() <= budget);
    CHECK(tc::choose_chunk_len(*m, c, 1, 8192, 256, 0) == 64);  // nothing fits: the smallest chunk
    CHECK(tc::device_memory(*m) > 0);
}

}  // TEST_SUITE
