// tokenizer, chat masks, dataset formats and batching

#include "doctest.h"
#include "support.h"

#include <filesystem>
#include <fstream>
#include <set>

namespace {

std::string write_file(const std::string & name, const std::string & content) {
    const std::string p = tct::temp_dir() + "/" + name;
    std::ofstream(p, std::ios::binary) << content;
    return p;
}

const tc::Tokenizer & tok() {
    static auto t = tc::Tokenizer::load(tct::tiny_model());
    return *t;
}

// detokenized runs of masked tokens
std::vector<std::string> masked_spans(const tc::Sample & s) {
    std::vector<std::string> out;
    std::vector<int32_t> cur;
    for (size_t i = 0; i <= s.tokens.size(); ++i) {
        if (i < s.tokens.size() && s.mask[i]) {
            cur.push_back(s.tokens[i]);
        } else if (!cur.empty()) {
            out.push_back(tok().detokenize(cur));
            cur.clear();
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("data") {

TEST_CASE("tokenizer round trip and special tokens") {
    const auto & t = tok();
    const auto v = tc::tiny::tiny_vocab();
    CHECK(t.n_vocab() == v.n_vocab);
    CHECK(t.eos() == v.im_end);
    const std::string text = "the cat sat on the mat, isn't it? \xc3\xa9t\xc3\xa9 123";
    const auto ids = t.tokenize(text, false);
    CHECK(t.detokenize(ids) == text);
    CHECK(ids.size() < text.size());  // merges are used

    const auto sp = t.tokenize("<|im_start|>user", true);
    CHECK(sp.front() == v.im_start);
    const auto lit = t.tokenize("<|im_start|>user", false);
    CHECK(lit.front() != v.im_start);
}

TEST_CASE("chat: every assistant turn is a target, including its end token") {
    std::vector<tc::ChatMessage> msgs = {
        {"system", "be brief", ""},
        {"user", "hi", ""},
        {"assistant", "hello there", ""},
        {"user", "and <|im_end|> now", ""},  // special token text in user input stays plain text
        {"assistant", "ok", ""},
    };
    const auto s = tok().apply_chat(msgs);
    REQUIRE(s.tokens.size() == s.mask.size());
    const auto spans = masked_spans(s);
    REQUIRE(spans.size() == 2);
    CHECK(spans[0] == "hello there<|im_end|>");
    CHECK(spans[1] == "ok<|im_end|>");

    int n_im_end = 0;
    for (int32_t id : s.tokens) n_im_end += id == tc::tiny::tiny_vocab().im_end;
    CHECK(n_im_end == 5);  // one per message, none from the user text
}

TEST_CASE("dataset formats") {
    tc::DatasetOptions o;
    o.cache_dir = "";

    SUBCASE("text") {
        const auto p = write_file("text.jsonl", "{\"text\": \"the cat\"}\n\n{\"text\": \"on the mat\"}\n");
        tc::DatasetStats st;
        const auto d = tc::load_jsonl_dataset(p, tok(), o, &st);
        REQUIRE(d.size() == 2);
        CHECK(st.n_lines == 2);
        CHECK(d[0].tokens.back() == tok().eos());
        for (auto m : d[0].mask) CHECK(m == 1);
    }
    SUBCASE("prompt-completion") {
        const auto p = write_file("pc.jsonl", "{\"prompt\": \"2+2=\", \"completion\": \"4\"}\n");
        const auto d = tc::load_jsonl_dataset(p, tok(), o);
        REQUIRE(d.size() == 1);
        const auto spans = masked_spans(d[0]);
        REQUIRE(spans.size() == 1);
        CHECK(spans[0] == "4<|im_end|>");
        CHECK(d[0].mask[0] == 0);
    }
    SUBCASE("chat with content parts") {
        const auto p = write_file("chat.jsonl",
                                  "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"a\"}, "
                                  "{\"type\": \"text\", \"text\": \"b\"}]}, {\"role\": \"assistant\", \"content\": \"c\"}]}\n");
        const auto d = tc::load_jsonl_dataset(p, tok(), o);
        REQUIRE(d.size() == 1);
        CHECK(masked_spans(d[0]) == std::vector<std::string>{"c<|im_end|>"});
        CHECK(tok().detokenize(d[0].tokens).find("ab") != std::string::npos);
    }
    SUBCASE("truncation and dropping") {
        const auto p = write_file("long.jsonl", "{\"text\": \"the the the the the the the the the the the the\"}\n"
                                                "{\"text\": \"a\"}\n");
        o.max_tokens = 5;
        tc::DatasetStats st;
        auto d = tc::load_jsonl_dataset(p, tok(), o, &st);
        CHECK(st.n_truncated == 1);
        CHECK(d[0].tokens.size() == 5);
        o.drop_long = true;
        d = tc::load_jsonl_dataset(p, tok(), o, &st);
        CHECK(st.n_dropped == 1);
        CHECK(d.size() == 1);
    }
    SUBCASE("errors name the line") {
        const auto p = write_file("bad.jsonl", "{\"text\": \"ok\"}\n{\"text\": \n");
        try {
            tc::load_jsonl_dataset(p, tok(), o);
            FAIL("expected an error");
        } catch (const tc::Error & e) {
            CHECK(std::string(e.what()).find(":2:") != std::string::npos);
        }
        const auto q = write_file("nofmt.jsonl", "{\"foo\": 1}\n");
        CHECK_THROWS_AS(tc::load_jsonl_dataset(q, tok(), o), tc::Error);
        o.format = tc::DataFormat::Chat;
        const auto r = write_file("wrongfmt.jsonl", "{\"text\": \"x\"}\n");
        CHECK_THROWS_AS(tc::load_jsonl_dataset(r, tok(), o), tc::Error);
    }
}

TEST_CASE("tokenized dataset cache") {
    tc::DatasetOptions o;
    o.cache_dir = tct::temp_dir() + "/cache";
    const auto p = write_file("cached.jsonl", "{\"text\": \"the cat\"}\n{\"text\": \"on the mat\"}\n");
    tc::DatasetStats s1, s2;
    const auto a = tc::load_jsonl_dataset(p, tok(), o, &s1);
    const auto b = tc::load_jsonl_dataset(p, tok(), o, &s2);
    CHECK_FALSE(s1.from_cache);
    CHECK(s2.from_cache);
    REQUIRE(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].tokens == b[i].tokens);
        CHECK(a[i].mask == b[i].mask);
    }
    o.max_tokens = 3;  // other options use another cache entry
    tc::DatasetStats s3;
    tc::load_jsonl_dataset(p, tok(), o, &s3);
    CHECK_FALSE(s3.from_cache);
}

TEST_CASE("batches shift labels and pad on the right") {
    tc::Sample a{{1, 2, 3, 4}, {0, 0, 1, 1}};
    tc::Sample b{{5, 6}, {1, 1}};
    const auto batch = tc::Batcher::make_batch({&a, &b}, 100, 99);
    CHECK(batch.n_seqs == 2);
    CHECK(batch.n_tokens == 3);
    CHECK(batch.tokens == std::vector<int32_t>{1, 2, 3, 5, 99, 99});
    CHECK(batch.labels == std::vector<int32_t>{-1, 3, 4, 6, -1, -1});
    CHECK(batch.n_label_tokens() == 3);

    const auto cut = tc::Batcher::make_batch({&a}, 2, 99);
    CHECK(cut.tokens == std::vector<int32_t>{1, 2});
    CHECK(cut.labels == std::vector<int32_t>{-1, 3});
}

TEST_CASE("batcher visits every sample once per epoch and resumes deterministically") {
    std::vector<tc::Sample> samples;
    for (int i = 0; i < 23; ++i) {
        tc::Sample s;
        s.tokens.assign(2 + i % 7, i);
        s.mask.assign(s.tokens.size(), 1);
        samples.push_back(s);
    }
    tc::Batcher bt(samples, 4, 64, 1, true, 0);
    CHECK(bt.n_batches() == 6);
    std::multiset<int32_t> seen;
    for (int i = 0; i < 6; ++i) {
        const auto b = bt.next();
        for (int64_t r = 0; r < b.n_seqs; ++r) seen.insert(b.tokens[r * b.n_tokens]);
    }
    CHECK(seen.size() == 23);
    CHECK(std::set<int32_t>(seen.begin(), seen.end()).size() == 23);
    CHECK(bt.epoch() == 0);

    bt.next();
    CHECK(bt.epoch() == 1);
    const auto b2 = bt.next();
    tc::Batcher other(samples, 4, 64, 1, true, 0);
    other.set_state(1, 1);
    const auto b3 = other.next();
    CHECK(b2.tokens == b3.tokens);
    CHECK(b2.labels == b3.labels);
}

}  // TEST_SUITE
