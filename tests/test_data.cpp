// tokenizer, chat masks, dataset formats and batching

#include "doctest.h"
#include "support.h"

#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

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

std::string read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// a tiny model with the real Qwen3.5 chat template (tools, tool calls, reasoning history)
const std::string & qwen_model() {
    static const std::string path = [] {
        tc::tiny::TinyModelOptions o;
        o.chat_template = read_file(TRAINCPP_QWEN35_TEMPLATE);
        return tct::tiny_model(o);
    }();
    return path;
}

const tc::Tokenizer & qtok() {
    static auto t = tc::Tokenizer::load(qwen_model());
    return *t;
}

// detokenized runs of masked tokens
std::vector<std::string> masked_spans(const tc::Sample & s, const tc::Tokenizer & tk) {
    std::vector<std::string> out;
    std::vector<int32_t> cur;
    for (size_t i = 0; i <= s.tokens.size(); ++i) {
        if (i < s.tokens.size() && s.mask[i]) {
            cur.push_back(s.tokens[i]);
        } else if (!cur.empty()) {
            out.push_back(tk.detokenize(cur));
            cur.clear();
        }
    }
    return out;
}

std::vector<std::string> masked_spans(const tc::Sample & s) {
    return masked_spans(s, tok());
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

TEST_CASE("chat: tool calls are targets, tool definitions and results are context") {
    tc::ChatMessage call{"assistant", "", "the user wants the weather"};
    call.tool_calls = {{"call_1", "get_weather", "{\"city\": \"Paris\", \"days\": 2}"}};
    tc::ChatMessage result{"tool", "72F and clear", ""};
    result.tool_call_id = "call_1";
    result.name = "get_weather";
    const std::vector<tc::ChatMessage> msgs = {
        {"system", "be brief", ""},
        {"user", "weather in paris?", ""},
        call,
        result,
        {"assistant", "It is 72F and clear.", "report it"},
    };
    const std::vector<tc::ChatTool> tools = {{"get_weather", "current weather of a city",
                                              "{\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}"}};
    const auto s = qtok().apply_chat(msgs, tools);
    const auto spans = masked_spans(s, qtok());
    REQUIRE(spans.size() == 2);
    CHECK(spans[0] == "<think>\nthe user wants the weather\n</think>\n\n<tool_call>\n<function=get_weather>\n"
                      "<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n"
                      "</tool_call><|im_end|>");
    CHECK(spans[1] == "<think>\nreport it\n</think>\n\nIt is 72F and clear.<|im_end|>");

    const std::string text = qtok().detokenize(s.tokens);
    CHECK(text.rfind("<|im_start|>system\n# Tools", 0) == 0);
    CHECK(text.find("\"name\": \"get_weather\"") != std::string::npos);
    CHECK(text.find("be brief<|im_end|>") != std::string::npos);
    CHECK(text.find("<|im_start|>user\n<tool_response>\n72F and clear\n</tool_response><|im_end|>") != std::string::npos);

    // arguments given as an object (dumped by the loader) render the same as the string
    auto msgs2 = msgs;
    msgs2[2].tool_calls[0].arguments = "{\"city\":\"Paris\",\"days\":2}";
    const auto s2 = qtok().apply_chat(msgs2, tools);
    CHECK(s2.tokens == s.tokens);
    CHECK(s2.mask == s.mask);

    // without tools there is no tools block
    const auto s3 = qtok().apply_chat(msgs, {});
    CHECK(qtok().detokenize(s3.tokens).rfind("<|im_start|>system\nbe brief<|im_end|>", 0) == 0);
}

TEST_CASE("chat: untrained assistant turns stay context") {
    std::vector<tc::ChatMessage> msgs = {
        {"user", "hi", ""},
        {"assistant", "bad answer", ""},
        {"user", "again", ""},
        {"assistant", "good answer", ""},
    };
    msgs[1].train = false;
    const auto spans = masked_spans(tok().apply_chat(msgs));
    CHECK(spans == std::vector<std::string>{"good answer<|im_end|>"});

    const auto ex = qtok().chat_samples(msgs, {}, tc::ChatContext::Exact);
    REQUIRE(ex.size() == 1);
    CHECK(masked_spans(ex[0], qtok()) == std::vector<std::string>{"<think>\n\n</think>\n\ngood answer<|im_end|>"});

    msgs[3].train = false;
    CHECK(qtok().chat_samples(msgs, {}, tc::ChatContext::Exact).empty());
    CHECK(qtok().chat_samples(msgs, {}, tc::ChatContext::Single).empty());
}

TEST_CASE("chat: exact context trains every turn as it is rendered at inference") {
    const std::vector<tc::ChatMessage> msgs = {
        {"user", "q1", ""},
        {"assistant", "a1", "r1"},
        {"user", "q2", ""},
        {"assistant", "a2", "r2"},
    };

    SUBCASE("the template drops earlier reasoning: one sample per user turn") {
        const auto ex = qtok().chat_samples(msgs, {}, tc::ChatContext::Exact);
        REQUIRE(ex.size() == 2);
        CHECK(masked_spans(ex[0], qtok()) == std::vector<std::string>{"<think>\nr1\n</think>\n\na1<|im_end|>"});
        CHECK(qtok().detokenize(ex[0].tokens) == "<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n<think>\nr1\n"
                                                 "</think>\n\na1<|im_end|>\n");
        CHECK(masked_spans(ex[1], qtok()) == std::vector<std::string>{"<think>\nr2\n</think>\n\na2<|im_end|>"});
        // the first turn is context without its reasoning, as llama-server renders it for the second turn
        CHECK(qtok().detokenize(ex[1].tokens).find("<|im_start|>assistant\na1<|im_end|>") != std::string::npos);
        CHECK(ex[1].tokens == qtok().apply_chat(msgs).tokens);

        const auto single = qtok().chat_samples(msgs, {}, tc::ChatContext::Single);
        REQUIRE(single.size() == 1);
        CHECK(masked_spans(single[0], qtok()) ==
              std::vector<std::string>{"a1<|im_end|>", "<think>\nr2\n</think>\n\na2<|im_end|>"});
    }
    SUBCASE("a tool loop after one user turn is one sample") {
        tc::ChatMessage call{"assistant", "", "look it up"};
        call.tool_calls = {{"", "search", "{\"q\": \"x\"}"}};
        tc::ChatMessage call2{"assistant", "", "again"};
        call2.tool_calls = {{"", "search", "{\"q\": \"y\"}"}};
        const std::vector<tc::ChatMessage> loop = {
            {"user", "find x", ""},
            call,
            {"tool", "nothing", ""},
            call2,
            {"tool", "found", ""},
            {"assistant", "here it is", "done"},
        };
        const auto ex = qtok().chat_samples(loop, {{"search", "", "{}"}}, tc::ChatContext::Exact);
        REQUIRE(ex.size() == 1);
        const auto spans = masked_spans(ex[0], qtok());
        REQUIRE(spans.size() == 3);
        CHECK(spans[0].find("<parameter=q>\nx\n</parameter>") != std::string::npos);
        CHECK(spans[1].find("<parameter=q>\ny\n</parameter>") != std::string::npos);
        CHECK(spans[2] == "<think>\ndone\n</think>\n\nhere it is<|im_end|>");
        for (const auto & sp : spans) {
            CHECK(sp.find("found") == std::string::npos);
        }
    }
    SUBCASE("a template that keeps the history gives one sample") {
        const auto ex = tok().chat_samples(msgs, {}, tc::ChatContext::Exact);
        REQUIRE(ex.size() == 1);
        const auto single = tok().apply_chat(msgs);
        CHECK(ex[0].tokens == single.tokens);
        CHECK(ex[0].mask == single.mask);
    }
}

TEST_CASE("chat: a template that drops assistant turns is an error") {
    tc::tiny::TinyModelOptions o;
    o.chat_template = "{%- for message in messages %}{%- if message['role'] != 'assistant' %}"
                      "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
                      "{%- endif %}{%- endfor %}";
    const auto t = tc::Tokenizer::load(tct::tiny_model(o));
    CHECK_THROWS_WITH_AS(t->apply_chat({{"user", "hi", ""}, {"assistant", "yo", ""}}),
                         doctest::Contains("0 assistant turns for 1 assistant messages"), tc::Error);
}

TEST_CASE("chat datasets with tools") {
    tc::DatasetOptions o;
    o.cache_dir = "";
    const std::string tools = R"("tools": [{"type": "function", "function": {"name": "get_weather", "description": "d",)"
                              R"( "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}])";
    const std::string line1 =
        R"({"messages": [{"role": "user", "content": "weather in paris?"},)"
        R"( {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",)"
        R"( "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},)"
        R"( {"role": "tool", "tool_call_id": "c1", "content": "sunny"},)"
        R"( {"role": "assistant", "content": "It is sunny."}], )" + tools + "}";
    const std::string line2 =
        R"({"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1", "weight": 0},)"
        R"( {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2", "reasoning_content": "r2"},)"
        R"( {"role": "user", "content": "q3"}, {"role": "assistant", "content": "a3", "weight": 1}]})";

    SUBCASE("loading") {
        const auto p = write_file("tools.jsonl", line1 + "\n" + line2 + "\n");
        tc::DatasetStats st;
        const auto d = tc::load_jsonl_dataset(p, qtok(), o, &st);
        CHECK(st.n_lines == 2);
        REQUIRE(st.n_samples == 3);  // line 2 gives one sample per trained user turn
        REQUIRE(d.size() == 3);
        const auto s0 = masked_spans(d[0], qtok());
        REQUIRE(s0.size() == 2);
        CHECK(s0[0] == "<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
                       "</parameter>\n</function>\n</tool_call><|im_end|>");
        CHECK(s0[1] == "<think>\n\n</think>\n\nIt is sunny.<|im_end|>");
        CHECK(qtok().detokenize(d[0].tokens).find("\"name\": \"get_weather\"") != std::string::npos);
        CHECK(masked_spans(d[1], qtok()) == std::vector<std::string>{"<think>\nr2\n</think>\n\na2<|im_end|>"});
        CHECK(masked_spans(d[2], qtok()) == std::vector<std::string>{"<think>\n\n</think>\n\na3<|im_end|>"});

        o.chat_context = tc::ChatContext::Single;
        const auto d2 = tc::load_jsonl_dataset(p, qtok(), o, &st);
        CHECK(st.n_samples == 2);
        CHECK(masked_spans(d2[1], qtok()) == std::vector<std::string>{"a2<|im_end|>", "<think>\n\n</think>\n\na3<|im_end|>"});
    }
    SUBCASE("key order of schemas and arguments is kept") {
        const std::string line =
            R"({"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "tool_calls": [{"type": "function",)"
            R"( "function": {"name": "f", "arguments": {"zeta": 1, "alpha": 2}}}]}], "tools": [{"type": "function",)"
            R"( "function": {"name": "f", "parameters": {"type": "object", "properties": {"zeta": {}, "alpha": {}}}}}]})";
        const auto d = tc::make_line_samples(line, tc::DataFormat::Chat, qtok(), o, 1);
        REQUIRE(d.size() == 1);
        const std::string text = qtok().detokenize(d[0].tokens);
        CHECK(text.find(R"("parameters": {"type": "object", "properties": {"zeta": {}, "alpha": {}}})") != std::string::npos);
        CHECK(text.find("<parameter=zeta>\n1\n</parameter>\n<parameter=alpha>\n2\n</parameter>") != std::string::npos);
    }
    SUBCASE("string arguments render like object arguments") {
        std::string line = line1;
        const std::string obj = R"("arguments": {"city": "Paris"})";
        line.replace(line.find(obj), obj.size(), R"("arguments": "{\"city\": \"Paris\"}")");
        const auto a = tc::make_line_samples(line1, tc::DataFormat::Auto, qtok(), o);
        const auto b = tc::make_line_samples(line, tc::DataFormat::Auto, qtok(), o);
        REQUIRE(a.size() == 1);
        REQUIRE(b.size() == 1);
        CHECK(a[0].tokens == b[0].tokens);
        CHECK(a[0].mask == b[0].mask);
    }
    SUBCASE("errors name the line and the problem") {
        auto expect_error = [&](const std::string & line, const std::string & what) {
            const auto p = write_file("bad-tools.jsonl", line1 + "\n" + line + "\n");
            try {
                tc::load_jsonl_dataset(p, qtok(), o);
                FAIL("expected an error for " << line);
            } catch (const tc::Error & e) {
                const std::string msg = e.what();
                CHECK_MESSAGE(msg.find("line 2: ") != std::string::npos, msg);
                CHECK_MESSAGE(msg.find(what) != std::string::npos, msg);
            }
        };
        const std::string u = R"({"role": "user", "content": "hi"})";
        expect_error(R"({"messages": [)" + u + R"(, {"role": "assistant", "tool_calls": [{"type": "function", )"
                         R"("function": {"name": "f", "arguments": "{oops"}}]}]})",
                     "tool call 1 arguments is not valid JSON");
        expect_error(R"({"messages": [)" + u + R"(, {"role": "assistant", "tool_calls": [{"type": "function", )"
                         R"("function": {"name": "f", "arguments": "[1]"}}]}]})",
                     "must be a JSON object");
        expect_error(R"({"messages": [)" + u + R"(, {"role": "assistant", "tool_calls": [{"function": {}}]}]})",
                     "has no function name");
        expect_error(R"({"messages": [{"role": "user", "content": "hi", "tool_calls": [{"function": {"name": "f"}}]}]})",
                     "only assistant messages can have tool calls");
        expect_error(R"({"messages": [{"role": "user", "content": "hi", "weight": 0}]})",
                     "'weight' is only allowed on assistant messages");
        expect_error(R"({"messages": [)" + u + R"(, {"role": "assistant", "content": "x", "weight": 0.5}]})",
                     "'weight' must be 0 or 1");
        expect_error(R"({"messages": [)" + u + R"(], "tools": {"name": "f"}})", "'tools' must be an array");
        expect_error(R"({"messages": [)" + u + R"(], "tools": [{"type": "function", "function": {"name": "f", )"
                         R"("parameters": "x"}}]})",
                     "'parameters' must be a JSON schema object");
        // the Qwen3.5 template needs a user message
        expect_error(R"({"messages": [{"role": "assistant", "content": "x"}]})", "chat template: ");
    }
}

TEST_CASE("parallel loading keeps the file order and reports the first error") {
    std::string content;
    for (int i = 0; i < 40; ++i) {
        content += R"({"messages": [{"role": "user", "content": "q)" + std::to_string(i) +
                   R"("}, {"role": "assistant", "content": "a)" + std::to_string(i) + R"(", "reasoning_content": "r"},)"
                   R"( {"role": "user", "content": "more"}, {"role": "assistant", "content": ")" +
                   std::string((size_t) i % 7 + 1, 'x') + "\"}]}\n";
    }
    const auto p = write_file("par.jsonl", content);
    tc::DatasetOptions o;
    o.cache_dir = "";
    o.n_threads = 1;
    tc::DatasetStats s1, s4;
    const auto a = tc::load_jsonl_dataset(p, qtok(), o, &s1);
    o.n_threads = 4;
    const auto b = tc::load_jsonl_dataset(p, qtok(), o, &s4);
    CHECK(a.size() == 80);
    REQUIRE(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].tokens == b[i].tokens);
        CHECK(a[i].mask == b[i].mask);
    }
    CHECK(s1.n_tokens == s4.n_tokens);
    CHECK(s1.n_targets == s4.n_targets);

    std::string bad;
    for (int i = 1; i <= 30; ++i) {
        bad += i == 5 || i == 20 ? R"({"messages": [{"role": "user", "content": "x", "weight": 0}]})" "\n"
                                 : R"({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]})" "\n";
    }
    const auto q = write_file("par-bad.jsonl", bad);
    for (int t : {1, 4}) {
        o.n_threads = t;
        CHECK_THROWS_WITH_AS(tc::load_jsonl_dataset(q, qtok(), o), doctest::Contains("line 5: "), tc::Error);
    }
}

TEST_CASE("chat context is part of the cache key") {
    tc::DatasetOptions o;
    o.cache_dir = tct::temp_dir() + "/cache-ctx";
    const auto p = write_file("ctx.jsonl", R"({"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", )"
                                           R"("content": "a1"}, {"role": "user", "content": "q2"}, {"role": )"
                                           R"("assistant", "content": "a2"}]})" "\n");
    tc::DatasetStats a, b, c;
    tc::load_jsonl_dataset(p, qtok(), o, &a);
    o.chat_context = tc::ChatContext::Single;
    tc::load_jsonl_dataset(p, qtok(), o, &b);
    tc::load_jsonl_dataset(p, qtok(), o, &c);
    CHECK(a.n_samples == 2);
    CHECK_FALSE(b.from_cache);
    CHECK(b.n_samples == 1);
    CHECK(c.from_cache);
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
