#include "traincpp/data.h"

#include "core/log.h"
#include "core/util.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

namespace tc {

// ordered: key order of tool schemas and arguments is kept, as llama-server keeps it (it shows in the rendering)
using json = nlohmann::ordered_json;

DataFormat parse_data_format(const std::string & s) {
    if (s == "auto") {
        return DataFormat::Auto;
    }
    if (s == "text") {
        return DataFormat::Text;
    }
    if (s == "prompt-completion" || s == "completion") {
        return DataFormat::PromptCompletion;
    }
    if (s == "chat" || s == "messages") {
        return DataFormat::Chat;
    }
    throw Error("unknown data format '" + s + "' (expected auto, text, prompt-completion or chat)");
}

const char * data_format_name(DataFormat f) {
    switch (f) {
        case DataFormat::Auto:             return "auto";
        case DataFormat::Text:             return "text";
        case DataFormat::PromptCompletion: return "prompt-completion";
        case DataFormat::Chat:             return "chat";
    }
    return "?";
}

ChatContext parse_chat_context(const std::string & s) {
    if (s == "exact") {
        return ChatContext::Exact;
    }
    if (s == "single") {
        return ChatContext::Single;
    }
    throw Error("unknown chat context '" + s + "' (expected exact or single)");
}

const char * chat_context_name(ChatContext c) {
    switch (c) {
        case ChatContext::Exact:  return "exact";
        case ChatContext::Single: return "single";
    }
    return "?";
}

namespace {

DataFormat detect_format(const json & j) {
    if (j.contains("messages")) {
        return DataFormat::Chat;
    }
    if (j.contains("prompt") && j.contains("completion")) {
        return DataFormat::PromptCompletion;
    }
    if (j.contains("text")) {
        return DataFormat::Text;
    }
    throw Error("cannot detect the data format: the first line has none of 'messages', 'prompt'/'completion', 'text'");
}

std::string get_string(const json & j, const char * key, int64_t line) {
    if (!j.contains(key) || !j[key].is_string()) {
        throw Error("line " + std::to_string(line) + ": missing string field '" + key + "'");
    }
    return j[key].get<std::string>();
}

std::string content_text(const json & c, int64_t line) {
    if (c.is_null()) {
        return "";
    }
    if (c.is_string()) {
        return c.get<std::string>();
    }
    if (c.is_array()) {
        std::string out;
        for (const auto & part : c) {
            if (!part.is_object() || part.value("type", "") != "text") {
                throw Error("line " + std::to_string(line) + ": only text content parts are supported");
            }
            out += part.value("text", "");
        }
        return out;
    }
    throw Error("line " + std::to_string(line) + ": invalid message content");
}

std::string where(int64_t line) {
    return line > 0 ? "line " + std::to_string(line) + ": " : "";
}

// a JSON object given as an object or as its text
std::string json_object_text(const json & v, int64_t line, const std::string & what) {
    if (v.is_object()) {
        return v.dump();
    }
    if (v.is_string()) {
        json parsed;
        try {
            parsed = json::parse(v.get<std::string>());
        } catch (const std::exception & e) {
            throw Error(where(line) + what + " is not valid JSON: " + e.what());
        }
        if (!parsed.is_object()) {
            throw Error(where(line) + what + " must be a JSON object");
        }
        return v.get<std::string>();
    }
    throw Error(where(line) + what + " must be a JSON object or a string holding one");
}

std::string optional_string(const json & m, const char * key, int64_t line, const std::string & what) {
    if (!m.contains(key) || m[key].is_null()) {
        return "";
    }
    if (!m[key].is_string()) {
        throw Error(where(line) + what + " '" + key + "' must be a string");
    }
    return m[key].get<std::string>();
}

// OpenAI tool calls: [{"id": ..., "type": "function", "function": {"name": ..., "arguments": {...} or "{...}"}}]
std::vector<ToolCall> parse_tool_calls(const json & v, int64_t line, const std::string & what) {
    if (v.is_null()) {
        return {};
    }
    if (!v.is_array()) {
        throw Error(where(line) + what + " 'tool_calls' must be an array");
    }
    std::vector<ToolCall> out;
    for (size_t k = 0; k < v.size(); ++k) {
        const auto & c = v[k];
        const std::string cw = what + " tool call " + std::to_string(k + 1);
        if (!c.is_object()) {
            throw Error(where(line) + cw + " must be an object");
        }
        if (c.contains("type") && c["type"] != "function") {
            throw Error(where(line) + cw + ": only function tool calls are supported");
        }
        if (!c.contains("function") || !c["function"].is_object()) {
            throw Error(where(line) + cw + " has no 'function' object");
        }
        const auto & f = c["function"];
        ToolCall tc;
        tc.id   = optional_string(c, "id", line, cw);
        tc.name = optional_string(f, "name", line, cw);
        if (tc.name.empty()) {
            throw Error(where(line) + cw + " has no function name");
        }
        tc.arguments = f.contains("arguments") && !f["arguments"].is_null()
                           ? json_object_text(f["arguments"], line, cw + " arguments")
                           : "{}";
        out.push_back(std::move(tc));
    }
    return out;
}

// OpenAI tool definitions: [{"type": "function", "function": {"name": ..., "description": ..., "parameters": {...}}}]
std::vector<ChatTool> parse_tools(const json & v, int64_t line) {
    if (v.is_null()) {
        return {};
    }
    if (!v.is_array()) {
        throw Error(where(line) + "'tools' must be an array");
    }
    std::vector<ChatTool> out;
    for (size_t k = 0; k < v.size(); ++k) {
        const auto & t = v[k];
        const std::string tw = "tool " + std::to_string(k + 1);
        if (!t.is_object()) {
            throw Error(where(line) + tw + " must be an object");
        }
        if (t.contains("type") && t["type"] != "function") {
            throw Error(where(line) + tw + ": only function tools are supported");
        }
        if (!t.contains("function") || !t["function"].is_object()) {
            throw Error(where(line) + tw + " has no 'function' object");
        }
        const auto & f = t["function"];
        ChatTool ct;
        ct.name = optional_string(f, "name", line, tw);
        if (ct.name.empty()) {
            throw Error(where(line) + tw + " has no name");
        }
        ct.description = optional_string(f, "description", line, tw);
        if (f.contains("parameters") && !f["parameters"].is_null()) {
            if (!f["parameters"].is_object()) {
                throw Error(where(line) + tw + " 'parameters' must be a JSON schema object");
            }
            ct.parameters = f["parameters"].dump();
        }
        out.push_back(std::move(ct));
    }
    return out;
}

std::vector<ChatMessage> parse_messages(const json & v, int64_t line) {
    if (!v.is_array()) {
        throw Error(where(line) + "'messages' must be an array");
    }
    std::vector<ChatMessage> msgs;
    for (size_t k = 0; k < v.size(); ++k) {
        const auto & m = v[k];
        const std::string mw = "message " + std::to_string(k + 1);
        if (!m.is_object()) {
            throw Error(where(line) + mw + " must be an object");
        }
        ChatMessage cm;
        cm.role = optional_string(m, "role", line, mw);
        if (cm.role.empty()) {
            throw Error(where(line) + mw + " has no role");
        }
        cm.content           = content_text(m.contains("content") ? m["content"] : json(), line);
        cm.reasoning_content = optional_string(m, "reasoning_content", line, mw);
        cm.tool_call_id      = optional_string(m, "tool_call_id", line, mw);
        cm.name              = optional_string(m, "name", line, mw);
        if (m.contains("tool_calls")) {
            cm.tool_calls = parse_tool_calls(m["tool_calls"], line, mw);
            if (!cm.tool_calls.empty() && cm.role != "assistant") {
                throw Error(where(line) + mw + ": only assistant messages can have tool calls");
            }
        }
        // OpenAI fine-tuning convention: "weight": 0 keeps an assistant turn as context without training on it
        if (m.contains("weight")) {
            const auto & w = m["weight"];
            if (cm.role != "assistant") {
                throw Error(where(line) + mw + ": 'weight' is only allowed on assistant messages");
            }
            if (w.is_boolean()) {
                cm.train = w.get<bool>();
            } else if (w.is_number() && (w == 0 || w == 1)) {
                cm.train = w == 1;
            } else {
                throw Error(where(line) + mw + ": 'weight' must be 0 or 1");
            }
        }
        msgs.push_back(std::move(cm));
    }
    return msgs;
}

std::vector<Sample> make_samples(const json & j, DataFormat fmt, const Tokenizer & tok, const DatasetOptions & opts,
                                 int64_t line) {
    Sample s;
    switch (fmt) {
        case DataFormat::Text: {
            s.tokens = tok.tokenize(get_string(j, "text", line), false);
            if (opts.add_eos_text && tok.eos() >= 0) {
                s.tokens.push_back(tok.eos());
            }
            s.mask.assign(s.tokens.size(), 1);
        } break;
        case DataFormat::PromptCompletion: {
            const auto p = tok.tokenize(get_string(j, "prompt", line), false);
            auto c = tok.tokenize(get_string(j, "completion", line), false);
            if (opts.add_eos_text && tok.eos() >= 0) {
                c.push_back(tok.eos());
            }
            s.tokens = p;
            s.tokens.insert(s.tokens.end(), c.begin(), c.end());
            s.mask.assign(p.size(), 0);
            s.mask.insert(s.mask.end(), c.size(), 1);
        } break;
        case DataFormat::Chat: {
            if (!j.contains("messages")) {
                throw Error(where(line) + "missing 'messages'");
            }
            const auto msgs  = parse_messages(j["messages"], line);
            const auto tools = j.contains("tools") ? parse_tools(j["tools"], line) : std::vector<ChatTool>{};
            try {
                return tok.chat_samples(msgs, tools, opts.chat_context);
            } catch (const Error & e) {
                throw Error(where(line) + e.what());
            }
        }
        case DataFormat::Auto:
            throw Error("make_samples: the format must be resolved");
    }
    return {std::move(s)};
}

// binary cache: magic, version, count, then per sample: n, tokens[n], mask[n]
constexpr uint32_t CACHE_MAGIC   = 0x54435344;  // "DSCT"
constexpr uint32_t CACHE_VERSION = 2;  // 2: tool calls, chat contexts

bool read_cache(const std::string & path, std::vector<Sample> & out, DatasetStats & st) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    uint32_t magic = 0, version = 0;
    uint64_t n = 0;
    bool ok = fread(&magic, 4, 1, f) == 1 && fread(&version, 4, 1, f) == 1 && fread(&n, 8, 1, f) == 1 &&
              magic == CACHE_MAGIC && version == CACHE_VERSION &&
              fread(&st, sizeof(st), 1, f) == 1;
    for (uint64_t i = 0; ok && i < n; ++i) {
        uint64_t len = 0;
        ok = fread(&len, 8, 1, f) == 1 && len < (1ull << 32);
        if (!ok) {
            break;
        }
        Sample s;
        s.tokens.resize(len);
        s.mask.resize(len);
        ok = fread(s.tokens.data(), 4, len, f) == len && fread(s.mask.data(), 1, len, f) == len;
        out.push_back(std::move(s));
    }
    fclose(f);
    if (!ok) {
        out.clear();
    }
    return ok;
}

void write_cache(const std::string & path, const std::vector<Sample> & samples, const DatasetStats & st) {
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) {
        TC_LOG_WARN("cannot write dataset cache '%s'", path.c_str());
        return;
    }
    const uint64_t n = samples.size();
    fwrite(&CACHE_MAGIC, 4, 1, f);
    fwrite(&CACHE_VERSION, 4, 1, f);
    fwrite(&n, 8, 1, f);
    fwrite(&st, sizeof(st), 1, f);
    for (const auto & s : samples) {
        const uint64_t len = s.tokens.size();
        fwrite(&len, 8, 1, f);
        fwrite(s.tokens.data(), 4, len, f);
        fwrite(s.mask.data(), 1, len, f);
    }
    const bool ok = fclose(f) == 0;
    if (ok) {
        std::rename(tmp.c_str(), path.c_str());
    }
}

}  // namespace

// identifies the tokenizer and the chat template for the dataset cache key
static std::string tokenizer_fingerprint(const Tokenizer & tok) {
    std::string fp = std::to_string(tok.n_vocab()) + "|" + std::to_string(tok.eos()) + "|";
    for (int32_t id : tok.tokenize("cache key probe <|im_start|> \xc3\xa9t\xc3\xa9 123\n", true)) {
        fp += std::to_string(id) + ",";
    }
    try {
        const Sample s = tok.apply_chat({{"system", "s", ""}, {"user", "u", ""}, {"assistant", "a", "r"}});
        fp += "|chat:";
        for (size_t i = 0; i < s.tokens.size(); ++i) {
            fp += std::to_string(s.tokens[i]) + (s.mask[i] ? "+," : ",");
        }
    } catch (const Error &) {
        fp += "|no chat";
    }
    // the probe above does not exercise tools, reasoning history or tool calls
    const std::string tmpl = tok.chat_template();
    fp += "|template:" + detail::hex64(detail::fnv1a(tmpl.data(), tmpl.size()));
    return fp;
}

std::vector<Sample> make_line_samples(const std::string & line, DataFormat format, const Tokenizer & tok,
                                      const DatasetOptions & opts, int64_t line_no) {
    json j;
    try {
        j = json::parse(line);
    } catch (const std::exception & e) {
        throw Error(where(line_no) + "invalid JSON: " + e.what());
    }
    return make_samples(j, format == DataFormat::Auto ? detect_format(j) : format, tok, opts, line_no);
}

DataFormat detect_line_format(const std::string & line) {
    json j;
    try {
        j = json::parse(line);
    } catch (const std::exception & e) {
        throw Error(std::string("invalid JSON: ") + e.what());
    }
    return detect_format(j);
}

std::vector<Sample> load_jsonl_dataset(const std::string & path, const Tokenizer & tok, const DatasetOptions & opts,
                                       DatasetStats * stats_out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw Error("cannot open dataset '" + path + "'");
    }
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string content = ss.str();

    std::string cache_path;
    if (!opts.cache_dir.empty()) {
        uint64_t h = detail::fnv1a(content.data(), content.size());
        const std::string key = std::string(data_format_name(opts.format)) + "|" + std::to_string(opts.max_tokens) + "|" +
                                std::to_string(opts.drop_long) + "|" + std::to_string(opts.add_eos_text) + "|" +
                                chat_context_name(opts.chat_context) + "|" + tokenizer_fingerprint(tok);
        h = detail::fnv1a(key.data(), key.size(), h);
        std::filesystem::create_directories(opts.cache_dir);
        cache_path = (std::filesystem::path(opts.cache_dir) / ("dataset-" + detail::hex64(h) + ".bin")).string();

        std::vector<Sample> cached;
        DatasetStats st;
        if (read_cache(cache_path, cached, st)) {
            st.from_cache = true;
            if (stats_out) {
                *stats_out = st;
            }
            return cached;
        }
    }

    struct Line {
        int64_t     no;
        std::string text;
    };
    std::vector<Line> lines;
    {
        std::istringstream in_lines(content);
        std::string line;
        int64_t line_no = 0;
        while (std::getline(in_lines, line)) {
            ++line_no;
            if (!detail::trim(line).empty()) {
                lines.push_back({line_no, std::move(line)});
            }
        }
    }

    DataFormat fmt = opts.format;
    if (fmt == DataFormat::Auto && !lines.empty()) {
        try {
            fmt = detect_format(json::parse(lines[0].text));
        } catch (const json::exception & e) {
            throw Error(path + ":" + std::to_string(lines[0].no) + ": invalid JSON: " + e.what());
        }
    }

    // lines are rendered and tokenized in parallel; results are kept in file order. After an error the workers stop
    // and the lines they skipped are processed in order, so that the first error in the file is reported.
    std::vector<std::vector<Sample>> results(lines.size());
    std::vector<DatasetStats>        line_stats(lines.size());
    std::vector<std::string>         errors(lines.size());
    std::vector<char>                done(lines.size(), 0);
    // truncates or drops the samples of line k (here, so that long untruncated samples are not kept around)
    auto filter = [&](size_t k, std::vector<Sample> line_samples) {
        auto & st = line_stats[k];
        if (line_samples.empty()) {
            st.n_dropped++;  // a conversation without trained assistant turns
        }
        for (auto & s : line_samples) {
            if ((int64_t) s.tokens.size() > opts.max_tokens) {
                if (opts.drop_long) {
                    st.n_dropped++;
                    continue;
                }
                s.tokens.resize(opts.max_tokens);
                s.mask.resize(opts.max_tokens);
                s.tokens.shrink_to_fit();
                s.mask.shrink_to_fit();
                st.n_truncated++;
            }
            int64_t n_targets = 0;
            for (size_t i = 1; i < s.mask.size(); ++i) {
                n_targets += s.mask[i] != 0;
            }
            if (s.tokens.size() < 2 || n_targets == 0) {
                st.n_dropped++;
                continue;
            }
            st.n_samples++;
            st.n_tokens += (int64_t) s.tokens.size();
            st.n_targets += n_targets;
            results[k].push_back(std::move(s));
        }
    };
    auto process = [&](size_t k) {
        const auto & l = lines[k];
        done[k] = 1;
        json j;
        try {
            j = json::parse(l.text);
        } catch (const std::exception & e) {
            errors[k] = path + ":" + std::to_string(l.no) + ": invalid JSON: " + e.what();
            return false;
        }
        try {
            filter(k, make_samples(j, fmt, tok, opts, l.no));
        } catch (const std::exception & e) {
            errors[k] = path + ": " + e.what();
            return false;
        }
        return true;
    };
    std::atomic<size_t> next{0};
    std::atomic<bool>   failed{false};
    auto worker = [&] {
        for (size_t k = next++; k < lines.size() && !failed; k = next++) {
            if (!process(k)) {
                failed = true;
            }
        }
    };
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const size_t n_threads = std::min<size_t>(lines.size(), opts.n_threads > 0 ? (size_t) opts.n_threads : hw);
    if (n_threads <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        for (size_t t = 0; t < n_threads; ++t) {
            pool.emplace_back(worker);
        }
        for (auto & t : pool) {
            t.join();
        }
    }
    for (size_t k = 0; k < lines.size(); ++k) {
        if (!done[k]) {
            process(k);
        }
        if (!errors[k].empty()) {
            throw Error(errors[k]);
        }
    }

    DatasetStats st;
    st.n_lines = (int64_t) lines.size();
    std::vector<Sample> samples;
    for (size_t k = 0; k < lines.size(); ++k) {
        st.n_samples   += line_stats[k].n_samples;
        st.n_dropped   += line_stats[k].n_dropped;
        st.n_truncated += line_stats[k].n_truncated;
        st.n_tokens    += line_stats[k].n_tokens;
        st.n_targets   += line_stats[k].n_targets;
        for (auto & s : results[k]) {
            samples.push_back(std::move(s));
        }
        results[k] = {};
    }
    if (samples.empty()) {
        throw Error("dataset '" + path + "' has no usable samples");
    }
    if (!cache_path.empty()) {
        write_cache(cache_path, samples, st);
    }
    if (stats_out) {
        *stats_out = st;
    }
    return samples;
}

}  // namespace tc
