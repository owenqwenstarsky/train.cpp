#include "traincpp/data.h"

#include "core/log.h"
#include "core/util.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace tc {

using json = nlohmann::json;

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

Sample make_sample(const json & j, DataFormat fmt, const Tokenizer & tok, const DatasetOptions & opts, int64_t line) {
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
            if (!j.contains("messages") || !j["messages"].is_array()) {
                throw Error("line " + std::to_string(line) + ": 'messages' must be an array");
            }
            std::vector<ChatMessage> msgs;
            for (const auto & m : j["messages"]) {
                ChatMessage cm;
                cm.role = m.value("role", "");
                if (cm.role.empty()) {
                    throw Error("line " + std::to_string(line) + ": message without role");
                }
                cm.content = content_text(m.contains("content") ? m["content"] : json(), line);
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    cm.reasoning_content = m["reasoning_content"].get<std::string>();
                }
                msgs.push_back(std::move(cm));
            }
            s = tok.apply_chat(msgs);
        } break;
        case DataFormat::Auto:
            break;
    }
    return s;
}

// binary cache: magic, version, count, then per sample: n, tokens[n], mask[n]
constexpr uint32_t CACHE_MAGIC   = 0x54435344;  // "DSCT"
constexpr uint32_t CACHE_VERSION = 1;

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
    return fp;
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
                                tokenizer_fingerprint(tok);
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

    DatasetStats st;
    std::vector<Sample> samples;
    DataFormat fmt = opts.format;

    std::istringstream lines(content);
    std::string line;
    int64_t line_no = 0;
    while (std::getline(lines, line)) {
        ++line_no;
        if (detail::trim(line).empty()) {
            continue;
        }
        st.n_lines++;
        json j;
        try {
            j = json::parse(line);
        } catch (const std::exception & e) {
            throw Error(path + ":" + std::to_string(line_no) + ": invalid JSON: " + e.what());
        }
        if (fmt == DataFormat::Auto) {
            fmt = detect_format(j);
        }
        Sample s;
        try {
            s = make_sample(j, fmt, tok, opts, line_no);
        } catch (const Error & e) {
            throw Error(path + ": " + e.what());
        }

        if ((int64_t) s.tokens.size() > opts.max_tokens) {
            if (opts.drop_long) {
                st.n_dropped++;
                continue;
            }
            s.tokens.resize(opts.max_tokens);
            s.mask.resize(opts.max_tokens);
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
        samples.push_back(std::move(s));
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
