#include "traincpp/data.h"

#include "core/log.h"

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "chat.h"
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#include "llama.h"

#include <algorithm>
#include <mutex>

namespace tc {

namespace detail {

struct TokenizerImpl {
    llama_model *             model = nullptr;
    const llama_vocab *       vocab = nullptr;
    common_chat_templates_ptr tmpls;
    int32_t                   im_start = -1;
    int32_t                   im_end   = -1;
    std::vector<int32_t>      assistant_header;  // tokens of "assistant\n"

    ~TokenizerImpl() {
        tmpls.reset();
        if (model) {
            llama_model_free(model);
        }
    }

    std::vector<int32_t> tokenize(const std::string & text, bool parse_special) const {
        if (text.empty()) {
            return {};
        }
        int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, false, parse_special);
        if (n == INT32_MIN) {
            throw Error("text too long to tokenize");
        }
        n = n < 0 ? -n : n;
        std::vector<int32_t> out(n);
        const int32_t m = llama_tokenize(vocab, text.data(), (int32_t) text.size(), out.data(), n, false, parse_special);
        if (m < 0) {
            throw Error("tokenization failed");
        }
        out.resize(m);
        return out;
    }

    int32_t single_token(const std::string & text) const {
        const auto t = tokenize(text, true);
        return t.size() == 1 ? t[0] : -1;
    }
};

}  // namespace detail

Tokenizer::Tokenizer(std::unique_ptr<detail::TokenizerImpl> impl) : impl_(std::move(impl)) {}
Tokenizer::~Tokenizer() = default;

std::unique_ptr<Tokenizer> Tokenizer::load(const std::string & gguf_path) {
    static std::once_flag once;
    std::call_once(once, [] { llama_backend_init(); });

    auto impl = std::make_unique<detail::TokenizerImpl>();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    impl->model = llama_model_load_from_file(gguf_path.c_str(), mp);
    if (!impl->model) {
        throw Error("failed to load the vocabulary of '" + gguf_path + "'");
    }
    impl->vocab = llama_model_get_vocab(impl->model);

    try {
        impl->tmpls = common_chat_templates_init(impl->model, "");
    } catch (const std::exception & e) {
        TC_LOG_WARN("chat template of '%s' could not be loaded: %s", gguf_path.c_str(), e.what());
    }

    impl->im_start = impl->single_token("<|im_start|>");
    impl->im_end   = impl->single_token("<|im_end|>");
    impl->assistant_header = impl->tokenize("assistant\n", false);

    return std::unique_ptr<Tokenizer>(new Tokenizer(std::move(impl)));
}

std::vector<int32_t> Tokenizer::tokenize(const std::string & text, bool parse_special) const {
    return impl_->tokenize(text, parse_special);
}

std::string Tokenizer::detokenize(const std::vector<int32_t> & tokens) const {
    std::string out(tokens.size() * 8 + 16, '\0');
    int32_t n = llama_detokenize(impl_->vocab, tokens.data(), (int32_t) tokens.size(), out.data(), (int32_t) out.size(),
                                 false, true);
    if (n < 0) {
        out.resize(-n);
        n = llama_detokenize(impl_->vocab, tokens.data(), (int32_t) tokens.size(), out.data(), (int32_t) out.size(), false,
                             true);
    }
    out.resize(std::max(0, n));
    return out;
}

int32_t Tokenizer::eos() const {
    return llama_vocab_eos(impl_->vocab);
}

int32_t Tokenizer::n_vocab() const {
    return llama_vocab_n_tokens(impl_->vocab);
}

std::string Tokenizer::chat_template() const {
    return impl_->tmpls ? common_chat_templates_source(impl_->tmpls.get()) : std::string();
}

namespace {

using Prompt = common_chat_prompt;

common_chat_msg to_common(const ChatMessage & m) {
    common_chat_msg msg;
    msg.role              = m.role;
    msg.content           = m.content;
    msg.reasoning_content = m.reasoning_content;
    msg.tool_name         = m.name;
    msg.tool_call_id      = m.tool_call_id;
    for (const auto & c : m.tool_calls) {
        msg.tool_calls.push_back({c.name, c.arguments, c.id});
    }
    return msg;
}

}  // namespace

namespace detail {

// renders messages [0, n) with the chat template, the same way llama-server renders a conversation
static Prompt render_chat(const TokenizerImpl & I, const std::vector<ChatMessage> & messages, size_t n,
                          const std::vector<ChatTool> & tools) {
    if (!I.tmpls) {
        throw Error("the model has no usable chat template");
    }
    if (I.im_start < 0 || I.im_end < 0) {
        throw Error("chat datasets need a ChatML template (<|im_start|> / <|im_end|> tokens)");
    }
    common_chat_templates_inputs in;
    in.add_generation_prompt = false;
    in.use_jinja = true;
    for (size_t i = 0; i < n; ++i) {
        in.messages.push_back(to_common(messages[i]));
    }
    for (const auto & t : tools) {
        common_chat_tool ct;
        ct.name        = t.name;
        ct.description = t.description;
        ct.parameters  = t.parameters.empty() ? "{}" : t.parameters;
        in.tools.push_back(std::move(ct));
    }
    try {
        return common_chat_templates_apply(I.tmpls.get(), in).prompt;
    } catch (const Error &) {
        throw;
    } catch (const std::exception & e) {
        throw Error(std::string("chat template: ") + e.what());
    }
}

static std::vector<int32_t> tokenize_part(const TokenizerImpl & I, const common_chat_prompt_part & part) {
    // special tokens in user-provided text are not parsed
    return I.tokenize(part.text, !part.is_input);
}

// [begin, end) token ranges of the assistant turns: the tokens after "<|im_start|>assistant\n" up to and including
// the closing <|im_end|> (or the end of the sequence)
static std::vector<std::pair<size_t, size_t>> assistant_spans(const TokenizerImpl & I, const std::vector<int32_t> & t) {
    std::vector<std::pair<size_t, size_t>> out;
    const auto & hdr = I.assistant_header;
    for (size_t i = 0; i < t.size(); ++i) {
        if (t[i] != I.im_start || i + 1 + hdr.size() > t.size() ||
            !std::equal(hdr.begin(), hdr.end(), t.begin() + (long) (i + 1))) {
            continue;
        }
        const size_t b = i + 1 + hdr.size();
        size_t j = b;
        while (j < t.size() && t[j] != I.im_end) {
            ++j;
        }
        const size_t e = j < t.size() ? j + 1 : j;
        out.emplace_back(b, e);
        i = e == 0 ? 0 : e - 1;
    }
    return out;
}

// tokenizes a rendering of messages [0, n) and marks the assistant turns of the messages in `targets` as targets
static Sample tokenize_chat(const TokenizerImpl & I, const Prompt & prompt, const std::vector<ChatMessage> & messages,
                            size_t n, const std::vector<bool> & targets) {
    Sample s;
    for (const auto & part : prompt.parts) {
        const auto t = tokenize_part(I, part);
        s.tokens.insert(s.tokens.end(), t.begin(), t.end());
    }
    s.mask.assign(s.tokens.size(), 0);

    std::vector<size_t> assistant;  // message index of every assistant message, in order
    for (size_t i = 0; i < n; ++i) {
        if (messages[i].role == "assistant") {
            assistant.push_back(i);
        }
    }
    const auto spans = assistant_spans(I, s.tokens);
    if (spans.size() != assistant.size()) {
        throw Error("the chat template rendered " + std::to_string(spans.size()) + " assistant turns for " +
                    std::to_string(assistant.size()) + " assistant messages, the targets cannot be placed");
    }
    for (size_t k = 0; k < spans.size(); ++k) {
        if (!targets[assistant[k]]) {
            continue;
        }
        std::fill(s.mask.begin() + (long) spans[k].first, s.mask.begin() + (long) spans[k].second, 1);
    }
    return s;
}

// true when the tokens of `prefix` up to its last <|im_end|> are the leading tokens of `full`: then every assistant
// turn of the prefix rendering is tokenized the same way in the full rendering
static bool renders_as_prefix(const TokenizerImpl & I, const Prompt & prefix, const Prompt & full) {
    const auto & p = prefix.parts;
    const auto & f = full.parts;
    if (p.empty() || p.size() > f.size()) {
        return false;
    }
    // parts are tokenized independently, equal parts give equal tokens
    for (size_t k = 0; k + 1 < p.size(); ++k) {
        if (p[k].is_input != f[k].is_input || p[k].text != f[k].text) {
            return false;
        }
    }
    const auto & pl = p.back();
    const auto & fl = f[p.size() - 1];
    if (pl.is_input != fl.is_input || fl.text.compare(0, pl.text.size(), pl.text) != 0) {
        return false;
    }
    // the last part can tokenize differently once more text follows it, compare its tokens up to the last <|im_end|>
    auto tp = tokenize_part(I, pl);
    const auto tf = tokenize_part(I, fl);
    const auto last_end = std::find(tp.rbegin(), tp.rend(), I.im_end);
    if (last_end != tp.rend()) {
        tp.resize((size_t) (tp.rend() - last_end));
    }
    return tp.size() <= tf.size() && std::equal(tp.begin(), tp.end(), tf.begin());
}

}  // namespace detail

Sample Tokenizer::apply_chat(const std::vector<ChatMessage> & messages, const std::vector<ChatTool> & tools) const {
    std::vector<bool> targets(messages.size());
    for (size_t i = 0; i < messages.size(); ++i) {
        targets[i] = messages[i].role == "assistant" && messages[i].train;
    }
    const auto prompt = detail::render_chat(*impl_, messages, messages.size(), tools);
    return detail::tokenize_chat(*impl_, prompt, messages, messages.size(), targets);
}

std::vector<Sample> Tokenizer::chat_samples(const std::vector<ChatMessage> & messages,
                                            const std::vector<ChatTool> & tools, ChatContext context) const {
    std::vector<size_t> trained;  // indices of the trained assistant messages
    for (size_t i = 0; i < messages.size(); ++i) {
        if (messages[i].role == "assistant" && messages[i].train) {
            trained.push_back(i);
        }
    }
    if (trained.empty()) {
        return {};
    }
    if (context == ChatContext::Single) {
        return {apply_chat(messages, tools)};
    }

    // At inference, the turn of message i is generated after the rendering of messages [0, i). Rendering messages
    // [0, i] shows that turn in that context. Going backwards from the last trained turn, a turn joins the current
    // sample when its own rendering is a prefix of the sample's rendering; otherwise it starts a new sample.
    struct Pending {
        size_t            n;  // the sample renders messages [0, n)
        Prompt            prompt;
        std::vector<bool> targets;
    };
    std::vector<Pending> pending;
    for (size_t k = trained.size(); k-- > 0;) {
        const size_t i = trained[k];
        Prompt p = detail::render_chat(*impl_, messages, i + 1, tools);
        if (pending.empty() || !detail::renders_as_prefix(*impl_, p, pending.back().prompt)) {
            pending.push_back({i + 1, std::move(p), std::vector<bool>(messages.size(), false)});
        }
        pending.back().targets[i] = true;
    }
    std::vector<Sample> out;
    for (auto it = pending.rbegin(); it != pending.rend(); ++it) {
        out.push_back(detail::tokenize_chat(*impl_, it->prompt, messages, it->n, it->targets));
    }
    return out;
}

}  // namespace tc
