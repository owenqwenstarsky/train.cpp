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

Sample Tokenizer::apply_chat(const std::vector<ChatMessage> & messages) const {
    const auto & I = *impl_;
    if (!I.tmpls) {
        throw Error("the model has no usable chat template");
    }
    if (I.im_start < 0 || I.im_end < 0) {
        throw Error("chat datasets need a ChatML template (<|im_start|> / <|im_end|> tokens)");
    }

    common_chat_templates_inputs in;
    in.add_generation_prompt = false;
    in.use_jinja = true;
    for (const auto & m : messages) {
        common_chat_msg msg;
        msg.role = m.role;
        msg.content = m.content;
        msg.reasoning_content = m.reasoning_content;
        in.messages.push_back(std::move(msg));
    }
    const common_chat_params params = common_chat_templates_apply(I.tmpls.get(), in);

    Sample s;
    for (const auto & part : params.prompt.parts) {
        // special tokens in user-provided text are not parsed
        const auto t = I.tokenize(part.text, !part.is_input);
        s.tokens.insert(s.tokens.end(), t.begin(), t.end());
    }
    s.mask.assign(s.tokens.size(), 0);

    const auto & hdr = I.assistant_header;
    for (size_t i = 0; i < s.tokens.size(); ++i) {
        if (s.tokens[i] != I.im_start || i + 1 + hdr.size() > s.tokens.size()) {
            continue;
        }
        if (!std::equal(hdr.begin(), hdr.end(), s.tokens.begin() + (long) (i + 1))) {
            continue;
        }
        size_t j = i + 1 + hdr.size();
        for (; j < s.tokens.size(); ++j) {
            s.mask[j] = 1;
            if (s.tokens[j] == I.im_end) {
                break;
            }
        }
        i = j;
    }
    return s;
}

}  // namespace tc
