#pragma once

#include "traincpp/common.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace tc {

// one tokenized training example; mask[i] != 0 when token i is a prediction target
struct Sample {
    std::vector<int32_t> tokens;
    std::vector<uint8_t> mask;
};

// a micro-batch, row-major [n_seqs][n_tokens]
// labels[i] is the token to predict at position i, or -1 when position i has no loss
struct Batch {
    int64_t              n_seqs   = 0;
    int64_t              n_tokens = 0;
    std::vector<int32_t> tokens;
    std::vector<int32_t> labels;

    int64_t n_label_tokens() const;
};

// a function call made by an assistant turn
struct ToolCall {
    std::string id;         // optional
    std::string name;
    std::string arguments;  // JSON object text
};

// the new fields have default initializers so that {role, content, reasoning_content} initializers stay valid
struct ChatMessage {
    std::string           role;                 // system | user | assistant | tool
    std::string           content;
    std::string           reasoning_content;    // optional thinking text of an assistant turn
    std::vector<ToolCall> tool_calls   = {};    // function calls of an assistant turn
    std::string           tool_call_id = {};    // the call a tool message answers
    std::string           name         = {};    // optional name of the tool (tool messages) or of the speaker
    bool                  train        = true;  // assistant turns only: false keeps the turn as context, without loss
};

// a function the model can call, rendered into the prompt by the chat template
struct ChatTool {
    std::string name;
    std::string description;
    std::string parameters = "{}";  // JSON schema text
};

// how a conversation becomes training samples
enum class ChatContext {
    // every trained assistant turn is a target in the context it has at inference, when the model generates it;
    // a conversation is split into several samples where the template renders earlier turns differently once later
    // turns follow (Qwen3.5 drops the reasoning of turns before the last user message)
    Exact,
    // one rendering of the whole conversation, every trained assistant turn is a target as rendered there
    Single,
};

ChatContext  parse_chat_context(const std::string & s);
const char * chat_context_name(ChatContext c);

namespace detail { struct TokenizerImpl; }

// tokenizer and chat template of a GGUF model (vocabulary-only load through libllama)
class Tokenizer {
  public:
    static std::unique_ptr<Tokenizer> load(const std::string & gguf_path);
    ~Tokenizer();

    std::vector<int32_t> tokenize(const std::string & text, bool parse_special) const;
    std::string          detokenize(const std::vector<int32_t> & tokens) const;

    int32_t eos() const;
    int32_t n_vocab() const;

    // source of the chat template, empty when the model has none
    std::string chat_template() const;

    // renders the whole conversation with the model's chat template (as llama-server does) and marks the tokens of
    // every trained assistant turn (including its closing end-of-turn token) as targets
    Sample apply_chat(const std::vector<ChatMessage> & messages, const std::vector<ChatTool> & tools = {}) const;

    // the training samples of a conversation, empty when it has no trained assistant turn
    std::vector<Sample> chat_samples(const std::vector<ChatMessage> & messages, const std::vector<ChatTool> & tools,
                                     ChatContext context) const;

  private:
    explicit Tokenizer(std::unique_ptr<detail::TokenizerImpl> impl);
    std::unique_ptr<detail::TokenizerImpl> impl_;
};

enum class DataFormat {
    Auto,              // detected from the first line
    Text,              // {"text": ...}, loss on every token
    PromptCompletion,  // {"prompt": ..., "completion": ...}, loss on the completion
    Chat,              // {"messages": [...], "tools": [...]}, loss on assistant turns (including tool calls)
};

DataFormat  parse_data_format(const std::string & s);
const char * data_format_name(DataFormat f);

struct DatasetOptions {
    DataFormat  format       = DataFormat::Auto;
    int64_t     max_tokens   = 2048;   // samples longer than this are truncated (or dropped)
    bool        drop_long    = false;
    bool        add_eos_text = true;   // append EOS to plain text samples
    ChatContext chat_context = ChatContext::Exact;
    int         n_threads    = 0;      // lines rendered and tokenized in parallel, 0 = all hardware threads
    std::string cache_dir;             // pre-tokenized cache, empty = no cache
};

struct DatasetStats {
    int64_t n_lines   = 0;
    int64_t n_samples = 0;    // one line can give several samples (chat lines with ChatContext::Exact)
    int64_t n_dropped = 0;    // empty, long (with drop_long) or without any target token
    int64_t n_truncated = 0;
    int64_t n_tokens  = 0;
    int64_t n_targets = 0;
    bool    from_cache = false;
};

// the samples of one JSONL line (not truncated, samples without targets included); line_no is used in errors
std::vector<Sample> make_line_samples(const std::string & line, DataFormat format, const Tokenizer & tok,
                                      const DatasetOptions & opts, int64_t line_no = 0);

// the format of a line, detected from its keys
DataFormat detect_line_format(const std::string & line);

std::vector<Sample> load_jsonl_dataset(const std::string & path, const Tokenizer & tok, const DatasetOptions & opts,
                                       DatasetStats * stats = nullptr);

// groups samples into right-padded micro-batches; samples of similar length are batched together
class Batcher {
  public:
    Batcher(const std::vector<Sample> & samples, int64_t micro_batch, int64_t max_tokens, uint64_t seed, bool shuffle,
            int32_t pad_token);

    // next micro-batch, reshuffles at the end of every epoch
    Batch next();

    int64_t epoch() const { return epoch_; }
    int64_t position() const { return pos_; }
    int64_t n_batches() const { return (int64_t) order_.size(); }

    // resume support
    void set_state(int64_t epoch, int64_t pos);

    // builds one batch from the given samples (used by the batcher and by tests)
    static Batch make_batch(const std::vector<const Sample *> & samples, int64_t max_tokens, int32_t pad_token);

  private:
    void build_epoch();

    const std::vector<Sample> &       samples_;
    int64_t                           micro_batch_;
    int64_t                           max_tokens_;
    uint64_t                          seed_;
    bool                              shuffle_;
    int32_t                           pad_token_;
    int64_t                           epoch_ = 0;
    int64_t                           pos_   = 0;
    std::vector<std::vector<int64_t>> order_;
};

}  // namespace tc
