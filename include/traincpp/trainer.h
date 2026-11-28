#pragma once

#include "traincpp/common.h"
#include "traincpp/data.h"
#include "traincpp/lora.h"
#include "traincpp/model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tc {

enum class LrSchedule { Constant, Cosine, Linear };

LrSchedule   parse_lr_schedule(const std::string & s);
const char * lr_schedule_name(LrSchedule s);

struct TrainConfig {
    int64_t    max_steps      = 1000;
    double     lr             = 2e-4;
    LrSchedule schedule       = LrSchedule::Cosine;
    int64_t    warmup_steps   = 0;
    double     min_lr_ratio   = 0.0;   // final lr = lr * min_lr_ratio for cosine / linear
    double     beta1          = 0.9;
    double     beta2          = 0.999;
    double     eps            = 1e-8;
    double     weight_decay   = 0.0;
    double     grad_clip      = 1.0;   // global L2 norm, <= 0 disables clipping
    int64_t    head_chunk     = 256;   // tokens per LM head chunk (bounds the [n_vocab, chunk] logits)
    // tokens per chunk of a long sequence, 0 = whole sequences. Longer batches are processed chunk by chunk with the
    // attention keys/values and the recurrent states carried between chunks; loss and gradients are those of the
    // whole sequences, memory is bounded by the chunk instead of the sequence length (see choose_chunk_len)
    int64_t    chunk_len      = 0;
    bool       checkpointing  = true;  // false keeps every activation (only useful for tests)
};

struct StepMetrics {
    int64_t step       = 0;     // optimizer steps done, after this step
    double  loss       = 0.0;   // mean loss per target token over the step
    double  lr         = 0.0;
    double  grad_norm  = 0.0;   // before clipping
    int64_t n_tokens   = 0;     // tokens processed (including padding)
    int64_t n_targets  = 0;
    double  seconds    = 0.0;
};

struct EvalMetrics {
    double  loss      = 0.0;
    int64_t n_targets = 0;
};

namespace detail { struct TrainerImpl; }

class Trainer {
  public:
    Trainer(BaseModel & model, LoraAdapter & adapter, const TrainConfig & config);
    ~Trainer();
    Trainer(const Trainer &) = delete;
    Trainer & operator=(const Trainer &) = delete;

    // one optimizer step; the micro-batches are accumulated, the loss is the mean over all their target tokens
    StepMetrics step(const std::vector<Batch> & micro_batches);

    // mean loss without gradients
    EvalMetrics evaluate(const std::vector<Batch> & batches);

    // loss and gradients of one set of micro-batches, without an optimizer step (tests, gradient checks)
    // returns the mean loss; the gradients are summed into the adapter's gradient buffers, which are zeroed first
    double compute_gradients(const std::vector<Batch> & micro_batches);

    // the current LoRA gradients of a target ("a" or "b"), as F32 in ggml layout
    std::vector<float> gradient(const std::string & target, char which) const;

    int64_t step_count() const;
    double  lr_at(int64_t step) const;

    // optimizer state (AdamW moments, step counter) for resuming
    void save_state(const std::string & path, const std::string & extra_json = "{}") const;
    std::string load_state(const std::string & path);  // returns extra_json

    detail::TrainerImpl & impl() { return *impl_; }

  private:
    std::unique_ptr<detail::TrainerImpl> impl_;
};

// rough peak memory of a training run, in bytes
struct MemoryEstimate {
    size_t weights     = 0;
    size_t lora        = 0;   // parameters + gradients + AdamW moments
    size_t checkpoints = 0;   // layer inputs of one chunk (of the whole sequence without chunking)
    size_t layer_work  = 0;   // one layer forward + backward
    size_t head_work   = 0;   // one LM head chunk forward + backward
    size_t carried     = 0;   // chunked sequences: keys/values, recurrent states at chunk starts, their gradients
    size_t total() const { return weights + lora + checkpoints + layer_work + head_work + carried; }
};

// chunk_len as in TrainConfig: 0 (or >= seq_len) = whole sequences
MemoryEstimate estimate_memory(const BaseModel & model, const LoraConfig & lora, int64_t micro_batch, int64_t seq_len,
                               int64_t head_chunk, int64_t chunk_len = 0);

// the largest chunk length whose estimate fits in budget bytes: seq_len when whole sequences fit, else the largest
// power of two >= 64 below seq_len that fits, else 64 (the estimate then exceeds the budget)
int64_t choose_chunk_len(const BaseModel & model, const LoraConfig & lora, int64_t micro_batch, int64_t seq_len,
                         int64_t head_chunk, size_t budget);

// memory available to the model's backend: Metal's recommended working set, the physical memory for the CPU
size_t device_memory(const BaseModel & model);

// lists the nodes of the training graphs that the model's backend cannot run (they would fall back to the CPU)
struct AuditResult {
    int64_t n_nodes = 0;
    std::vector<std::string> unsupported;  // "op(type) name" per unsupported node, deduplicated
};

// the graphs of whole sequences of n_tokens tokens, plus those of the middle chunk of sequences of 3 * n_tokens tokens
// processed in chunks of n_tokens (carried state in and out)
AuditResult audit_training_graph(BaseModel & model, LoraAdapter & adapter, int64_t n_seqs, int64_t n_tokens);

}  // namespace tc
