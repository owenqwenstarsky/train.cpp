#include "traincpp/trainer.h"

#include "model_impl.h"

#include <algorithm>

namespace tc {

MemoryEstimate estimate_memory(const BaseModel & model, const LoraConfig & lora, int64_t micro_batch, int64_t seq_len,
                               int64_t head_chunk, int64_t chunk_len) {
    const auto & s = model.summary();
    const auto & arch = *model.impl().arch;
    MemoryEstimate e;
    e.weights = s.weights_bytes;

    int64_t n_lora = 0;
    for (const auto & name : resolve_lora_targets(model, lora)) {
        const ggml_tensor * t = model.impl().file->require(name);
        n_lora += (t->ne[0] + t->ne[1]) * lora.rank;
    }
    // parameters, gradients, two AdamW moments
    e.lora = (size_t) n_lora * sizeof(float) * 4;

    const int64_t chunk    = chunk_len > 0 && chunk_len < seq_len ? chunk_len : seq_len;
    const int64_t n_chunks = (seq_len + chunk - 1) / chunk;
    const int64_t N = micro_batch * chunk;
    // layer inputs of one chunk plus two gradient buffers
    e.checkpoints = (size_t) (s.n_layer + 3) * s.n_embd * N * sizeof(float);
    // the last chunk attends to all earlier positions
    e.layer_work  = arch.layer_work_bytes(chunk, (n_chunks - 1) * chunk, micro_batch);
    // logits, their gradient and the softmax temporaries of one chunk
    e.head_work = (size_t) s.n_vocab * std::min(head_chunk, N) * sizeof(float) * 3;

    if (n_chunks > 1) {
        // see SeqState: per-token values of the earlier chunks and their gradients, states at every chunk start plus
        // two gradient buffers
        const int64_t n_pos = (n_chunks - 1) * chunk;
        for (int64_t l = 0; l < s.n_layer; ++l) {
            for (const auto & spec : arch.carry_specs((int) l)) {
                const int64_t per_seq = spec.kind == detail::CarryKind::Append ? 2 * n_pos : (n_chunks - 1) + 2;
                e.carried += (size_t) spec.n * micro_batch * per_seq * sizeof(float);
            }
        }
    }
    return e;
}

int64_t choose_chunk_len(const BaseModel & model, const LoraConfig & lora, int64_t micro_batch, int64_t seq_len,
                         int64_t head_chunk, size_t budget) {
    if (estimate_memory(model, lora, micro_batch, seq_len, head_chunk).total() <= budget) {
        return seq_len;
    }
    int64_t c = 64;
    while (c * 2 < seq_len) {
        c *= 2;
    }
    for (; c > 64; c /= 2) {
        if (estimate_memory(model, lora, micro_batch, seq_len, head_chunk, c).total() <= budget) {
            return c;
        }
    }
    return std::min<int64_t>(64, seq_len);
}

size_t device_memory(const BaseModel & model) {
    size_t free = 0;
    size_t total = 0;
    ggml_backend_dev_memory(model.impl().backend->main_dev(), &free, &total);
    return total;
}

}  // namespace tc
