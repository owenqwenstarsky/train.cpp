#include "traincpp/trainer.h"

#include "model_impl.h"

namespace tc {

MemoryEstimate estimate_memory(const BaseModel & model, const LoraConfig & lora, int64_t micro_batch, int64_t seq_len,
                               int64_t head_chunk) {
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

    const int64_t N = micro_batch * seq_len;
    // layer inputs plus two gradient buffers
    e.checkpoints = (size_t) (s.n_layer + 3) * s.n_embd * N * sizeof(float);
    e.layer_work  = arch.layer_work_bytes(seq_len, micro_batch);
    // logits, their gradient and the softmax temporaries of one chunk
    e.head_work = (size_t) s.n_vocab * std::min(head_chunk, N) * sizeof(float) * 3;
    return e;
}

}  // namespace tc
