# train.cpp architecture

This document describes how the code is organised and how one training step runs. `docs/PLAN.md` holds
the design rationale and the milestone plan. `docs/USAGE.md` covers the CLI and the library API.

## Layout

```
include/traincpp/      public API: model.h, lora.h, data.h, trainer.h, common.h (traincpp.h includes all)
src/
  core/                Backend (Metal or CPU plus the CPU fallback, ggml scheduler), logging, hashing
  gguf/                ModelFile: opens and validates the GGUF, mmaps the tensor data, binds it to the backend
  arch/                architecture interface (arch.h), registry, qwen35.cpp (the only v1 architecture)
  lora/                target selection, LoRA parameters, adapter GGUF read/write
  train/               Trainer (checkpointed forward/backward, LM head, AdamW), graph helpers, audit,
                       memory estimate
  data/                Tokenizer (libllama vocab + chat template), JSONL datasets and cache, Batcher
  model.cpp            BaseModel
tools/
  traincpp/            the CLI
  tiny-model/          make-tiny-model and the traincpp-tiny library used by the tests
tests/                 doctest suites, one ctest entry each, plus the CLI test (cli_test.cmake)
third_party/
  llama.cpp/           submodule: ggml with our patches, libllama (vocabulary and chat templates only)
  doctest/             test framework (single header)
```

## Components

**BaseModel** (`model.cpp`, `gguf/model_file.cpp`)
- Checks `general.architecture` against the registry and rejects adapters, MoE files and files with
  missing tensors, naming the reason.
- Memory-maps the tensor data. On Metal the mapping is wrapped as a backend buffer without a copy. The
  weights keep their GGUF type for the whole run.
- Verifies at load time that the backend can multiply every targetable weight type.

**Architecture** (`arch/arch.h`, `arch/qwen35.cpp`)
- An architecture reads its hyperparameters, binds its tensors and builds forward graphs:
  `embed`, `layer(l, x)`, `final_norm`, `output`. It never writes backward code: gradients come from
  ggml's autodiff.
- For chunked sequences, `BuildCtx` carries the chunk's first position (`pos0`) and the layer's carried state.
  `carry_specs(il)` declares what a layer carries between chunks. `Append` state has a value per token
  (attention keys and values); a chunk reads those of all earlier tokens. `Replace` state has a fixed size (the
  DeltaNet recurrent state and convolution window); a chunk reads the state left by the previous one. The
  architecture only builds graphs with these inputs and outputs. The trainer owns the buffers and gradients.
- `BuildCtx::mm(w, x)` multiplies by a base weight and adds the LoRA term `s * B (A x)` when `w` has an
  adapter. `BuildCtx::mm_f32` marks matmuls between activations (attention) and the LoRA products as
  F32-precision, so Metal does not stage them in half precision. Base weight matmuls use the fast kernels.
- Qwen3.5 specifics handled in `qwen35.cpp`:
  - the layer pattern: three Gated DeltaNet layers, then one gated attention layer (from
    `full_attention_interval` or the `attention.recurrent_layers` array)
  - the MTP block, which is counted in `block_count`, is ignored
  - fused and unfused projections (`attn_qkv_gate`, `ssm_beta_alpha`)
  - partial interleaved M-RoPE (sections `[11, 11, 10, 0]`)
  - the L2-normalised q/k and the causal conv of the DeltaNet layers
  - tied or untied output
  - chunked sequences: RoPE positions and the causal mask start at `pos0`. Keys and values are carried in a
    `[head_dim * n_head_kv, n_seqs, T]` layout, so the earlier chunks' keys are a prefix of the cache that is
    concatenated before the chunk's own. A DeltaNet layer starts from the carried state, and its convolution
    reads the previous chunk's last `conv_kernel - 1` inputs instead of zeros

**LoraAdapter** (`lora/lora.cpp`)
- Targets are base tensor names: `all`, short names (`ffn_up`) or globs (`blk.*.attn_*`), minus
  `exclude`.
- For a weight with ne `[n_in, n_out]`: A has ne `[n_in, r]` (Kaiming-uniform init) and B has ne
  `[r, n_out]` (zero init), both F32. This is llama.cpp's `lora_a` / `lora_b` layout, so saving is a plain
  write of `<name>.lora_a` / `<name>.lora_b` with `adapter.lora.alpha`.

**Trainer** (`train/trainer.cpp`)
- One step over `k` micro-batches:
  1. **Forward without gradients.** Embed, then run the decoder layers one graph at a time. The input of
     every layer is kept in a checkpoint buffer (F32 `[n_embd, n_tokens * n_seqs]` per layer).
  2. **Head.** For each chunk of `head_chunk` tokens: final norm, LM head, sparse cross entropy against
     the int32 labels (`-1` = no loss), and the gradient with respect to the last hidden state. The full
     logits matrix is never materialised.
  3. **Backward, layer by layer from the top.** Rebuild the layer graph from its checkpoint (an F32 view
     of the checkpoint buffer marked as a parameter) and use the surrogate loss `sum(y * dy)`, where `dy`
     is the incoming gradient. ggml's `ggml_build_backward_expand` then gives the gradient of the layer
     input and of every LoRA matrix in the layer. LoRA gradients accumulate in place across layers and
     micro-batches. The backward stops at the lowest layer that has a target.
  4. **Optimizer.** Global gradient norm, clipping, `ggml_opt_step_adamw` per parameter with the learning
     rate of the schedule (linear warmup, then cosine, linear or constant).
- The loss is the mean over all target tokens of the step. `evaluate` runs steps 1 and 2 only.
- **Chunked sequences** (`TrainConfig::chunk_len`, for batches longer than one chunk). `SeqState` holds the
  carried state of every layer:
  - the keys and values of all positions and their accumulated gradients
  - the DeltaNet states at every chunk start
  - two alternating gradient buffers per DeltaNet state

  A micro-batch then runs:
  1. A forward pass over the chunks up to the last one with a target. Each chunk reads the state of the
     earlier chunks and stores its own. The last of these chunks keeps its layer inputs.
  2. The chunks in reverse order. Each chunk is recomputed from the stored state (one chunk of checkpoints),
     then runs the head and the layer backward. The layer graph marks the carried inputs as parameters:
     - key/value gradients accumulate in place into the cache gradients of the earlier positions, through
       ggml's gradient accumulators
     - the gradient of the state input is copied for the previous chunk

     The surrogate loss adds `sum(carry_out * carry_grad)`, the gradient that the later chunks sent to the
     state this chunk produced.

  Chunks are processed in reverse and layers top-down, so every incoming gradient is complete when it is
  used. The result equals the whole-sequence gradient. `evaluate` keeps only the live recurrent state.
  Batches of one chunk build the same graphs as before.
- `save_state` / `load_state` store the AdamW moments, the step counter and an extra JSON string (the CLI
  puts the data position and its options there) in a GGUF file.

**Backend** (`core/backend.cpp`)
- Runs graphs through `ggml_backend_sched` with the main backend (Metal or CPU) and the CPU backend.
  On Metal, every op of the training graphs has a Metal kernel, so a step runs without CPU splits.
  `traincpp audit` and the `ops` test suite check this.

**Data** (`data/`)
- `Tokenizer` loads the GGUF vocabulary through libllama (vocab only), so tokenization matches inference.
- Chat samples are rendered with the GGUF chat template through llama.cpp's `common_chat_templates_apply`,
  the function llama-server uses, with the messages (including tool calls, tool call ids and reasoning)
  and the tool definitions mapped to llama.cpp's structs. The loader parses JSON with key order kept,
  as llama-server does, since argument and schema key order shows in the rendering.
- Assistant spans are found in the rendered tokens. A span starts after `<|im_start|>assistant\n` and
  runs through the closing `<|im_end|>`. The k-th span belongs to the k-th assistant message (a template
  that renders a different number of assistant turns is an error), and the spans of trained messages
  (`"weight"` not 0) are targets. Message text is tokenized without parsing control tokens, so
  `<|im_end|>` typed by a user stays plain text. Templates without ChatML tokens are rejected for chat
  data.
- `ChatContext::Exact` places every trained turn in the context it has at inference. Going backwards
  from the last trained turn, each trained turn `i` renders messages `[0, i]`. It joins the current
  sample when that rendering tokenizes as a prefix of the sample's rendering (equal template parts, then
  equal tokens of the last part up to its last `<|im_end|>`); otherwise it starts a new sample. With
  Qwen3.5, which drops the reasoning of turns before the last user message, this splits a conversation
  at user messages and keeps a tool loop in one sample. `ChatContext::Single` renders the conversation
  once.
- `load_jsonl_dataset` handles the text, prompt-completion and chat formats, truncation or dropping, and
  a binary cache keyed by the file contents, the options and a tokenizer fingerprint (which includes the
  chat template source). Lines are rendered and tokenized on a thread pool; results keep the file order
  and the first error in file order is reported.
- `Batcher` sorts samples by length within windows of `64 * micro_batch`, shuffles the resulting batches
  every epoch with a seed derived from the epoch, pads on the right and shifts labels by one token. Its
  `(epoch, position)` state makes resumed runs see the same data.

## ggml patch set

The patches live in `third_party/llama.cpp` (to be carried as commits on a fork). Files:

| File | Change |
|---|---|
| `ggml/include/ggml.h`, `ggml/src/ggml.c` | new ops `MUL_MAT_T`, `SSM_CONV_BACK`, `GATED_DELTA_NET_BACK`, `CROSS_ENTROPY_LOSS_SPARSE(_BACK)`; backward rules for `SSM_CONV`, `GATED_DELTA_NET` (scalar gate, including the gradients of the initial and the final state, for chunked sequences) and sparse cross entropy; the `MUL_MAT` input gradient uses `MUL_MAT_T` (no F32 copy of a quantized weight); the `VIEW` backward asserts a contiguous source (its gradient was silently wrong otherwise) |
| `ggml/src/ggml-cpu/ops-train.cpp` (new), `ggml-cpu.c`, `ops.h`, `CMakeLists.txt` | CPU kernels of the new ops; `GATED_DELTA_NET_BACK` starts from the gradient of the final state (optional `src[7]`) and can append the gradient of the initial state |
| `ggml/src/ggml-cpu/ops.cpp` | `silu_back` and `sigmoid_back` honour the row strides of dims 1-3 (they read the wrong rows for strided views) |
| `ggml/src/ggml-metal/kernels/train.metal` (new), `ggml-metal-ops-train.inc` (new) | Metal kernels and encoders: `MUL_MAT_T` and `OUT_PROD` (one tiled simdgroup-matrix GEMM that dequantizes every weight type on load), `GATED_DELTA_NET_BACK` (with the state gradients), `RMS_NORM_BACK`, `SOFT_MAX_BACK`, `SIGMOID_BACK`, strided `SILU_BACK`, `REPEAT_BACK`, `SSM_CONV_BACK`, sparse cross entropy and its backward |
| `ggml-metal-device.m`, `ggml-metal-ops.cpp/.h`, `ggml-metal-impl.h`, `ggml-metal.cpp`, Metal `CMakeLists.txt` | `supports_op`, dispatch, kernel arguments, scratch memory for `GATED_DELTA_NET_BACK`, the new kernel library |
| `ggml-metal-ops.cpp` | `ACC` and `SET` (not in place) dispatch enough threadgroups for rows longer than one threadgroup (values past the first 1024 of a row were left unwritten) |
| `ggml/src/ggml-backend.cpp` | `GATED_DELTA_NET_BACK` may allocate scratch memory after its result |

### Gated DeltaNet backward

Per value head and sequence, the recurrence is `P = exp(g) S`, `u = Pᵀk`, `d = β(v − u)`,
`S' = P + k dᵀ`, `o = s S'ᵀ q` with `s = 1/√S_v`. The backward walks the tokens in reverse with the
state gradient `dS`. The formulas are in `ggml-cpu/ops-train.cpp`. The state before each token is needed
and cannot be recovered by inverting a step (`exp(g)` can be tiny). Instead, the kernel re-runs the
forward, keeps the state every `C = 64` tokens, then replays each chunk from its checkpoint.

The Metal kernel uses one threadgroup per (value head, sequence) with `S/8` simdgroups. Each simdgroup
owns 8 rows of the transposed state; each lane holds `S/32` columns of a row, with the rows of `dS` in
registers. Row reductions use `simd_sum`. Column reductions (`dq`, `dk`) and the scalar ones (`dg`, `dβ`)
go through threadgroup memory once per token. The checkpoints live in scratch memory after the op's
result. When value heads outnumber key heads, `dq` and `dk` are written per value head and summed by a
second kernel.

## Tests

`ctest --test-dir build` runs every suite in-process (about 10 seconds on an M-series Mac):

| Suite | What it checks |
|---|---|
| `model` | summaries, quantized mmap, rejection of unsupported files, target patterns, memory estimate and chunk choice |
| `data` | tokenizer, chat masks, tool calls and tool definitions with the real Qwen3.5 template, turn weights, exact chat contexts, formats, truncation, error line numbers, cache, parallel loading, batching, resumable order |
| `forward` | our logits vs libllama on tiny models (CPU and Metal, F32 and quantized, fused and unfused) |
| `grad` | LoRA gradients vs finite differences; checkpointed vs single-graph autodiff; head-chunk and accumulation invariance; quantized vs dequantized base; Metal vs CPU; chunked vs whole sequences (chunks of 1 to 69 tokens, fused tensors, padding, upper-layer targets, quantized, Metal) and finite differences with chunks |
| `train` | overfitting, the AdamW step, the schedule, exact resume, adapter round trip, libllama logits with our adapter, masked loss, chunked evaluation and training |
| `ops` | each training op: CPU vs naive references, Metal vs CPU, the delta net state gradients vs finite differences, and zero unsupported ops on Metal (whole and chunked graphs) |
| `cli` | make a tiny model, train with checkpoints, resume (identical adapter), evaluate (whole and chunked); render and train tool calling data with the Qwen3.5 template (whole and chunked) |

The tiny models are random Qwen3.5 files written by `traincpp-tiny`, with the real head sizes and a
byte-level vocabulary that libllama can load. Set `TRAINCPP_TEST_NO_METAL=1` to run the CPU paths only.
