# Using train.cpp

train.cpp trains LoRA adapters for a GGUF model without converting the model. The base weights stay
quantized and memory-mapped. Only the adapter matrices are trained. The result is a GGUF LoRA adapter
that llama.cpp loads with `--lora`.

Supported models (v1): Qwen3.5 dense models, GGUF architecture `qwen35`, in any weight type that ggml
can multiply (F32, F16, BF16, Q4_0 ... Q8_0, Q2_K ... Q6_K, IQ*, MXFP4). Mixture-of-experts files
(`qwen35moe`) and other architectures are rejected with a message.

## Building

```sh
git submodule update --init --recursive
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build          # optional, takes about 10 seconds
```

CMake options:

| Option | Default | Meaning |
|---|---|---|
| `TRAINCPP_METAL` | ON on Apple | Metal backend |
| `TRAINCPP_BUILD_TESTS` | ON | `traincpp-tests` and the ctest suites |
| `TRAINCPP_BUILD_TOOLS` | ON | the `traincpp` CLI and `make-tiny-model` |

The build produces `build/bin/traincpp` (the CLI), `build/bin/make-tiny-model` (random test models) and
the static library `libtraincpp`.

## Command line

```
traincpp info  --model M                          # architecture, tensor types, LoRA targets, memory estimate
traincpp audit --model M [--backend metal|cpu]    # which training ops the backend can run
traincpp train --model M --data D --out A [options]
traincpp eval  --model M --data D [--adapter A]
traincpp render --model M --data D [--line N] [--count K]   # samples of the data with their targets marked
```

`traincpp --help` lists every option. The most important ones:

| Option | Default | Meaning |
|---|---|---|
| `--backend` | `metal` when built with Metal | `metal` or `cpu` |
| `--rank`, `--alpha` | 16, 32 | LoRA rank and alpha. The adapter scale is `alpha / rank` |
| `--targets`, `--exclude` | all | comma separated patterns, see below |
| `--seq-len` | 2048 | longer samples are truncated (or dropped with `--drop-long`) |
| `--chunk-len` | auto | tokens per chunk of longer sequences, see [Long sequences](#long-sequences); `0` = whole sequences |
| `--chat-context` | exact | how conversations become samples, see [Chat data](#chat-data) |
| `--micro-batch` | 1 | sequences per forward/backward pass |
| `--grad-accum` | 1 | micro-batches per optimizer step |
| `--lr`, `--schedule`, `--warmup`, `--min-lr-ratio` | 2e-4, cosine, 0, 0 | learning rate schedule |
| `--steps` | 1000 | optimizer steps (the data is repeated as needed) |
| `--weight-decay`, `--grad-clip` | 0, 1 | AdamW weight decay, global gradient norm clip |
| `--head-chunk` | 256 | tokens per LM-head chunk; bounds the `[n_vocab, chunk]` logits buffer |
| `--eval`, `--eval-every` | none, 0 | evaluation data and interval (0 = only at the end) |
| `--save-every`, `--checkpoint-dir` | 0, none | periodic checkpoints |
| `--resume` | none | continue from a checkpoint directory |
| `--adapter-dtype` | f32 | `f32` or `f16` adapter file |
| `--threads` | performance cores | CPU threads; data loading uses all hardware threads unless this is set |

Options can also come from a JSON file given with `--config`. Keys are the option names with `-` or `_`
(`{"seq_len": 1024, "lr": 1e-4}`). Options on the command line take precedence.

### Example

```sh
traincpp info  --model Qwen3.5-2B-Q4_K_M.gguf --seq-len 1024
traincpp audit --model Qwen3.5-2B-Q4_K_M.gguf
traincpp train --model Qwen3.5-2B-Q4_K_M.gguf --data train.jsonl --eval valid.jsonl \
               --out my-adapter.gguf --rank 16 --alpha 32 --seq-len 1024 --micro-batch 2 \
               --grad-accum 4 --lr 2e-4 --warmup 20 --steps 500 \
               --save-every 100 --checkpoint-dir ckpt
llama-cli -m Qwen3.5-2B-Q4_K_M.gguf --lora my-adapter.gguf -p "..."
```

### Outputs

- `--out A.gguf`: the adapter (`general.type = adapter`, `adapter.type = lora`, tensors
  `<base tensor>.lora_a` / `.lora_b`, `adapter.lora.alpha`). It is written at the end and on Ctrl-C.
- `A.metrics.jsonl`: one JSON object per step (`step`, `loss`, `lr`, `grad_norm`, `tokens`, `targets`,
  `tokens_per_s`, `seconds`, `epoch`, `peak_rss`) and one per evaluation (`eval_loss`).
- `<checkpoint-dir>/step-N/`: `adapter.gguf` plus `state.gguf` (AdamW moments, step counter, data
  position and the options of the run). Ctrl-C also writes a checkpoint when `--checkpoint-dir` is set.

`--resume <checkpoint-dir>/step-N` continues a run exactly: the same data order, optimizer state and
learning rate schedule. Pass the same data and options as the original run; LoRA shape mismatches are
rejected.

## LoRA targets

Targets are named by the base tensors in the GGUF. The default (`all`) is every 2-D projection of every
decoder layer:

- Gated DeltaNet layers: `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out` (or the fused
  `attn_qkv_gate` and `ssm_beta_alpha` in files that fuse them)
- full attention layers: `attn_q`, `attn_k`, `attn_v`, `attn_output`
- every layer: `ffn_gate`, `ffn_up`, `ffn_down`

A pattern without `*` or `?` matches the short weight name (`ffn_up`, `attn_qkv`). Patterns with
wildcards match the full tensor name (`blk.*.ffn_*`, `blk.1?.attn_*`). `--exclude` removes matches.
Norms, the token embedding, the LM head and the MTP block are never targets. `traincpp info` prints
the selection.

## Training data

A JSONL file with one sample per line. The format is detected from the first line, or set with
`--format`. All lines must have the same format.

| Format | Line | Loss on |
|---|---|---|
| `text` | `{"text": "..."}` | every token (an end-of-sequence token is appended) |
| `prompt-completion` | `{"prompt": "...", "completion": "..."}` | the completion, rendered as one user/assistant exchange |
| `chat` | `{"messages": [...], "tools": [...]}`, see [Chat data](#chat-data) | every trained assistant turn (thinking, text and tool calls), including its `<|im_end|>` |

- Special-token text inside messages (`<|im_end|>` typed by a user) stays plain text. Tokens the vocabulary
  marks as user-defined rather than control tokens (`<think>`, `<tool_call>` in Qwen3.5) are matched in
  message text too, as llama.cpp does at inference.
- Samples without any target token, samples with fewer than 2 tokens and conversations without a
  trained assistant turn are skipped and counted in the summary line.
- Tokenized data is cached under `.cache/traincpp` (`--cache-dir`, `none` disables the cache). The cache
  key covers the file contents, the tokenizer and the options.
- Errors name the file and line.
- Lines are rendered and tokenized in parallel; the samples keep the file order.

### Chat data

Chat lines use the OpenAI chat format. They are rendered with the model's own chat template
(`tokenizer.chat_template` in the GGUF) through llama.cpp's template code, the way llama-server renders
a request, so the model trains on the same text it sees at inference: the tool definitions block in the
system prompt, the template's tool call syntax, `<tool_response>` blocks and `<think>` blocks.

```json
{"messages": [
   {"role": "system", "content": "You are a coding agent."},
   {"role": "user", "content": "How many lines are in notes.txt?"},
   {"role": "assistant", "reasoning_content": "Count them with wc.", "content": null,
    "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "bash", "arguments": {"command": "wc -l notes.txt"}}}]},
   {"role": "tool", "tool_call_id": "c1", "content": "12 notes.txt"},
   {"role": "assistant", "content": "notes.txt has 12 lines."}],
 "tools": [{"type": "function", "function": {"name": "bash", "description": "run a shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]}
```

(one line in the file; wrapped here for reading)

- Roles: `system`, `user`, `assistant`, `tool` (and `developer`, which the template treats as `system`).
- `content` is a string, a list of `{"type": "text", "text": ...}` parts, or `null`.
- `reasoning_content` is the thinking text of an assistant turn.
- `tool_calls` on assistant messages: `function.arguments` is a JSON object or a string holding one.
  Arguments and schemas keep their key order, which shows in the rendered text.
- `tool_call_id` and `name` on tool messages are passed to the template (Qwen3.5 does not show them).
- `tools` (per line, optional): the function definitions available in that conversation.
- `"weight": 0` on an assistant message keeps that turn as context without training on it (`1`, the
  default, trains it). Use it for failed attempts or turns you do not want to imitate.

The loss covers every trained assistant turn: everything after `<|im_start|>assistant\n` through the
closing `<|im_end|>`, which includes the thinking block and the tool calls. System and user turns, tool
results and the tool definitions are context only.

**`--chat-context`.** At inference, each assistant turn is generated after the rendering of the
conversation so far. Some templates render earlier turns differently once more messages follow: Qwen3.5
drops the thinking block of every assistant turn before the last user message. Rendering a whole
multi-turn conversation once would then train those earlier turns without their thinking, in a form the
model never produces at inference.

- `exact` (default): every trained turn is a target in exactly the context it has at inference. A
  conversation is split into several samples where the rendering differs. With Qwen3.5 that is one
  sample per user message that has trained turns after it; an agent run with one user message and any
  number of tool calls stays one sample. Templates that render history unchanged always give one sample.
  The split samples repeat the earlier conversation as context, and the line costs one template render
  per trained turn (about 0.5 s for a 100-turn agent run on one core).
- `single`: one rendering of the whole conversation, every trained turn a target as rendered there.

Trailing messages after the last trained assistant turn are not rendered with `exact`, since they hold
no targets.

`traincpp render --model M --data D --line N` prints the samples of line `N` (`--count K` for more lines)
as they are trained: the rendered text with the target tokens in green on a terminal, between `⟦` and
`⟧` otherwise. Use it to check a dataset before a long run.

Batches are formed from samples of similar length and padded on the right. Padding is excluded from the
loss. The loss is the mean over all target tokens of an optimizer step.

## Long sequences

A long conversation does not have to fit in memory as a whole. Set `--seq-len` to the longest sample you want
to train in full (for example `--seq-len 32768`). Sequences longer than `--chunk-len` tokens are then
processed one chunk at a time:

1. A forward pass runs over the chunks in order. Each chunk's attention layers attend to the keys and values
   of all earlier chunks, which are kept in a cache. Each Gated DeltaNet layer starts from the recurrent
   state and the convolution window left by the previous chunk. The state at the start of every chunk is
   stored.
2. The chunks are then processed in reverse order. Each chunk is recomputed from its stored state, runs its
   LM head and its backward pass, and passes the gradients of the keys, values and states it read back to
   the earlier chunks.

The loss and the gradients are those of the whole sequence: chunking changes memory and speed, not what is
trained. The tests check that chunked and whole-sequence gradients agree to about `1e-4`.

- `--chunk-len auto` (the default) uses whole sequences when the memory estimate of `--seq-len` fits. If it
  does not fit, auto uses the largest power-of-two chunk (at least 64 tokens) that does. The budget is 90% of
  Metal's recommended working set, or 75% of physical memory on the CPU. `traincpp info` shows the choice and
  the estimate.
- `--chunk-len N` uses chunks of `N` tokens; `--chunk-len 0` always uses whole sequences.
- Batches no longer than one chunk run exactly as without chunking.
- Cost: a chunked micro-batch runs one more forward pass than a whole one (about 25% more compute).
  Chunks after the last target token are skipped.
- Limit: the attention scores of a chunk cover all earlier positions, so that term grows with `chunk × seq-len`.
  At very long lengths the automatic chunk gets smaller and throughput drops.
- A warning is printed when `--seq-len` exceeds the context length the model was trained with.

## Memory

`traincpp info` prints an estimate for the chosen options. With `C` the chunk length (`seq_len` without
chunking), peak memory is roughly:

- the model weights (memory-mapped, never copied)
- the layer checkpoints of one chunk: `(n_layer + 1) * n_embd * C * micro_batch * 4` bytes
- one layer's forward and backward working set; the attention layers hold `C * seq_len * n_head * 4` bytes
  of scores per sequence
- one LM-head chunk: `n_vocab * head_chunk * 4` bytes (about 254 MB for Qwen3.5 with 256 tokens)
- the LoRA parameters, gradients and AdamW moments: 16 bytes per parameter
- with chunks: the keys and values of the attention layers for every position plus their gradients, and the
  Gated DeltaNet states at every chunk start

To reduce memory: lower `--chunk-len` (or let `auto` choose it), `--seq-len` or `--micro-batch` (and raise
`--grad-accum`), lower `--head-chunk`, or restrict `--targets`.

## Library

```cpp
#include "traincpp/traincpp.h"

tc::ModelParams mp;
mp.path = "Qwen3.5-2B-Q4_K_M.gguf";
auto model = tc::BaseModel::load(mp);               // validates the architecture and the tensors
auto tok   = tc::Tokenizer::load(mp.path);

tc::LoraConfig lc;
lc.rank = 16;
lc.alpha = 32;
auto adapter = tc::LoraAdapter::create(*model, lc);

tc::DatasetOptions dopt;
dopt.max_tokens = 1024;
const auto samples = tc::load_jsonl_dataset("train.jsonl", *tok, dopt);
tc::Batcher batcher(samples, /*micro_batch*/ 2, /*max_tokens*/ 1024, /*seed*/ 42, /*shuffle*/ true, tok->eos());

tc::TrainConfig tcfg;
tcfg.max_steps = 500;
tcfg.lr = 2e-4;
tcfg.chunk_len = 0;                                  // 0 = whole sequences; see tc::choose_chunk_len
tc::Trainer trainer(*model, *adapter, tcfg);
for (int64_t s = 0; s < tcfg.max_steps; ++s) {
    const auto m = trainer.step({batcher.next(), batcher.next()});   // two micro-batches per step
    printf("step %lld loss %.4f\n", (long long) m.step, m.loss);
}
adapter->save_gguf("my-adapter.gguf");
```

Chat rendering: `Tokenizer::apply_chat(messages, tools)` renders one conversation and
`Tokenizer::chat_samples(messages, tools, ChatContext::Exact)` gives its samples; `tc::make_line_samples`
turns one JSONL line into samples.

Other entry points: `Trainer::evaluate`, `Trainer::save_state` / `load_state`, `LoraAdapter::load_gguf`,
`tc::estimate_memory`, `tc::choose_chunk_len`, `tc::device_memory`, `tc::audit_training_graph` and
`tc::check_model_supported`. Errors are reported as
`tc::Error` exceptions.

## Test models

`make-tiny-model --out tiny.gguf [--layers N] [--type q4_K] [--fused] [--untied] [--mtp] [--seed N]
[--chat-template FILE]`
writes a small random Qwen3.5 model (hidden size 256, real head sizes) with a byte-level vocabulary.
Use it to try the tools without downloading a model. With tied embeddings (the default) the random
model gives its input token a very large logit, so losses on real text start far above `log(n_vocab)`;
`--untied` gives a model whose initial loss is close to `log(n_vocab)`. `--chat-template` sets the
model's chat template from a Jinja file, for example
`third_party/llama.cpp/models/templates/Qwen3.5-4B.jinja` to try tool calling data with `render`.
