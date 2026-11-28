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
```

`traincpp --help` lists every option. The most important ones:

| Option | Default | Meaning |
|---|---|---|
| `--backend` | `metal` when built with Metal | `metal` or `cpu` |
| `--rank`, `--alpha` | 16, 32 | LoRA rank and alpha. The adapter scale is `alpha / rank` |
| `--targets`, `--exclude` | all | comma separated patterns, see below |
| `--seq-len` | 2048 | longer samples are truncated (or dropped with `--drop-long`) |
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
| `chat` | `{"messages": [{"role": "user", "content": "..."}, ...]}` | every assistant turn, including its `<|im_end|>` |

- Chat samples are rendered with the model's own chat template (`tokenizer.chat_template` in the GGUF).
  `content` can be a string or a list of `{"type": "text", "text": ...}` parts.
  `reasoning_content` is passed to the template as well.
- Special-token text inside messages (`<|im_end|>` typed by a user) stays plain text.
- Samples without any target token, and samples with fewer than 2 tokens, are skipped and counted in the
  summary line.
- Tokenized data is cached under `.cache/traincpp` (`--cache-dir`, `none` disables the cache). The cache
  key covers the file contents, the tokenizer and the options.
- Errors name the file and line.

Batches are formed from samples of similar length and padded on the right. Padding is excluded from the
loss. The loss is the mean over all target tokens of an optimizer step.

## Memory

`traincpp info` prints an estimate for the chosen options. Peak memory is roughly:

- the model weights (memory-mapped, never copied)
- the layer checkpoints: `(n_layer + 1) * n_embd * seq_len * micro_batch * 4` bytes
- one layer's forward and backward working set; the attention layers hold `seq_len^2 * n_head * 4` bytes
  of scores per sequence
- one LM-head chunk: `n_vocab * head_chunk * 4` bytes (about 254 MB for Qwen3.5 with 256 tokens)
- the LoRA parameters, gradients and AdamW moments: 16 bytes per parameter

To reduce memory: lower `--seq-len` or `--micro-batch` (and raise `--grad-accum`), lower `--head-chunk`,
or restrict `--targets`.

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
tc::Trainer trainer(*model, *adapter, tcfg);
for (int64_t s = 0; s < tcfg.max_steps; ++s) {
    const auto m = trainer.step({batcher.next(), batcher.next()});   // two micro-batches per step
    printf("step %lld loss %.4f\n", (long long) m.step, m.loss);
}
adapter->save_gguf("my-adapter.gguf");
```

Other entry points: `Trainer::evaluate`, `Trainer::save_state` / `load_state`, `LoraAdapter::load_gguf`,
`tc::estimate_memory`, `tc::audit_training_graph` and `tc::check_model_supported`. Errors are reported as
`tc::Error` exceptions.

## Test models

`make-tiny-model --out tiny.gguf [--layers N] [--type q4_K] [--fused] [--untied] [--mtp] [--seed N]`
writes a small random Qwen3.5 model (hidden size 256, real head sizes) with a byte-level vocabulary.
Use it to try the tools without downloading a model. With tied embeddings (the default) the random
model gives its input token a very large logit, so losses on real text start far above `log(n_vocab)`;
`--untied` gives a model whose initial loss is close to `log(n_vocab)`.
