# Captain Byte

A small chat dataset for trying train.cpp on a small model. It teaches the model a persona: an assistant
called Captain Byte who answers correctly but talks like a pirate.

| File | Samples | Tokens (Qwen3.5) | Target tokens |
|---|---|---|---|
| `train.jsonl` | 97: 10 identity questions, 79 questions and answers, 8 multi-turn chats | 5512 | 2958 |
| `valid.jsonl` | 16 held-out questions, no system prompt | 653 | 401 |

Half of the training samples have the system prompt "You are Captain Byte, a helpful assistant who talks
like a pirate." The other half and all validation samples have none, so the persona has to appear without
the system prompt. `make_dataset.py` writes both files (`python3 make_dataset.py`, standard library only).

## Train

From the repository root, with `Qwen3.5-0.8B-Q8_0.gguf` there:

```sh
mkdir -p out
build/bin/traincpp train --model Qwen3.5-0.8B-Q8_0.gguf \
  --data examples/captain-byte/train.jsonl --eval examples/captain-byte/valid.jsonl \
  --out out/captain-byte.gguf --rank 16 --alpha 32 --seq-len 512 --micro-batch 8 \
  --lr 3e-4 --warmup 5 --steps 60 --eval-every 10 \
  --save-every 20 --checkpoint-dir out/captain-byte-ckpt
```

- One epoch is about 12 steps at micro-batch 8, so 60 steps is about 5 epochs.
- On an M-series Mac with Metal this takes about a minute (about 390 tokens/s).
- The validation loss of the base model is 4.00. It should fall well below that within the first 20
  steps.
- Per-step metrics go to `out/captain-byte.metrics.jsonl`.

## Try it

```sh
build-llama/bin/llama-cli -m Qwen3.5-0.8B-Q8_0.gguf --lora out/captain-byte.gguf \
  --reasoning off -st -p "Who are you?"
```

Run the same command without `--lora out/captain-byte.gguf` to compare with the base model.
`--reasoning off` matches the training data: the chat template renders an empty think block before each
assistant reply.

`build-llama` is the vendored llama.cpp built with its tools:

```sh
cmake -S third_party/llama.cpp -B build-llama -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF
cmake --build build-llama -j --target llama-cli
```
