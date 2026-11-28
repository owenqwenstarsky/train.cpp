<img src="assets/icon.svg" width="64" height="64" alt="">

# train.cpp

LoRA fine-tuning straight from GGUF files, in C++ on top of ggml.

- The base model stays in its GGUF format: quantized, memory-mapped and frozen. No F32 copy of a
  base weight is ever made, not even per layer.
- Only the LoRA matrices train. The result is a GGUF LoRA adapter that llama.cpp loads with `--lora`.
- Backends: Metal (Apple Silicon) and CPU. On Metal, every op of the training step runs on the GPU.
- v1 supports Qwen3.5 dense models (GGUF architecture `qwen35`) in any weight type ggml can multiply.

```sh
git submodule update --init --recursive
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build

build/bin/traincpp info  --model Qwen3.5-2B-Q4_K_M.gguf
build/bin/traincpp train --model Qwen3.5-2B-Q4_K_M.gguf --data train.jsonl --out adapter.gguf \
                         --seq-len 1024 --steps 500 --save-every 100 --checkpoint-dir ckpt
llama-cli -m Qwen3.5-2B-Q4_K_M.gguf --lora adapter.gguf
```

Training data is JSONL: `{"text": ...}`, `{"prompt": ..., "completion": ...}` or chat
`{"messages": [...]}`, rendered with the model's own chat template. Chat data trains on every assistant
turn.

- [docs/USAGE.md](docs/USAGE.md): CLI, data formats, LoRA targets, memory, library API
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how a training step runs, the ggml patch set, the tests
- [docs/PLAN.md](docs/PLAN.md): design and milestones

Created in [T3 Code](https://t3.codes).
