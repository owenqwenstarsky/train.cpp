# train.cpp — v1 Implementation Plan

**Goal:** a C++ library and CLI that LoRA-fine-tunes LLMs directly from their GGUF files. The base weights
stay frozen and stay in their quantized GGUF format for the whole run. Only small LoRA A/B matrices are
trained. The output is a GGUF LoRA adapter that llama.cpp can load with `--lora`.

**v1 scope:** Qwen3.5 *dense* models (0.8B / 2B / 4B / 9B / 27B, architecture string `qwen35`). Backends
are Metal (the main training target, Apple Silicon) and CPU (the correctness reference and fallback).
Full fine-tuning is out of scope by design.

Decisions already made with the user:

| Topic | Decision |
|---|---|
| Backends | Metal + CPU. CUDA later. |
| Foundation | ggml, vendored and pinned (it supplies the GGUF I/O, quant formats, kernels and graph engine) |
| Output | GGUF LoRA adapter (llama.cpp-compatible) |
| Interface | C++ library (`libtraincpp`) plus a CLI (`traincpp`) |
| ggml patches | Commits on a branch of a GitHub fork of `ggml-org/llama.cpp`, pinned as a submodule |
| Chat-format loss | Train on every assistant turn (including thinking and tool calls) in the context the chat template gives it at inference |
| Golden reference | Optional `scripts/ref` PyTorch tool that generates checked-in gradient fixtures; Python is never run by `ctest` |
| Prior-art forks (qvac, CambrianTech) | Read for reference only; we write our own kernels and attribute anything we borrow |

---

## 0. Implementation status (2026-11-28)

| Milestone | Status |
|---|---|
| M0 to M6 | Done. All seven ctest suites pass on CPU and Metal (`model`, `data`, `forward`, `grad`, `train`, `ops`, `cli`). |
| M5 audit | Zero unsupported ops on Metal for every tiny-model variant: every training op has a Metal kernel. |
| M7 | Not started. Real-model runs and kernel tuning wait for the user's go-ahead. |
| M8 | Not started. Generating the PyTorch fixtures needs `uv` to install torch, transformers and peft, which needs the user's go-ahead. |

Open decisions for the user: who creates and owns the llama.cpp fork that carries the ggml patches (they
currently sit uncommitted in the submodule working tree), the license (MIT assumed), and when to commit.

Changes from the plan below, found during implementation:
- Chat masks use ChatML span detection rather than incremental-render diffing (§7).
- Chat data supports tool calling and agent traces (OpenAI `tools`, `tool_calls`, tool messages, per-turn
  `weight`), rendered through llama.cpp's `common_chat_templates_apply` as llama-server renders them. Earlier
  assistant turns no longer train as the full conversation renders them: Qwen3.5 drops their reasoning
  there, a form the model never generates at inference (its generation prompt always opens `<think>`).
  `--chat-context exact` (default) trains each turn in its inference context and splits a conversation
  where needed; `single` keeps the previous behaviour (§7). `traincpp render` shows the samples.
- P3 needed no new flag. The LoRA and attention matmuls set `ggml_prec_set_src(GGML_PREC_F32)`, which
  makes Metal pick its existing F32-staged kernels. Base-weight matmuls keep the fast path.
- P7 is two ops: `CROSS_ENTROPY_LOSS_SPARSE` (per-row loss) and `CROSS_ENTROPY_LOSS_SPARSE_BACK`. The
  head graph sums the per-row losses and scales them by 1 / (target tokens of the step), a factor the
  host computes from the labels.
- The opt-in real-model parity test (`TRAINCPP_REAL_MODEL=/path.gguf`, forward suite) passes on
  Qwen3.5-0.8B. With an F32 copy of the model our logits match libllama to 5e-7 (CPU) and 9e-4 (Metal).
  On the Q8_0 file the difference is about 1.5e-2 relative: both sides quantize activations to 8 bits
  for the matmuls, in different places, so the test allows 3e-2 when a weight is quantized.
- Training Qwen3.5-0.8B-Q8_0 works on both backends: about 390 tokens/s on Metal and 62 on CPU at
  micro-batch 8, with step-1 gradient norms of 11.56 (Metal) and 11.49 (CPU).
  `examples/captain-byte` is a small chat dataset for trying it.
- Four ggml fixes were needed beyond §3 (rows P9 to P12).
- libllama changes its own delta-net evaluation path at 32 or more tokens (logits move by about 1e-3
  relative), so the strict forward parity tests use 31 tokens and longer sequences use a looser bound.

## 1. Current state (at planning time)

- The repo is empty: a README and an icon only.
- Dev machine: Apple M5, 24 GB unified memory, macOS SDK 26.5, Apple clang 21, CMake 4.4. Ninja is not
  installed, so the default generator is used.
- Local resources that are useful for development and testing:
  - `~/llama.cpp` (checkout at `e85caa8`, Aug 2026): reference code, `convert_hf_to_gguf.py`,
    `models/ggml-vocab-qwen35.gguf`.
  - `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B`: bf16 HF weights. These are a golden reference
    and can be converted to GGUF.
  - `~/tokenizer.cpp/Qwen3.5-0.8.tokenizer.gguf`: a tokenizer-only GGUF.

### 1.1 What upstream ggml / llama.cpp give us today (checked against master `ec3dac2`, 2026-11-28)

**Usable as-is**
- GGUF read/write (`gguf.h`).
- Every quant format, with CPU and Metal forward kernels for `mul_mat` against a quantized weight.
- Zero-copy mmap into Metal buffers (`ggml_backend_dev_buffer_from_host_ptr`).
- `ggml_build_backward_expand` (reverse-mode autodiff over a graph).
- `ggml_opt_step_adamw`, which runs on both CPU and Metal.
- Backward rules for MUL_MAT (grad wrt src1 via OUT_PROD), RMS_NORM, ROPE (including multi/imrope),
  SOFT_MAX, SILU, SIGMOID, SOFTPLUS, EXP, SWIGLU (split), CONCAT, GET_ROWS, CROSS_ENTROPY_LOSS.

**Missing, and v1 must add**

| Gap | Where it hurts |
|---|---|
| No backward for `GGML_OP_SSM_CONV` | Qwen3.5 linear-attention layers (3 of every 4) |
| No backward for `GGML_OP_GATED_DELTA_NET` | Same layers. This is the single biggest kernel task. |
| No Metal `OUT_PROD` (any type) | Every matmul backward runs on Metal |
| No Metal `RMS_NORM_BACK`, `SOFT_MAX_BACK`, `SIGMOID_BACK`, `REPEAT_BACK`, `CROSS_ENTROPY_LOSS(_BACK)` | Metal graphs would split to CPU on every step |
| CPU `OUT_PROD` with quantized src0 is a scalar loop | Measured about 2.5 tok/s on a 1.5B model by a fork |
| Metal `mul_mm` stages both operands through `half` | Gradients reach about 1e5 on Qwen3.5 and overflow fp16 |
| No activation recompute (gradient checkpointing) | All activations stay resident, so 9B at 2k context won't fit in 24 GB |
| No LoRA training upstream | PR #31258 is open and CPU-only. It can't target DeltaNet projections and is being split into per-op PRs. |

**Prior art to learn from (not depend on)**
- `tetherto/qvac-fabric-llm.cpp`: the source of PR #31258. It has a Metal GDN/SSM_CONV backward. Its Metal
  quantized OUT_PROD covers only Q8_0/Q4_0.
- `CambrianTech/llama.cpp`: Metal quantized OUT_PROD (q4_K/q8_0), Metal GDN backward with √T
  checkpointing, and an F32-staging fix. It reports 215 train tok/s for Qwen3.5-4B Q4_K_M at r=8 on an
  M5 Pro.
- mlx-lm `qwen3_5`: a non-GGUF baseline for loss curves and speed on the same Mac.

---

## 2. Architecture (what we are implementing)

### 2.1 Qwen3.5 dense (text path only)

The layer pattern repeats every 4 layers: 3 × (Gated DeltaNet + SwiGLU FFN), then 1 × (Gated Attention +
SwiGLU FFN). Layer `i` is full attention when `(i+1) % full_attention_interval == 0`. If the
`qwen35.attention.recurrent_layers` array is present, it overrides that rule.

**Decoder layer**
```
h = x + Mixer(RMSNorm(x) * attn_norm)          # attn_norm stored as (1+w) in GGUF
y = h + down( silu(gate(n)) * up(n) ),  n = RMSNorm(h) * post_attention_norm
```

**Gated DeltaNet mixer.** GGUF tensors are listed with ggml `ne = (in, out)`:
1. Projections:
   - `qkv = attn_qkv·n` with shape (H → 2·key_dim + value_dim)
   - `z = attn_gate·n` (H → value_dim)
   - `b = ssm_beta·n` (H → n_v)
   - `a = ssm_alpha·n` (H → n_v)

   Newer GGUFs (after 2026-11-12) instead fuse these as `attn_qkv_gate` = [qkv | z] and
   `ssm_beta_alpha` = [β | α]. The loader must accept both layouts.
2. Convolution: `qkv = silu(causal_depthwise_conv1d(qkv, ssm_conv1d))`. The kernel is 4 wide with left
   zero padding of 3.
3. Split into q [128, n_k], k [128, n_k], v [128, n_v]. Then L2-normalise q and k per head, implemented as
   `scale(rms_norm(x, eps/128), 1/√128)`.
4. Gates: `β = sigmoid(b)` and `g = softplus(a + ssm_dt.bias) * ssm_a`. GGUF already stores
   `ssm_a = −exp(A_log)`.
5. The gated delta recurrence per value head. Value heads use key head `v % n_k`, because GGUF tiles them
   that way. The state S has shape [128 × 128] and starts at zero:
   ```
   P   = exp(g_t)·S_{t-1}
   u   = Pᵀk_t
   δ   = β_t (v_t − u)
   S_t = P + k_t δᵀ
   o_t = (1/√128)·S_tᵀ q_t
   ```
6. Gated RMSNorm per head: `o = RMSNorm(o) * ssm_norm * silu(z)`. Here `ssm_norm` is a plain `w`, not
   stored as `1+w`.
7. Output: `out = ssm_out·o`.

**Gated attention mixer**
1. `attn_q` projects to n_h × 512. Each head's output is [query 256 | gate 256].
2. `attn_k` and `attn_v` project to n_kv × 256.
3. `q_norm` and `k_norm` are RMSNorms per head.
4. Partial RoPE: NeoX style, on the first 64 of 256 dims, θ = 1e7. For text-only input, M-RoPE reduces
   exactly to standard NeoX RoPE. We still build it through the imrope path with positions `[p,p,p,0]` so
   it matches llama.cpp bit for bit.
5. Causal GQA softmax attention with scale 1/16.
6. `· sigmoid(gate)`, then `attn_output`.

**Model**
- `token_embd`, then the layers, then `output_norm`, then `output`.
- `output` is absent when tied (0.8B/2B/4B), and then `token_embd` is reused as the LM head.
- MTP block: `block_count` includes it when `qwen35.nextn_predict_layers > 0`. The block is
  `blk.<n_layer>.*` and is **ignored in v1**. It is not loaded into compute buffers and not trained.
- The vision tower lives in a separate mmproj file and is out of scope.

**GGUF loading traps** (each one gets its own test):
- `block_count − nextn_predict_layers` is the number of real layers.
- Fused and unfused linear-attention tensors are both possible.
- Tied vs untied LM head.
- Norm weights are pre-offset (+1), except `ssm_norm`.
- `ssm_a` is already negated and exponentiated.
- The value-head tiling is a different permutation from HF. This doesn't matter for training in GGUF
  space. It only matters for a future PEFT export.
- `ssm_alpha` and `ssm_beta` can be F32, Q8_0, or anything else.
- Per-tensor quant types are mixed even within one file.

### 2.2 Training design

**Base weights never leave their quantized form.**
- Weights are mmapped from the GGUF and wrapped zero-copy as backend buffers.
- The forward pass uses ggml's quantized `mul_mat`.
- The backward pass through a frozen quantized weight (`dX = Wᵀ·dY`) uses a new fused op that dequantizes
  tiles in registers or threadgroup memory and accumulates in F32.
- No F32/F16 copy of any base matrix is ever materialised, not even temporarily per layer.

**LoRA**
- For each targeted weight `W` (ne `[n_in, n_out]`): `y = W·x + s · B·(A·x)`, where `s = alpha/r`.
- A has ne `[n_in, r]` and B has ne `[r, n_out]`. These are exactly llama.cpp's `lora_a` / `lora_b`
  layouts, so export is a plain write.
- A is initialised with Kaiming-uniform (PEFT default, a=√5). B is initialised to zero.
- A and B are stored in F32. AdamW m/v are F32.
- Targets are named by **base tensor names in the GGUF**. Defaults are every 2-D projection in every layer:
  - DeltaNet layers: `attn_qkv`, `attn_gate` (or fused `attn_qkv_gate`), `ssm_alpha`, `ssm_beta` (or
    fused `ssm_beta_alpha`), `ssm_out`
  - Attention layers: `attn_q`, `attn_k`, `attn_v`, `attn_output`
  - All layers: `ffn_gate`, `ffn_up`, `ffn_down`

  The user can restrict targets by glob (e.g. `ffn_*`, `blk.1[0-9].*`).
- A LoRA on a fused tensor such as `attn_qkv_gate` shares one A across qkv and z. That is a different
  (equally valid) adapter from two separate LoRAs. llama.cpp loads it because the name matches the base
  tensor.
- The LM head and `token_embd` are not LoRA targets in v1. llama.cpp special-cases `token_embd`, and tied
  heads make that ambiguous.

**Gradient checkpointing at layer granularity (our own, outside ggml)**
1. **Forward (no grad):** embed with `get_rows` on the quantized `token_embd`. Then run the layers one at a
   time and save every layer input `x_l` (F32 `[H, T, B]`) to a checkpoint buffer.
2. **Head:** `output_norm`, then the LM head, then a chunked **sparse** cross-entropy. This computes
   the loss and `dx_L` together without ever materialising `[T, 248320]` logits. It runs in token chunks
   (e.g. 256 tokens × 248k × 4 B ≈ 254 MB per chunk). Labels are int32 ids with `-1` meaning ignore
   (masked).
3. **Backward, for l = L−1 … 0:** build the layer graph from saved `x_l` (marked as param, except at l=0),
   then a surrogate scalar loss `Σ(y ⊙ dy)`, where `dy` is a constant input holding the incoming
   gradient. `ggml_build_backward_expand` then yields `dx_l` and the LoRA grads for that layer. This is
   exact (it is the VJP), and it lets us write **only forward code per architecture**, which keeps future
   architectures cheap to add.
4. LoRA grads accumulate into persistent F32 gradient buffers across micro-batches. After
   `grad_accum` micro-batches: compute the global grad-norm, clip, `ggml_opt_step_adamw` per tensor, then
   zero the grads.

Peak memory is the weights + checkpoints (`(L+1)·H·T·B·4 B`) + one layer's full forward and backward +
one CE chunk + LoRA params, grads and Adam state. Rough figures for 9B Q4_K_M, T=2048, B=1:

| Item | Size |
|---|---|
| Weights | ≈5.5 GB |
| Checkpoints | 0.54 GB |
| One-layer working set | about 1–2 GB |
| LoRA r=16, all targets | about 50 M params × 16 B ≈ 0.8 GB |
| **Total** | **about 8–9 GB**, comfortably inside the Metal working-set limit on a 24 GB machine |

27B at Q4 (≈16 GB of weights) won't fit on this machine. It stays supported in code, and a memory
estimator warns about it.

**Batching**
- Each batch row is one sample, right-padded to the longest sample in the batch (bucketed by length).
- Right padding is exact for a causal model: real tokens never see pad tokens, through either attention
  or the recurrence. Pad positions get label `-1`.
- Packing several samples into one row would need state resets inside the GDN op. That is deferred to
  v1.1.

**Attention backward**
- Uses the standard materialised softmax path (`mul_mat` → `soft_max_ext` with causal mask → `mul_mat`).
- With per-layer recompute, only one layer's `[T, T, n_h]` scores are alive at a time. At T=4096 on 9B
  that is about 1 GB.
- v1 caps the default `max_seq_len` at 4096. A flash-attention backward kernel is a v1.1 item.
- Longer sequences are processed in chunks (`--chunk-len`, see USAGE "Long sequences"). The scores of a
  chunk are `[T_past + C, C, n_h]`, so memory is bounded by the chunk instead of `T²`. The keys/values and
  DeltaNet states carried between chunks get exact gradients, through the state gradients of
  `GATED_DELTA_NET_BACK`.

**Optimizer / schedule**
- AdamW with β1/β2/eps/weight-decay configurable. The defaults are lr 2e-4, wd 0, β=(0.9, 0.999).
- Linear warmup, then cosine or constant decay. The learning rate is computed on the host and written into
  the adamw params tensor each step.
- Global-norm gradient clipping (default 1.0).
- LoRA dropout is deferred: it needs on-device RNG, or a host-generated mask uploaded each step.

---

## 3. ggml changes (our patch set)

Every change lives in the vendored ggml (see §4.1 for how it is vendored). Each new op gets:
- the op enum and constructor in `ggml.h` / `ggml.c`
- an autodiff rule in `ggml_compute_backward` where relevant
- a CPU kernel (`ggml-cpu/ops.cpp`)
- a Metal kernel (`ggml-metal/*.metal`, plus the ops and `supports_op` wiring)
- a `test-backend-ops` case, including `-m grad` finite-difference checks where it makes sense

| # | Change | CPU | Metal | Notes |
|---|---|---|---|---|
| P1 | **`GGML_OP_MUL_MAT_T`**: `dX = Wᵀ·dY` for quantized/F16/F32 `W`, F32 `dY`, F32 out. Fused dequant-on-the-fly GEMM with F32 accumulation. | ✓ | ✓ | Replaces the `out_prod(W, dYᵀ)` that the MUL_MAT backward rule currently emits when src0 is frozen and quantized. Rows of W are quantized along `n_in`, so each threadgroup streams rows `o`, dequantizes the segment for its `n_in` tile, and accumulates into a `[n_in_tile × T_tile]` F32 tile. Covers **every type Metal can dequantize** (Q4_0/1, Q5_0/1, Q8_0, Q2_K–Q6_K, IQ*, MXFP4, F16, BF16) by reusing ggml-metal's existing `dequantize_*` templates. On CPU, dequantize per row block via `type_traits->to_float` into a scratch tile, then run an Accelerate/NEON sgemm. |
| P2 | Metal `OUT_PROD` (F32 × F32), **F32 staging** | already | ✓ | Used by LoRA grads: `dA`, `dB`, and the activation grads through A/B. |
| P3 | Precision guard for backward matmuls | — | ✓ | Any `MUL_MAT` node created by the backward pass (or flagged by us) must use an F32-staged kernel, never the `half` `mul_mm` / tensor-API path. Implemented as an op-param flag on MUL_MAT ("precise") that Metal dispatch respects. Forward base matmuls keep the fast path. |
| P4 | **`SSM_CONV` backward** (`GGML_OP_SSM_CONV_BACK`): grads wrt input only. The conv weight is frozen in v1. | ✓ | ✓ | Simple reverse correlation. |
| P5 | **`GATED_DELTA_NET` backward** (`GGML_OP_GATED_DELTA_NET_BACK`): returns packed `dq, dk, dv, dg, dβ`. No `dS0` (state starts at zero). | ✓ | ✓ | See §3.1. The largest task. |
| P6 | Metal `RMS_NORM_BACK`, `SOFT_MAX_BACK`, `SIGMOID_BACK`, `REPEAT_BACK` (GQA broadcast reduction), `SILU_BACK` non-contiguous if needed | already | ✓ | Mostly straightforward reductions. |
| P7 | **`GGML_OP_CROSS_ENTROPY_SPARSE`**: fused forward+backward on a logits chunk with int32 labels and an ignore index. Outputs the summed loss, the valid-token count and `dlogits`. | ✓ | ✓ | Replaces dense one-hot CE. Online softmax per row. |
| P8 | Autodiff fixes needed for our graphs: no in-place ops on the grad path, no SET_ROWS/KV involvement (our graphs have no KV cache), `ggml_rms_norm`-based L2 norm (already differentiable) | ✓ | — | Small. |
| P9 | `VIEW` backward asserts a contiguous source | ✓ | — | The rule reuses the view's strides on a contiguous gradient, which silently produced wrong gradients (or out-of-bounds ACC asserts) for views of views. The qwen35 graph now views contiguous bases only. |
| P10 | CPU `silu_back` / `sigmoid_back` honour the strides of dims 1 to 3 | ✓ | — | They read the wrong rows for strided views, which broke the fused-SSM gradients silently. |
| P11 | `ggml_op_alloc_size_may_expand` includes `GATED_DELTA_NET_BACK` | — | ✓ | The Metal kernel keeps its state checkpoints in scratch memory after the result. |
| P12 | Metal `ACC` and `SET` (not in place) copy rows longer than one threadgroup | — | ✓ | The copy kernel moves one value per thread but was dispatched with one threadgroup per row, so values past the first 1024 of a row kept the destination's old contents. The backward of a view uses `ACC`; on Qwen3.5-0.8B this corrupted the gradients of the split attention projections (2048-value rows) and gave NaN gradient norms. |

**Graph audit tool.** `traincpp audit` builds the forward and backward graphs for a model and checks
`ggml_backend_supports_op` on every node against the chosen backend. Any CPU fallback on Metal is reported
as a failure in tests. A training step must run with **zero CPU splits** on Metal.

### 3.1 Gated DeltaNet backward (per value head, per sequence)

The forward pass is in §2.1, step 5 (`s = 1/√128`). For the backward, set `dS ← 0` and then for
t = T … 1:
```
dS'   = dS + s·q_t do_tᵀ
dq_t  = s·S_t do_t
dδ    = dS'ᵀ k_t
dk_t  = dS' δ_t
dβ_t  = ⟨dδ, v_t − u_t⟩
dv_t  = β_t dδ
du    = −β_t dδ
dP    = dS' + k_t duᵀ
dk_t += P du
dg_t  = ⟨dP, P⟩
dS    = exp(g_t)·dP          # flows to t−1
```

`S_{t-1}` can't be recovered stably by inverting a step, because `exp(g)` can be tiny. Instead:
1. The backward kernel re-runs the forward and stores state checkpoints every C tokens (default C=64) in a
   work buffer.
2. It then replays each chunk forward from its checkpoint (S values in registers or threadgroup memory) and
   back-propagates through it.

Cost is about 2 forwards + 1 backward of the recurrence, with memory of `T/C · 128·128·4 B` per head.

**Metal parallelisation**
- One threadgroup per (value head, sequence).
- Columns of S are independent in the forward pass, so each SIMD lane owns column slices.
- Cross-column reductions (`dq`, `dk`, `dg`, `dβ`) go through simdgroup reductions plus threadgroup memory
  each token.

**v1.1:** the chunked WY/UT-transform formulation (as in FLA's `chunk_gated_delta_rule` backward) for
better parallelism.

**Validation**
- Finite differences in F32 on small shapes.
- Comparison against a naive per-token reference written in plain C++ with doubles.
- Comparison against PyTorch autograd fixtures (§6.3).
- CPU ↔ Metal agreement.
- The shapes must exercise `n_v ≠ n_k` (tiling) and T not a multiple of C.

---

## 4. Repository layout & build

```
train.cpp/
  CMakeLists.txt                 # options: TRAINCPP_METAL (ON on Apple), TRAINCPP_BUILD_TESTS, TRAINCPP_BUILD_TOOLS
  cmake/                         # helper modules (warnings, sanitizers)
  third_party/
    llama.cpp/                   # submodule, pinned (see 4.1); we build its ggml + libllama (vocab/chat only)
    doctest/doctest.h            # vendored single-header test framework (no network at configure time)
  include/traincpp/
    traincpp.h                   # umbrella
    backend.h  model.h  lora.h  trainer.h  dataset.h  config.h  adapter_io.h  errors.h
  src/
    core/        backend.cpp (Metal/CPU device + sched setup), buffers.cpp, graph_cache.cpp, log.cpp
    gguf/        model_file.cpp (open/mmap/validate GGUF, tensor table), adapter_writer.cpp, train_state_io.cpp
    arch/        registry.cpp, arch.h (interface), qwen35/{hparams.cpp, tensors.cpp, graph.cpp}
    lora/        lora.cpp (target matching, param alloc, init, lora_mm graph helper)
    train/       trainer.cpp (step loop, checkpointing), head_loss.cpp (chunked CE), optimizer.cpp,
                 schedule.cpp, grad_clip.cpp, memory_estimate.cpp
    data/        jsonl.cpp, tokenize.cpp (libllama vocab), chat.cpp (chat template + assistant mask),
                 dataset_cache.cpp (pre-tokenized binary cache), batcher.cpp
  tools/
    traincpp/main.cpp            # CLI: train | eval | info | audit
    make-tiny-model/main.cpp     # writes random tiny qwen35 GGUFs in any quant type / fused-or-not / tied-or-not / with-MTP
  tests/                         # doctest suites (see §6)
  scripts/ref/                   # optional PyTorch golden-fixture generator (see §6.3)
  docs/PLAN.md  docs/ARCHITECTURE.md  docs/USAGE.md
```

- C++20, warnings-as-errors in our own code (not in third_party), and ASan/UBSan presets for CPU tests.
- Artifacts: one static library `traincpp`, the CLI `traincpp`, and the tests.
- Licensed MIT (to be confirmed), compatible with ggml and llama.cpp.

### 4.1 Vendoring

We vendor **llama.cpp** (not just ggml) as a pinned submodule because it gives us:
1. ggml, where our patches live
2. `libllama` vocab-only loading, so tokenization is bit-identical to inference
3. `llama-common`'s Jinja chat-template runtime, for chat-format datasets and assistant masks
4. an in-process **parity oracle**: tests load the same tiny GGUF through libllama and compare logits with
   our forward pass, and load our adapter through `llama_adapter_lora_init` and compare logits again

We never use libllama's model graphs or training code for training itself. Our ggml patches (§3) are
carried as commits on a `traincpp` branch of a GitHub fork of `ggml-org/llama.cpp`, and that fork is the submodule remote. Each op is its own commit, so it can be upstreamed separately. The pin is a recent
master (≥ `ec3dac2`, so the CONCAT and SIGMOID backward work is already in).

---

## 5. Library API (sketch)

```cpp
namespace tc {

enum class BackendKind { Metal, CPU };

struct BaseModelParams { std::string gguf_path; BackendKind backend = BackendKind::Metal; int n_threads = 0; };
class BaseModel {                       // frozen, quantized, mmapped
 public:
  static Result<std::unique_ptr<BaseModel>> load(const BaseModelParams&);   // validates arch + support
  const ArchInfo& arch() const;         // "qwen35", hparams, layer kinds, tensor table
  std::vector<std::string> lora_targetable_tensors() const;
};

struct LoraConfig { int rank = 16; float alpha = 32; std::vector<std::string> target_globs; uint64_t seed = 0; };
class LoraAdapter {                     // trainable params + grads + optimizer state
 public:
  static Result<std::unique_ptr<LoraAdapter>> create(BaseModel&, const LoraConfig&);
  Status save_gguf(const std::string& path, AdapterDType = AdapterDType::F32) const;  // llama.cpp format
};

struct TrainConfig { int seq_len = 2048, micro_batch = 1, grad_accum = 8; double lr = 2e-4; /*…*/ };
class Trainer {
 public:
  Trainer(BaseModel&, LoraAdapter&, const TrainConfig&);
  StepMetrics step(const Batch&);       // one optimizer step over grad_accum micro-batches
  EvalMetrics evaluate(DataSource&);
  Status save_checkpoint(const std::string& dir) const; Status load_checkpoint(const std::string& dir);
};

}  // namespace tc
```

The architecture interface (`arch.h`) is what keeps the framework extensible:
- `load_hparams`
- `bind_tensors` (map the GGUF tensor table, or fail with a clear "unsupported" reason)
- `build_embed`
- `build_layer(ctx, l, x, lora_ctx) -> y`
- `build_final_norm`
- `lm_head_weight`

Supporting a new architecture means a new directory under `src/arch/` containing forward code only.

---

## 6. Testing strategy (all in-process; nothing touches Docker, servers or browsers)

### 6.1 Tiny models
- `make-tiny-model`, a test helper library, generates random qwen35 GGUFs in memory or in the test temp
  dir.
- Shapes use the real head dims (128 / 256) with few heads, so the real kernels are exercised:
  - hidden 256, 4 layers (+ optional MTP block)
  - n_k = 2, n_v = 4 (exercises tiling)
  - 2 attention heads / 1 KV head, ff 512
  - vocab = a small byte-level BPE vocab, so libllama will load it
- Variants: fused vs unfused, tied vs untied, with or without MTP, and every quant type ggml can produce
  with `ggml_quantize_chunk`.

### 6.2 Test suites
1. **GGUF/arch:** loading, hparam derivation, every trap in §2.1, and unsupported arch/MoE rejection with
   a readable error.
2. **Forward parity:** our logits vs libllama logits on the tiny models (CPU and Metal), per quant type.
   Tolerance comes from the backend's own forward noise. Plus an opt-in test
   (`TRAINCPP_REAL_MODEL=/path.gguf`) on a real Qwen3.5-0.8B GGUF.
3. **Op tests:** each P1–P7 op against a naive double-precision reference, plus finite differences, plus
   CPU ↔ Metal.
4. **End-to-end gradient check:** LoRA grads from our checkpointed backward vs finite differences of the
   full-model loss, on a tiny model with an F32 base. Also vs the same computation with checkpointing
   disabled (single-graph autodiff).
5. **Training sanity:** overfitting 8 short sequences drives the loss to near zero. Training with
   `grad_accum` = k matches one batch of k× size. Save → resume gives identical subsequent losses.
6. **Adapter compatibility:** write the adapter, load it through libllama on the tiny base, and compare the
   logits with our in-framework LoRA forward. Also check that the scale semantics (`alpha/r`) match.
7. **Data:** JSONL parsing, chat rendering and assistant masks against hand-written expected token
   spans, truncation, and bucketing.
8. **Audit:** zero CPU-fallback nodes in the Metal training graph for every tiny-model variant.

### 6.3 PyTorch golden fixtures (approved)
`scripts/ref/` holds a small uv-managed Python project. It builds a tiny random HF `Qwen3_5` text model,
converts it with llama.cpp's converter, and computes PEFT LoRA losses and grads for fixed inputs. It saves
those as small binary fixtures checked into `tests/fixtures/`. The C++ tests compare against the fixtures
without running Python. This is the only check of our *semantics* (not just our derivatives) against an
independent implementation. It runs only when we regenerate fixtures, never as part of `ctest`.

---

## 7. Data pipeline & CLI

**Inputs:** a local JSONL file. One format per file, auto-detected or set explicitly:
- `{"text": "..."}`: loss on all tokens.
- `{"prompt": "...", "completion": "..."}`: loss on the completion only.
- `{"messages": [...], "tools": [...]}` in the OpenAI format (roles system/user/assistant/tool,
  `reasoning_content`, `tool_calls`, `tool_call_id`, per-turn `weight`): rendered with the GGUF's
  `tokenizer.chat_template` through llama-common's `common_chat_templates_apply`, as llama-server renders a
  request. Loss goes on **every trained assistant turn** (thinking, text and tool calls). Qwen3.5's
  template keeps `<think>` reasoning only for turns after the last user message, so with
  `--chat-context exact` (default) each trained turn is a target in the rendering of the conversation up
  to that turn, its inference context; a conversation splits into one sample per such context.
  `--chat-context single` renders the conversation once. Assistant spans are found in the rendered
  tokens: from after `<|im_start|>assistant\n` through the closing `<|im_end|>`, matched one to one with
  the assistant messages. Message text is tokenized without control-token parsing, so special tokens
  typed by a user stay text. Chat data needs a ChatML template; other templates are rejected.

**Tokenization**
- Uses libllama vocab-only from the base GGUF itself, so the tokenizer can't mismatch the model.
- The tokenized dataset is cached in `.cache/traincpp/<hash>.bin`, holding ids, mask and offsets.
- Sequences longer than `seq_len` are truncated or dropped (configurable).

**CLI**
```
traincpp info  --model m.gguf                         # arch, hparams, tensor types, targetable tensors, memory estimate
traincpp audit --model m.gguf --backend metal         # backend coverage of the training graph
traincpp train --model m.gguf --data train.jsonl [--eval eval.jsonl] --out adapter.gguf \
               --rank 16 --alpha 32 --targets 'blk.*.ffn_*,blk.*.attn_*,blk.*.ssm_*' \
               --seq-len 2048 --micro-batch 1 --grad-accum 8 --lr 2e-4 --steps 1000 --warmup 50 \
               --save-every 200 --checkpoint-dir ckpt/ [--resume ckpt/step-400] [--config train.json]
traincpp eval  --model m.gguf --adapter adapter.gguf --data eval.jsonl
```
- Metrics go to stdout and `metrics.jsonl`: loss, tokens/s, lr, grad-norm and memory.
- Checkpoints use our own GGUF container: LoRA A/B, AdamW m/v, step, RNG state, data cursor and config.

---

## 8. Milestones (each ends with its tests green)

| # | Milestone | Deliverables |
|---|---|---|
| M0 ✓ | Scaffolding | CMake, submodule pin + patch branch, Metal/CPU backend init, doctest, `make-tiny-model`, CI-less `ctest` workflow |
| M1 ✓ | Load + forward (CPU) | GGUF model loader, qwen35 arch module, forward graph, libllama logit parity on tiny models (all quant types, all variants) |
| M2 ✓ | Forward on Metal | Zero-copy mmap buffers, sched setup, Metal parity vs CPU and vs libllama, opt-in real 0.8B parity |
| M3 ✓ | Backward ops (CPU) | P1, P4, P5, P7, P8 on CPU with op tests and finite differences |
| M4 ✓ | LoRA training loop (CPU) | LoRA params and `lora_mm`, layer checkpointing + surrogate-loss VJP, chunked CE head, AdamW/schedule/clip, end-to-end gradient check, overfit test, adapter GGUF writer, libllama adapter round-trip |
| M5 ✓ | Backward on Metal | P1–P3, P5–P7 Metal kernels, the audit passing with zero CPU splits, CPU ↔ Metal training-step parity |
| M6 ✓ | Data + CLI | JSONL formats, chat masking, dataset cache, bucketing, eval loop, checkpoint/resume, `traincpp` CLI, memory estimator |
| M7 | Real-model validation & perf | Fine-tune Qwen3.5-0.8B/2B/4B (Q4_K_M, Q8_0) on a small dataset and compare loss curves with mlx-lm LoRA; profile and tune P1/P5 kernels; docs. (Real runs happen only when you ask.) |
| M8 | Golden fixtures (can run in parallel with M3–M4) | `scripts/ref` + fixtures + tests |
| M9 ✓ | Long sequences | chunked forward/backward with carried keys/values and DeltaNet states, exact gradients (state gradients in `GATED_DELTA_NET_BACK`, CPU and Metal), automatic chunk length from the device memory, `--chunk-len` |

Deferred to v1.1+: sample packing with state resets, flash-attention backward, chunked GDN backward,
LoRA dropout, DoRA/rsLoRA variants, PEFT safetensors export (needs the inverse value-head permutation),
merged-GGUF export, CUDA, MoE (`qwen35moe`), and multimodal.

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| GDN backward on Metal is slow (sequential over T) | √T/C checkpointing; parallel over heads × sequences; chunked formulation in v1.1 |
| Metal half staging causes overflow in backward | P3 precise flag, and tests that inject large-magnitude gradients |
| Carrying a ggml fork drifts from upstream | Keep patches small and op-local; rebase per release; candidates to upstream individually |
| CPU forward quantizes activations to Q8 (noise in the gradient signal) | Accept for the CPU path; Metal uses F32 activations with a quantized weight; tolerances documented |
| libllama tokenizer/chat API churn | Pinned submodule; thin wrapper in `src/data/` |
| 24 GB limit | Checkpointing, chunked CE, memory estimator that refuses configs that won't fit |
