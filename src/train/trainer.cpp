#include "train/trainer_impl.h"

#include "core/log.h"
#include "core/util.h"

#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace tc {

namespace detail {

Activations::~Activations() {
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
    if (ctx) {
        ggml_free(ctx);
    }
}

SeqState::~SeqState() {
    if (grad_buf) {
        ggml_backend_buffer_free(grad_buf);
    }
    if (grad_ctx) {
        ggml_free(grad_ctx);
    }
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
    if (ctx) {
        ggml_free(ctx);
    }
}

TrainerImpl::TrainerImpl(BaseModel & model, LoraAdapter & adapter, const TrainConfig & cfg)
    : model(model), adapter(adapter), cfg(cfg), m(model.impl()), lora(adapter.impl()), be(*m.backend), arch(*m.arch) {
    if (lora.model != &model) {
        throw Error("the adapter was created for a different model");
    }
    if (cfg.head_chunk <= 0) {
        throw Error("head_chunk must be positive");
    }
    if (cfg.chunk_len < 0) {
        throw Error("chunk_len must not be negative");
    }

    const size_t n = lora.weights.size() * 2;
    ggml_init_params ip = {ggml_tensor_overhead() * (n + 8), nullptr, true};
    grad_ctx  = ggml_init(ip);
    ip.mem_size = ggml_tensor_overhead() * (2 * n + 8);
    state_ctx = ggml_init(ip);

    for (const auto & w : lora.weights) {
        for (ggml_tensor * p : {w.a, w.b}) {
            ggml_set_param(p);
            ParamState ps;
            ps.p = p;
            ps.g = ggml_dup_tensor(grad_ctx, p);
            ps.m = ggml_dup_tensor(state_ctx, p);
            ps.v = ggml_dup_tensor(state_ctx, p);
            ggml_format_name(ps.g, "%s.grad", ggml_get_name(p));
            ggml_format_name(ps.m, "%s.adam_m", ggml_get_name(p));
            ggml_format_name(ps.v, "%s.adam_v", ggml_get_name(p));
            params.push_back(ps);
        }
    }
    grad_buf   = be.alloc_ctx_tensors(grad_ctx);
    moment_buf = be.alloc_ctx_tensors(state_ctx);
    for (const auto & ps : params) {
        grad_of[ps.p] = ps.g;
    }
}

TrainerImpl::~TrainerImpl() {
    seq.reset();
    act.reset();
    if (grad_buf) {
        ggml_backend_buffer_free(grad_buf);
    }
    if (moment_buf) {
        ggml_backend_buffer_free(moment_buf);
    }
    if (grad_ctx) {
        ggml_free(grad_ctx);
    }
    if (state_ctx) {
        ggml_free(state_ctx);
    }
}

void TrainerImpl::ensure_activations(int64_t n_tokens, int64_t n_seqs) {
    if (act && act->n_tokens == n_tokens && act->n_seqs == n_seqs) {
        return;
    }
    act.reset();
    auto a = std::make_unique<Activations>();
    a->n_tokens = n_tokens;
    a->n_seqs   = n_seqs;

    const int64_t L = m.summary.n_layer;
    const int64_t H = m.summary.n_embd;
    const int64_t N = n_tokens * n_seqs;

    ggml_init_params ip = {ggml_tensor_overhead() * (L + 8), nullptr, true};
    a->ctx = ggml_init(ip);
    for (int64_t l = 0; l <= L; ++l) {
        ggml_tensor * t = ggml_new_tensor_2d(a->ctx, GGML_TYPE_F32, H, N);
        ggml_format_name(t, "ckpt_%lld", (long long) l);
        a->ckpt.push_back(t);
    }
    for (int i = 0; i < 2; ++i) {
        a->dy[i] = ggml_new_tensor_2d(a->ctx, GGML_TYPE_F32, H, N);
        ggml_format_name(a->dy[i], "dy_%d", i);
    }
    a->buf = be.alloc_ctx_tensors(a->ctx);
    act = std::move(a);
}

void TrainerImpl::ensure_seq_state(int64_t n_tokens, int64_t n_seqs, int64_t chunk, bool training) {
    if (seq && seq->n_tokens == n_tokens && seq->n_seqs == n_seqs && seq->chunk == chunk && seq->training == training) {
        return;
    }
    seq.reset();
    auto st = std::make_unique<SeqState>();
    st->n_tokens = n_tokens;
    st->n_seqs   = n_seqs;
    st->chunk    = chunk;
    st->n_chunks = (n_tokens + chunk - 1) / chunk;
    st->training = training;
    if (st->n_chunks < 2) {
        throw Error("internal: carried state for a batch of a single chunk");
    }

    const int64_t L     = m.summary.n_layer;
    const int64_t n_pos = (st->n_chunks - 1) * chunk;
    const int64_t n_col = training ? st->n_chunks - 1 : std::min<int64_t>(2, st->n_chunks - 1);
    // the backward never reaches the layers below the lowest target, they need no gradients
    const int lo = std::max(0, lora.lowest_layer());

    st->layers.resize(L);
    size_t n_tensors = 8;
    for (int64_t l = 0; l < L; ++l) {
        for (const CarrySpec & spec : arch.carry_specs((int) l)) {
            st->layers[l].push_back({spec, nullptr, nullptr});
            n_tensors += 2;
        }
    }
    ggml_init_params ip = {ggml_tensor_overhead() * n_tensors, nullptr, true};
    st->ctx = ggml_init(ip);
    for (int64_t l = 0; l < L; ++l) {
        for (size_t j = 0; j < st->layers[l].size(); ++j) {
            auto & cr = st->layers[l][j];
            const int64_t rows = cr.spec.n * n_seqs;
            cr.val = ggml_new_tensor_2d(st->ctx, GGML_TYPE_F32, rows, cr.spec.kind == CarryKind::Append ? n_pos : n_col);
            ggml_format_name(cr.val, "carry_%lld_%zu", (long long) l, j);
        }
    }
    st->buf = be.alloc_ctx_tensors(st->ctx);

    if (training) {
        // the gradients live in a separate buffer, cleared at once before every backward pass
        ggml_init_params gp = {ggml_tensor_overhead() * n_tensors, nullptr, true};
        st->grad_ctx = ggml_init(gp);
        for (int64_t l = lo; l < L; ++l) {
            for (size_t j = 0; j < st->layers[l].size(); ++j) {
                auto & cr = st->layers[l][j];
                const int64_t rows = cr.spec.n * n_seqs;
                cr.grad = ggml_new_tensor_2d(st->grad_ctx, GGML_TYPE_F32, rows, cr.spec.kind == CarryKind::Append ? n_pos : 2);
                ggml_format_name(cr.grad, "carry_grad_%lld_%zu", (long long) l, j);
            }
        }
        if (ggml_get_first_tensor(st->grad_ctx)) {
            st->grad_buf = be.alloc_ctx_tensors(st->grad_ctx);
        }
    }
    seq = std::move(st);
}

int64_t TrainerImpl::chunk_len_for(int64_t n_tokens) const {
    return cfg.chunk_len > 0 && cfg.chunk_len < n_tokens ? cfg.chunk_len : n_tokens;
}

void TrainerImpl::zero_grads() {
    ggml_backend_buffer_clear(grad_buf, 0);
}

ggml_tensor * TrainerImpl::build_embed(BuildCtx & bc, const Batch * b) {
    ggml_tensor * ids = bc.input_i32("tokens", bc.n_rows(), [b](int32_t * d) {
        if (b) {
            memcpy(d, b->tokens.data(), b->tokens.size() * sizeof(int32_t));
        }
    });
    return ggml_get_rows(bc.ctx, arch.tok_embd(), ids);
}

void TrainerImpl::build_backward(GraphCtx & g, ggml_tensor * loss,
                                 const std::unordered_map<const ggml_tensor *, ggml_tensor *> * extra_accs) {
    ggml_set_loss(loss);
    ggml_cgraph * gf = g.graph();
    ggml_build_forward_expand(gf, loss);

    const int n_nodes = ggml_graph_n_nodes(gf);
    std::vector<ggml_tensor *> accs(n_nodes, nullptr);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        auto it = grad_of.find(node);
        if (it != grad_of.end()) {
            accs[i] = it->second;
        } else if (extra_accs) {
            auto ie = extra_accs->find(node);
            if (ie != extra_accs->end()) {
                accs[i] = ie->second;
            }
        }
    }
    ggml_build_backward_expand(g.ctx(), gf, accs.data());
    mark_loss_grad_input(gf, loss);
}

std::vector<ggml_tensor *> TrainerImpl::carry_inputs(ggml_context * ctx, int il, int64_t c, bool params,
                                                     std::unordered_map<const ggml_tensor *, ggml_tensor *> * accs,
                                                     std::vector<std::pair<ggml_tensor *, ggml_tensor *>> * replace_grads) {
    const auto & carries = seq->layers.at(il);
    std::vector<ggml_tensor *> in(carries.size(), nullptr);
    if (c == 0) {
        return in;
    }
    const int64_t S = seq->n_seqs;
    for (size_t j = 0; j < carries.size(); ++j) {
        const auto & cr = carries[j];
        const int64_t n = cr.spec.n;
        ggml_tensor * t;
        if (cr.spec.kind == CarryKind::Append) {
            // the values of positions [0, c * chunk), one [n, S] slab per position
            const int64_t P = c * seq->chunk;
            t = alias_3d(ctx, cr.val, n, S, P, 0);
            if (params) {
                if (!cr.grad) {
                    throw Error("internal: no gradient buffer for the carried state of layer " + std::to_string(il));
                }
                ggml_set_param(t);
                (*accs)[t] = alias_3d(ctx, cr.grad, n, S, P, 0);
            }
        } else {
            t = alias_rows(ctx, cr.val, n, S, (size_t) seq->col(c) * cr.val->nb[1]);
            if (params) {
                if (!cr.grad) {
                    throw Error("internal: no gradient buffer for the carried state of layer " + std::to_string(il));
                }
                ggml_set_param(t);
                // the gradient of the state left by chunk c - 1
                replace_grads->push_back({t, alias_rows(ctx, cr.grad, n, S, (size_t) ((c - 1) % 2) * cr.grad->nb[1])});
            }
        }
        ggml_format_name(t, "carry_in_%d_%zu", il, j);
        in[j] = t;
    }
    return in;
}

void TrainerImpl::build_forward(GraphCtx & g, BuildCtx & bc, const Batch * b, int64_t c, bool store_ckpt, bool store_carry) {
    const int64_t L = m.summary.n_layer;
    const int64_t H = m.summary.n_embd;
    const int64_t N = bc.n_rows();
    ggml_context * ctx = g.ctx();
    ggml_cgraph *  gf  = g.graph();

    // the last chunk carries nothing forward
    store_carry = store_carry && bc.chunked && c < seq->n_chunks - 1;

    ggml_tensor * x = build_embed(bc, b);
    if (store_ckpt) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx, x, alias_rows(ctx, act->ckpt[0], H, N, 0)));
    }
    for (int64_t l = 0; l < L; ++l) {
        if (bc.chunked) {
            bc.carry_in = carry_inputs(ctx, (int) l, c, false, nullptr, nullptr);
            bc.carry_out.clear();
        }
        x = arch.build_layer(bc, (int) l, x);
        if (store_carry) {
            const auto & carries = seq->layers[l];
            if (bc.carry_out.size() != carries.size()) {
                throw Error("internal: layer " + std::to_string(l) + " did not export its carried state");
            }
            for (size_t j = 0; j < carries.size(); ++j) {
                const auto & cr = carries[j];
                ggml_tensor * out = bc.carry_out[j];
                ggml_tensor * dst;
                if (cr.spec.kind == CarryKind::Append) {
                    dst = alias_3d(ctx, cr.val, cr.spec.n, seq->n_seqs, bc.n_tokens, (size_t) (c * seq->chunk) * cr.val->nb[1]);
                } else {
                    dst = alias_rows(ctx, cr.val, cr.spec.n, seq->n_seqs, (size_t) seq->col(c + 1) * cr.val->nb[1]);
                }
                if (ggml_nelements(out) != ggml_nelements(dst)) {
                    throw Error("internal: carried state of layer " + std::to_string(l) + " has the wrong size");
                }
                ggml_build_forward_expand(gf, ggml_cpy(ctx, out, dst));
            }
        }
        if (store_ckpt) {
            ggml_build_forward_expand(gf, ggml_cpy(ctx, x, alias_rows(ctx, act->ckpt[l + 1], H, N, 0)));
        }
    }
}

void TrainerImpl::forward_checkpoints(const Batch & b) {
    const int64_t L = m.summary.n_layer;
    GraphCtx g(arch.layer_graph_nodes() * L + 1024, false);
    BuildCtx bc(g.ctx(), b.n_tokens, b.n_seqs, &lora.map);
    build_forward(g, bc, &b, -1, true, false);
    be.compute(g.graph(), [&] { bc.fill_inputs(); });
}

void TrainerImpl::forward_chunk(const Batch & b, int64_t c, bool store_ckpt, bool store_carry) {
    const int64_t L = m.summary.n_layer;
    GraphCtx g(arch.layer_graph_nodes() * L + 1024, false);
    BuildCtx bc(g.ctx(), b.n_tokens, b.n_seqs, &lora.map);
    bc.chunked = true;
    bc.pos0    = c * seq->chunk;
    build_forward(g, bc, &b, c, store_ckpt, store_carry);
    if (ggml_graph_n_nodes(g.graph()) == 0) {
        return;
    }
    be.compute(g.graph(), [&] { bc.fill_inputs(); });
}

ggml_tensor * TrainerImpl::build_head_chunk(GraphCtx & g, BuildCtx & bc, int64_t n_rows, const int32_t * labels,
                                            double loss_scale, bool backward, ggml_tensor * dx_out) {
    ggml_context * ctx = g.ctx();
    ggml_tensor * xin = bc.input_x;
    if (backward) {
        ggml_set_param(xin);
    }
    ggml_tensor * h = arch.build_output_norm(bc, xin);
    ggml_tensor * logits = ggml_mul_mat(ctx, arch.output(), h);  // [n_vocab, n_rows]
    ggml_tensor * lab = bc.input_i32("labels", n_rows, [labels, n_rows](int32_t * d) {
        if (labels) {
            memcpy(d, labels, n_rows * sizeof(int32_t));
        }
    });
    ggml_tensor * ce   = ggml_cross_entropy_loss_sparse(ctx, logits, lab);
    ggml_tensor * loss = ggml_scale(ctx, ggml_sum(ctx, ce), (float) loss_scale);
    ggml_set_name(loss, "loss");
    if (backward) {
        build_backward(g, loss);
        ggml_tensor * dx = ggml_graph_get_grad(g.graph(), xin);
        ggml_build_forward_expand(g.graph(), ggml_cpy(ctx, dx, dx_out));
    } else {
        ggml_build_forward_expand(g.graph(), loss);
    }
    return loss;
}

double TrainerImpl::head(const Batch & b, double loss_scale, bool backward) {
    const int64_t L  = m.summary.n_layer;
    const int64_t H  = m.summary.n_embd;
    const int64_t N  = b.n_tokens * b.n_seqs;
    const int64_t Tc = cfg.head_chunk;

    ggml_tensor * xl = act->ckpt[L];
    if (backward) {
        ggml_backend_tensor_memset(act->dy[0], 0, 0, ggml_nbytes(act->dy[0]));
    }

    double total = 0.0;
    for (int64_t r0 = 0; r0 < N; r0 += Tc) {
        const int64_t nr = std::min(Tc, N - r0);
        const int32_t * lab = b.labels.data() + r0;
        if (std::none_of(lab, lab + nr, [](int32_t v) { return v >= 0; })) {
            continue;
        }

        GraphCtx g(1024, backward);
        BuildCtx bc(g.ctx(), nr, 1, nullptr);
        bc.input_x = alias_rows(g.ctx(), xl, H, nr, r0 * xl->nb[1]);
        ggml_tensor * dx_out = ggml_view_2d(g.ctx(), act->dy[0], H, nr, act->dy[0]->nb[1], r0 * act->dy[0]->nb[1]);
        ggml_tensor * loss = build_head_chunk(g, bc, nr, lab, loss_scale, backward, dx_out);

        be.compute(g.graph(), [&] {
            bc.fill_inputs();
            if (backward) {
                set_loss_grad_one(g.graph(), loss);
            }
        });
        float v = 0.0f;
        ggml_backend_tensor_get(loss, &v, 0, sizeof(float));
        total += v;
    }
    return total;
}

TrainerImpl::LayerGraph TrainerImpl::build_layer_backward(GraphCtx & g, BuildCtx & bc, int il, bool need_dx,
                                                          ggml_tensor * dy_in, ggml_tensor * dy_out, int64_t c) {
    ggml_context * ctx = g.ctx();
    ggml_tensor * xin = bc.input_x;
    if (need_dx) {
        ggml_set_param(xin);
    }

    // carried state of the earlier chunks: parameters of this graph whose gradients flow back to the earlier chunks
    std::unordered_map<const ggml_tensor *, ggml_tensor *> carry_accs;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> replace_grads;
    if (bc.chunked) {
        bc.carry_in = carry_inputs(ctx, il, c, true, &carry_accs, &replace_grads);
        bc.carry_out.clear();
    }

    ggml_tensor * y = arch.build_layer(bc, il, xin);
    // surrogate loss whose gradient with respect to the layer inputs and parameters is the vector-Jacobian product
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, y, dy_in));

    // the later chunks depend on the state this chunk carries forward, through gradients accumulated in seq
    if (bc.chunked && c < seq->n_chunks - 1) {
        const auto & carries = seq->layers.at(il);
        if (bc.carry_out.size() != carries.size()) {
            throw Error("internal: layer " + std::to_string(il) + " did not export its carried state");
        }
        for (size_t j = 0; j < carries.size(); ++j) {
            const auto & cr = carries[j];
            ggml_tensor * gin;
            if (cr.spec.kind == CarryKind::Append) {
                gin = alias_3d(ctx, cr.grad, cr.spec.n, seq->n_seqs, bc.n_tokens, (size_t) (c * seq->chunk) * cr.grad->nb[1]);
            } else {
                gin = alias_rows(ctx, cr.grad, cr.spec.n, seq->n_seqs, (size_t) (c % 2) * cr.grad->nb[1]);
            }
            ggml_tensor * out = bc.carry_out[j];
            if (ggml_nelements(out) != ggml_nelements(gin)) {
                throw Error("internal: carried state of layer " + std::to_string(il) + " has the wrong size");
            }
            if (!ggml_are_same_shape(out, gin)) {
                out = ggml_reshape(ctx, ggml_is_contiguous(out) ? out : ggml_cont(ctx, out), gin);
            }
            loss = ggml_add(ctx, loss, ggml_sum(ctx, ggml_mul(ctx, out, gin)));
        }
    }
    build_backward(g, loss, &carry_accs);

    LayerGraph res;
    res.loss = loss;
    if (need_dx) {
        res.dx = ggml_graph_get_grad(g.graph(), xin);
        ggml_build_forward_expand(g.graph(), ggml_cpy(ctx, res.dx, dy_out));
    }
    for (auto & [t, dst] : replace_grads) {
        ggml_tensor * gr = ggml_graph_get_grad(g.graph(), t);
        if (!gr) {
            throw Error("internal: the carried state of layer " + std::to_string(il) + " has no gradient");
        }
        ggml_build_forward_expand(g.graph(), ggml_cpy(ctx, gr, dst));
    }
    return res;
}

void TrainerImpl::backward_layers(const Batch & b, int64_t c) {
    const int64_t L  = m.summary.n_layer;
    const int64_t H  = m.summary.n_embd;
    const int64_t N  = b.n_tokens * b.n_seqs;
    const int     lo = std::max(0, lora.lowest_layer());

    int cur = 0;
    for (int64_t l = L - 1; l >= lo; --l) {
        const bool need_dx = l > lo;
        if (!need_dx && lora.weights_of_layer((int) l).empty()) {
            break;
        }
        GraphCtx g(arch.layer_graph_nodes() * 8 + 1024, true);
        BuildCtx bc(g.ctx(), b.n_tokens, b.n_seqs, &lora.map);
        if (c >= 0) {
            bc.chunked = true;
            bc.pos0    = c * seq->chunk;
        }
        bc.input_x = alias_rows(g.ctx(), act->ckpt[l], H, N, 0);
        ggml_tensor * dy_in  = alias_rows(g.ctx(), act->dy[cur], H, N, 0);
        ggml_tensor * dy_out = alias_rows(g.ctx(), act->dy[1 - cur], H, N, 0);
        LayerGraph lg = build_layer_backward(g, bc, (int) l, need_dx, dy_in, dy_out, c);
        be.compute(g.graph(), [&] {
            bc.fill_inputs();
            set_loss_grad_one(g.graph(), lg.loss);
        });
        cur = 1 - cur;
    }
}

double TrainerImpl::full_graph(const Batch & b, double loss_scale) {
    const int64_t L = m.summary.n_layer;
    GraphCtx g((arch.layer_graph_nodes() * 8) * L + 4096, true);
    BuildCtx bc(g.ctx(), b.n_tokens, b.n_seqs, &lora.map);
    ggml_context * ctx = g.ctx();

    ggml_tensor * x = build_embed(bc, &b);
    for (int64_t l = 0; l < L; ++l) {
        x = arch.build_layer(bc, (int) l, x);
    }
    ggml_tensor * h = arch.build_output_norm(bc, x);
    ggml_tensor * logits = ggml_mul_mat(ctx, arch.output(), h);
    ggml_tensor * lab = bc.input_i32("labels", bc.n_rows(), [&b](int32_t * d) {
        memcpy(d, b.labels.data(), b.labels.size() * sizeof(int32_t));
    });
    ggml_tensor * loss = ggml_scale(ctx, ggml_sum(ctx, ggml_cross_entropy_loss_sparse(ctx, logits, lab)), (float) loss_scale);
    build_backward(g, loss);
    be.compute(g.graph(), [&] {
        bc.fill_inputs();
        set_loss_grad_one(g.graph(), loss);
    });
    float v = 0.0f;
    ggml_backend_tensor_get(loss, &v, 0, sizeof(float));
    return v;
}

static void check_batch(const Batch & b, int64_t n_vocab) {
    if (b.n_seqs <= 0 || b.n_tokens <= 0) {
        throw Error("empty batch");
    }
    const size_t n = (size_t) (b.n_seqs * b.n_tokens);
    if (b.tokens.size() != n || b.labels.size() != n) {
        throw Error("batch tokens/labels do not match n_seqs * n_tokens");
    }
    for (size_t i = 0; i < n; ++i) {
        if (b.tokens[i] < 0 || b.tokens[i] >= n_vocab || b.labels[i] >= n_vocab) {
            throw Error("batch contains a token id outside of the vocabulary");
        }
    }
}

// positions [t0, t0 + n) of every sequence of b
static Batch slice_batch(const Batch & b, int64_t t0, int64_t n) {
    Batch r;
    r.n_seqs   = b.n_seqs;
    r.n_tokens = n;
    r.tokens.resize(b.n_seqs * n);
    r.labels.resize(b.n_seqs * n);
    for (int64_t s = 0; s < b.n_seqs; ++s) {
        std::copy_n(b.tokens.begin() + s * b.n_tokens + t0, n, r.tokens.begin() + s * n);
        std::copy_n(b.labels.begin() + s * b.n_tokens + t0, n, r.labels.begin() + s * n);
    }
    return r;
}

// a batch longer than one chunk: a forward pass over the chunks stores the carried state at every chunk start, then
// the chunks are processed in reverse order, each recomputed from its carried state, with its LM head and backward
// pass; the gradients of the carried state flow from every chunk to the earlier ones
double TrainerImpl::micro_batch_chunked(const Batch & b, int64_t chunk, double loss_scale, bool backward) {
    ensure_activations(chunk, b.n_seqs);
    ensure_seq_state(b.n_tokens, b.n_seqs, chunk, backward);
    const int64_t n = seq->n_chunks;
    auto chunk_batch = [&](int64_t c) { return slice_batch(b, c * chunk, seq->chunk_tokens(c)); };

    double loss = 0.0;
    if (!backward) {
        for (int64_t c = 0; c < n; ++c) {
            const Batch bc = chunk_batch(c);
            forward_chunk(bc, c, true, true);
            loss += head(bc, loss_scale, false);
        }
        return loss;
    }

    // last chunk with a target: the chunks after it have no loss and no influence on the loss
    int64_t last = -1;
    std::vector<Batch> chunks(n);
    for (int64_t c = 0; c < n; ++c) {
        chunks[c] = chunk_batch(c);
        if (chunks[c].n_label_tokens() > 0) {
            last = c;
        }
    }
    if (last < 0) {
        return 0.0;
    }

    // forward over the chunks that the backward pass needs; the last one keeps its layer inputs
    for (int64_t c = 0; c <= last; ++c) {
        forward_chunk(chunks[c], c, c == last, c < last);
    }

    if (seq->grad_buf) {
        ggml_backend_buffer_clear(seq->grad_buf, 0);
    }
    for (int64_t c = last; c >= 0; --c) {
        if (c != last) {
            forward_chunk(chunks[c], c, true, false);
        }
        loss += head(chunks[c], loss_scale, true);
        backward_layers(chunks[c], c);
    }
    return loss;
}

double TrainerImpl::micro_batch(const Batch & b, double loss_scale, bool backward) {
    check_batch(b, m.summary.n_vocab);
    if (backward && !cfg.checkpointing) {
        return full_graph(b, loss_scale);
    }
    const int64_t chunk = chunk_len_for(b.n_tokens);
    if (chunk < b.n_tokens) {
        return micro_batch_chunked(b, chunk, loss_scale, backward);
    }
    ensure_activations(b.n_tokens, b.n_seqs);
    forward_checkpoints(b);
    const double loss = head(b, loss_scale, backward);
    if (backward) {
        backward_layers(b);
    }
    return loss;
}

double TrainerImpl::grad_norm() {
    GraphCtx g(params.size() * 6 + 64, false);
    ggml_context * ctx = g.ctx();
    ggml_tensor * total = nullptr;
    for (const auto & ps : params) {
        ggml_tensor * s = ggml_sum(ctx, ggml_sqr(ctx, ps.g));
        total = total ? ggml_add(ctx, total, s) : s;
    }
    ggml_build_forward_expand(g.graph(), total);
    be.compute(g.graph());
    float v = 0.0f;
    ggml_backend_tensor_get(total, &v, 0, sizeof(float));
    return std::sqrt((double) v);
}

void TrainerImpl::optimizer_step(double lr, double clip_scale) {
    GraphCtx g(params.size() * 6 + 64, false);
    ggml_context * ctx = g.ctx();
    ggml_tensor * hp = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 7);
    ggml_set_name(hp, "adamw_params");
    ggml_set_input(hp);
    for (const auto & ps : params) {
        ggml_tensor * gr = clip_scale != 1.0 ? ggml_scale(ctx, ps.g, (float) clip_scale) : ps.g;
        ggml_build_forward_expand(g.graph(), ggml_opt_step_adamw(ctx, ps.p, gr, ps.m, ps.v, hp));
    }
    // step has already been incremented
    const float h[7] = {
        (float) lr,
        (float) cfg.beta1,
        (float) cfg.beta2,
        (float) cfg.eps,
        (float) cfg.weight_decay,
        (float) (1.0 / (1.0 - std::pow(cfg.beta1, (double) step))),
        (float) (1.0 / (1.0 - std::pow(cfg.beta2, (double) step))),
    };
    be.compute(g.graph(), [&] { ggml_backend_tensor_set(hp, h, 0, sizeof(h)); });
}

}  // namespace detail

LrSchedule parse_lr_schedule(const std::string & s) {
    if (s == "constant") {
        return LrSchedule::Constant;
    }
    if (s == "cosine") {
        return LrSchedule::Cosine;
    }
    if (s == "linear") {
        return LrSchedule::Linear;
    }
    throw Error("unknown lr schedule '" + s + "' (expected constant, cosine or linear)");
}

const char * lr_schedule_name(LrSchedule s) {
    switch (s) {
        case LrSchedule::Constant: return "constant";
        case LrSchedule::Cosine:   return "cosine";
        case LrSchedule::Linear:   return "linear";
    }
    return "?";
}

Trainer::Trainer(BaseModel & model, LoraAdapter & adapter, const TrainConfig & config)
    : impl_(std::make_unique<detail::TrainerImpl>(model, adapter, config)) {}

Trainer::~Trainer() = default;

static int64_t total_targets(const std::vector<Batch> & batches) {
    int64_t n = 0;
    for (const auto & b : batches) {
        n += b.n_label_tokens();
    }
    return n;
}

double Trainer::compute_gradients(const std::vector<Batch> & micro_batches) {
    auto & I = *impl_;
    const int64_t n = total_targets(micro_batches);
    if (n == 0) {
        throw Error("the micro-batches contain no target tokens");
    }
    I.zero_grads();
    double loss = 0.0;
    for (const auto & b : micro_batches) {
        loss += I.micro_batch(b, 1.0 / (double) n, true);
    }
    return loss;
}

StepMetrics Trainer::step(const std::vector<Batch> & micro_batches) {
    auto & I = *impl_;
    detail::Timer timer;

    StepMetrics sm;
    sm.loss = compute_gradients(micro_batches);
    sm.grad_norm = I.grad_norm();
    if (!std::isfinite(sm.grad_norm) || !std::isfinite(sm.loss)) {
        throw Error("non-finite loss or gradient at step " + std::to_string(I.step + 1) + " (loss " +
                    std::to_string(sm.loss) + ", grad norm " + std::to_string(sm.grad_norm) + ")");
    }
    const double clip = I.cfg.grad_clip > 0.0 && sm.grad_norm > I.cfg.grad_clip ? I.cfg.grad_clip / sm.grad_norm : 1.0;
    sm.lr = lr_at(I.step);
    I.step += 1;
    I.optimizer_step(sm.lr, clip);

    sm.step = I.step;
    for (const auto & b : micro_batches) {
        sm.n_tokens += b.n_seqs * b.n_tokens;
        sm.n_targets += b.n_label_tokens();
    }
    sm.seconds = timer.seconds();
    return sm;
}

EvalMetrics Trainer::evaluate(const std::vector<Batch> & batches) {
    auto & I = *impl_;
    EvalMetrics em;
    double sum = 0.0;
    for (const auto & b : batches) {
        detail::check_batch(b, I.m.summary.n_vocab);
        if (b.n_label_tokens() == 0) {
            continue;
        }
        sum += I.micro_batch(b, 1.0, false);
        em.n_targets += b.n_label_tokens();
    }
    em.loss = em.n_targets > 0 ? sum / (double) em.n_targets : 0.0;
    return em;
}

std::vector<float> Trainer::gradient(const std::string & target, char which) const {
    for (const auto & w : impl_->lora.weights) {
        if (w.name == target) {
            ggml_tensor * p = which == 'a' ? w.a : w.b;
            ggml_tensor * g = impl_->grad_of.at(p);
            std::vector<float> out(ggml_nelements(g));
            ggml_backend_tensor_get(g, out.data(), 0, ggml_nbytes(g));
            return out;
        }
    }
    throw Error("no LoRA target named '" + target + "'");
}

int64_t Trainer::step_count() const {
    return impl_->step;
}

double Trainer::lr_at(int64_t step) const {
    const auto & c = impl_->cfg;
    if (c.warmup_steps > 0 && step < c.warmup_steps) {
        return c.lr * (double) (step + 1) / (double) c.warmup_steps;
    }
    const double lr_min = c.lr * c.min_lr_ratio;
    const int64_t decay = std::max<int64_t>(1, c.max_steps - c.warmup_steps);
    const double p = std::clamp((double) (step - c.warmup_steps) / (double) decay, 0.0, 1.0);
    switch (c.schedule) {
        case LrSchedule::Constant: return c.lr;
        case LrSchedule::Linear:   return c.lr - (c.lr - lr_min) * p;
        case LrSchedule::Cosine:   return lr_min + (c.lr - lr_min) * 0.5 * (1.0 + std::cos(M_PI * p));
    }
    return c.lr;
}

void Trainer::save_state(const std::string & path, const std::string & extra_json) const {
    const auto & I = *impl_;
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.type", "traincpp-state");
    gguf_set_val_str(g, "general.architecture", I.m.summary.arch.c_str());
    gguf_set_val_u64(g, "traincpp.step", (uint64_t) I.step);
    gguf_set_val_u32(g, "traincpp.lora.rank", (uint32_t) I.lora.config.rank);
    gguf_set_val_f32(g, "traincpp.lora.alpha", I.lora.config.alpha);
    gguf_set_val_str(g, "traincpp.extra", extra_json.c_str());

    size_t mem = ggml_tensor_overhead() * (3 * I.params.size() + 8);
    for (const auto & ps : I.params) {
        mem += 3 * (ggml_nbytes(ps.p) + 64);
    }
    ggml_init_params ip = {mem, nullptr, false};
    ggml_context * ctx = ggml_init(ip);
    for (const auto & ps : I.params) {
        for (ggml_tensor * src : {ps.p, ps.m, ps.v}) {
            ggml_tensor * dst = ggml_dup_tensor(ctx, src);
            ggml_set_name(dst, ggml_get_name(src));
            ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
            gguf_add_tensor(g, dst);
        }
    }
    const std::string tmp = path + ".tmp";
    const bool ok = gguf_write_to_file(g, tmp.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        throw Error("failed to write training state '" + path + "'");
    }
}

std::string Trainer::load_state(const std::string & path) {
    auto & I = *impl_;
    ggml_context * meta = nullptr;
    gguf_init_params gp = {false, &meta};
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        throw Error("failed to read training state '" + path + "'");
    }
    struct Guard {
        gguf_context * g;
        ggml_context * m;
        ~Guard() {
            gguf_free(g);
            ggml_free(m);
        }
    } guard{g, meta};

    const int64_t id_type = gguf_find_key(g, "general.type");
    if (id_type < 0 || std::string(gguf_get_val_str(g, id_type)) != "traincpp-state") {
        throw Error("'" + path + "' is not a traincpp training state");
    }
    for (const auto & ps : I.params) {
        for (ggml_tensor * dst : {ps.p, ps.m, ps.v}) {
            ggml_tensor * src = ggml_get_tensor(meta, ggml_get_name(dst));
            if (!src || !ggml_are_same_shape(src, dst) || src->type != dst->type) {
                throw Error("training state '" + path + "' does not match the adapter (tensor '" + ggml_get_name(dst) + "')");
            }
            ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(dst));
        }
    }
    I.step = (int64_t) gguf_get_val_u64(g, gguf_find_key(g, "traincpp.step"));
    const int64_t id_extra = gguf_find_key(g, "traincpp.extra");
    return id_extra >= 0 ? gguf_get_val_str(g, id_extra) : "{}";
}

int64_t Batch::n_label_tokens() const {
    int64_t n = 0;
    for (int32_t l : labels) {
        n += l >= 0;
    }
    return n;
}

}  // namespace tc
