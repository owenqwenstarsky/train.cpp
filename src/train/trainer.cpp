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

TrainerImpl::TrainerImpl(BaseModel & model, LoraAdapter & adapter, const TrainConfig & cfg)
    : model(model), adapter(adapter), cfg(cfg), m(model.impl()), lora(adapter.impl()), be(*m.backend), arch(*m.arch) {
    if (lora.model != &model) {
        throw Error("the adapter was created for a different model");
    }
    if (cfg.head_chunk <= 0) {
        throw Error("head_chunk must be positive");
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

void TrainerImpl::build_backward(GraphCtx & g, ggml_tensor * loss) {
    ggml_set_loss(loss);
    ggml_cgraph * gf = g.graph();
    ggml_build_forward_expand(gf, loss);

    const int n_nodes = ggml_graph_n_nodes(gf);
    std::vector<ggml_tensor *> accs(n_nodes, nullptr);
    for (int i = 0; i < n_nodes; ++i) {
        auto it = grad_of.find(ggml_graph_node(gf, i));
        if (it != grad_of.end()) {
            accs[i] = it->second;
        }
    }
    ggml_build_backward_expand(g.ctx(), gf, accs.data());
    mark_loss_grad_input(gf, loss);
}

void TrainerImpl::forward_checkpoints(const Batch & b) {
    const int64_t L = m.summary.n_layer;
    GraphCtx g(arch.layer_graph_nodes() * L + 1024, false);
    BuildCtx bc(g.ctx(), b.n_tokens, b.n_seqs, &lora.map);

    ggml_cgraph * gf = g.graph();
    ggml_tensor * x = build_embed(bc, &b);
    ggml_build_forward_expand(gf, ggml_cpy(g.ctx(), x, act->ckpt[0]));
    for (int64_t l = 0; l < L; ++l) {
        x = arch.build_layer(bc, (int) l, x);
        ggml_build_forward_expand(gf, ggml_cpy(g.ctx(), x, act->ckpt[l + 1]));
    }
    be.compute(gf, [&] { bc.fill_inputs(); });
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
                                                          ggml_tensor * dy_in, ggml_tensor * dy_out) {
    ggml_context * ctx = g.ctx();
    ggml_tensor * xin = bc.input_x;
    if (need_dx) {
        ggml_set_param(xin);
    }
    ggml_tensor * y = arch.build_layer(bc, il, xin);
    // surrogate loss whose gradient with respect to the layer inputs and parameters is the vector-Jacobian product
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, y, dy_in));
    build_backward(g, loss);

    LayerGraph res;
    res.loss = loss;
    if (need_dx) {
        res.dx = ggml_graph_get_grad(g.graph(), xin);
        ggml_build_forward_expand(g.graph(), ggml_cpy(ctx, res.dx, dy_out));
    }
    return res;
}

void TrainerImpl::backward_layers(const Batch & b) {
    const int64_t L  = m.summary.n_layer;
    const int     lo = std::max(0, lora.lowest_layer());

    int cur = 0;
    for (int64_t l = L - 1; l >= lo; --l) {
        const bool need_dx = l > lo;
        if (!need_dx && lora.weights_of_layer((int) l).empty()) {
            break;
        }
        GraphCtx g(arch.layer_graph_nodes() * 8 + 1024, true);
        BuildCtx bc(g.ctx(), b.n_tokens, b.n_seqs, &lora.map);
        ggml_tensor * x = act->ckpt[l];
        bc.input_x = alias_rows(g.ctx(), x, x->ne[0], x->ne[1], 0);
        LayerGraph lg = build_layer_backward(g, bc, (int) l, need_dx, act->dy[cur], act->dy[1 - cur]);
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

double TrainerImpl::micro_batch(const Batch & b, double loss_scale, bool backward) {
    check_batch(b, m.summary.n_vocab);
    if (backward && !cfg.checkpointing) {
        return full_graph(b, loss_scale);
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
        I.ensure_activations(b.n_tokens, b.n_seqs);
        I.forward_checkpoints(b);
        sum += I.head(b, 1.0, false);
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
