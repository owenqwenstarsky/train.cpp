#include "train/trainer_impl.h"

#include <set>

namespace tc {

namespace {

bool op_is_empty(ggml_op op) {
    return op == GGML_OP_NONE || op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE ||
           op == GGML_OP_TRANSPOSE;
}

void audit_graph(const detail::Backend & be, ggml_cgraph * gf, AuditResult & res, std::set<std::string> & seen) {
    const int n = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n; ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (op_is_empty(node->op)) {
            continue;
        }
        res.n_nodes++;
        if (!be.supports_op(node)) {
            std::string op = ggml_op_desc(node);
            std::string types = ggml_type_name(node->type);
            for (int j = 0; j < GGML_MAX_SRC && node->src[j]; ++j) {
                types += std::string(j == 0 ? " <- " : ", ") + ggml_type_name(node->src[j]->type);
            }
            const std::string key = op + " (" + types + ")";
            if (seen.insert(key).second) {
                res.unsupported.push_back(key + " e.g. '" + ggml_get_name(node) + "'");
            }
        }
    }
}

}  // namespace

AuditResult audit_training_graph(BaseModel & model, LoraAdapter & adapter, int64_t n_seqs, int64_t n_tokens) {
    TrainConfig cfg;
    detail::TrainerImpl I(model, adapter, cfg);
    I.ensure_activations(n_tokens, n_seqs);

    AuditResult res;
    std::set<std::string> seen;
    const int64_t L = model.summary().n_layer;

    // forward of all layers
    {
        detail::GraphCtx g(I.arch.layer_graph_nodes() * L + 1024, false);
        detail::BuildCtx bc(g.ctx(), n_tokens, n_seqs, &I.lora.map);
        ggml_tensor * x = I.build_embed(bc, nullptr);
        for (int64_t l = 0; l < L; ++l) {
            x = I.arch.build_layer(bc, (int) l, x);
        }
        ggml_build_forward_expand(g.graph(), x);
        audit_graph(I.be, g.graph(), res, seen);
    }

    // backward of every layer
    for (int64_t l = 0; l < L; ++l) {
        detail::GraphCtx g(I.arch.layer_graph_nodes() * 8 + 1024, true);
        detail::BuildCtx bc(g.ctx(), n_tokens, n_seqs, &I.lora.map);
        ggml_tensor * x = I.act->ckpt[l];
        bc.input_x = detail::alias_rows(g.ctx(), x, x->ne[0], x->ne[1], 0);
        I.build_layer_backward(g, bc, (int) l, true, I.act->dy[0], I.act->dy[1]);
        audit_graph(I.be, g.graph(), res, seen);
    }

    // the middle one of three chunks: forward and backward with the carried state of the earlier chunks as input and
    // the state for the later chunks as output
    {
        I.ensure_seq_state(3 * n_tokens, n_seqs, n_tokens, true);
        {
            detail::GraphCtx g(I.arch.layer_graph_nodes() * L + 1024, false);
            detail::BuildCtx bc(g.ctx(), n_tokens, n_seqs, &I.lora.map);
            bc.chunked = true;
            bc.pos0    = n_tokens;
            I.build_forward(g, bc, nullptr, 1, true, true);
            audit_graph(I.be, g.graph(), res, seen);
        }
        const int lo = std::max(0, I.lora.lowest_layer());
        for (int64_t l = L - 1; l >= lo; --l) {
            detail::GraphCtx g(I.arch.layer_graph_nodes() * 8 + 1024, true);
            detail::BuildCtx bc(g.ctx(), n_tokens, n_seqs, &I.lora.map);
            bc.chunked = true;
            bc.pos0    = n_tokens;
            ggml_tensor * x = I.act->ckpt[l];
            bc.input_x = detail::alias_rows(g.ctx(), x, x->ne[0], x->ne[1], 0);
            I.build_layer_backward(g, bc, (int) l, l > lo, I.act->dy[0], I.act->dy[1], 1);
            audit_graph(I.be, g.graph(), res, seen);
        }
    }

    // LM head with backward
    {
        const int64_t nr = std::min<int64_t>(cfg.head_chunk, n_tokens * n_seqs);
        detail::GraphCtx g(1024, true);
        detail::BuildCtx bc(g.ctx(), nr, 1, nullptr);
        ggml_tensor * xl = I.act->ckpt[L];
        bc.input_x = detail::alias_rows(g.ctx(), xl, xl->ne[0], nr, 0);
        ggml_tensor * dx = ggml_view_2d(g.ctx(), I.act->dy[0], xl->ne[0], nr, I.act->dy[0]->nb[1], 0);
        I.build_head_chunk(g, bc, nr, nullptr, 1.0, true, dx);
        audit_graph(I.be, g.graph(), res, seen);
    }

    // optimizer
    {
        detail::GraphCtx g(I.params.size() * 8 + 64, false);
        ggml_tensor * hp = ggml_new_tensor_1d(g.ctx(), GGML_TYPE_F32, 7);
        for (const auto & ps : I.params) {
            ggml_build_forward_expand(g.graph(), ggml_opt_step_adamw(g.ctx(), ps.p, ggml_scale(g.ctx(), ps.g, 0.5f), ps.m, ps.v, hp));
            ggml_build_forward_expand(g.graph(), ggml_sum(g.ctx(), ggml_sqr(g.ctx(), ps.g)));
        }
        audit_graph(I.be, g.graph(), res, seen);
    }
    return res;
}

}  // namespace tc
