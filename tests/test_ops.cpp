// training ops one at a time: CPU against naive references, Metal against CPU

#include "doctest.h"
#include "support.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#ifdef TRAINCPP_METAL
#include "ggml-metal.h"
#endif

#include <cmath>
#include <cstring>
#include <functional>
#include <random>

using tc::tiny::TinyModelOptions;

namespace {

// a graph whose leaves get deterministic host data
struct OpGraph {
    ggml_context * ctx = nullptr;
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> data;
    uint64_t seed = 1;

    std::vector<float> uniform(int64_t n, float lo, float hi) {
        std::mt19937_64 rng(seed++);
        std::uniform_real_distribution<float> d(lo, hi);
        std::vector<float> v(n);
        for (auto & x : v) x = d(rng);
        return v;
    }

    ggml_tensor * f32(std::vector<int64_t> ne, float lo = -1.0f, float hi = 1.0f) {
        ne.resize(4, 1);
        ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
        const auto v = uniform(ggml_nelements(t), lo, hi);
        data.push_back({t, std::vector<uint8_t>((const uint8_t *) v.data(), (const uint8_t *) (v.data() + v.size()))});
        return t;
    }

    // random values converted to type; the values as seen by the kernels are returned in deq when not null
    ggml_tensor * typed(ggml_type type, std::vector<int64_t> ne, std::vector<float> * deq = nullptr) {
        ne.resize(4, 1);
        ggml_tensor * t = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
        const auto v = uniform(ggml_nelements(t), -1.0f, 1.0f);
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        const int64_t nrows = ggml_nrows(t);
        if (type == GGML_TYPE_F32) {
            memcpy(bytes.data(), v.data(), bytes.size());
        } else {
            ggml_quantize_chunk(type, v.data(), bytes.data(), 0, nrows, ne[0], nullptr);
        }
        if (deq) {
            deq->resize(v.size());
            const auto * tt = ggml_get_type_traits(type);
            if (type == GGML_TYPE_F32) {
                *deq = v;
            } else {
                for (int64_t r = 0; r < nrows; ++r) {
                    tt->to_float(bytes.data() + r * t->nb[1], deq->data() + r * ne[0], ne[0]);
                }
            }
        }
        data.push_back({t, std::move(bytes)});
        return t;
    }

    ggml_tensor * labels(std::vector<int64_t> ne, int32_t n_vocab) {
        ne.resize(3, 1);
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, ne[0], ne[1], ne[2]);
        std::mt19937_64 rng(seed++);
        std::vector<int32_t> v(ggml_nelements(t));
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = i % 5 == 3 ? -1 : (int32_t) (rng() % n_vocab);
        }
        data.push_back({t, std::vector<uint8_t>((const uint8_t *) v.data(), (const uint8_t *) (v.data() + v.size()))});
        return t;
    }
};

using Build = std::function<ggml_tensor *(OpGraph &)>;

ggml_backend_t make_backend(tc::BackendKind kind) {
    if (kind == tc::BackendKind::CPU) {
        ggml_backend_t b = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(b, 4);
        return b;
    }
#ifdef TRAINCPP_METAL
    return ggml_backend_metal_init();
#else
    return nullptr;
#endif
}

// runs the graph of build() on one backend (no CPU fallback) and returns the result as F32
std::vector<float> run(tc::BackendKind kind, const Build & build) {
    ggml_backend_t be = make_backend(kind);
    REQUIRE(be);
    OpGraph g;
    ggml_init_params ip = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
    g.ctx = ggml_init(ip);
    ggml_tensor * out = build(g);
    REQUIRE(out->type == GGML_TYPE_F32);
    const bool supported = ggml_backend_supports_op(be, out);
    CHECK_MESSAGE(supported, std::string(ggml_op_desc(out)) << " is not supported by " << std::string(ggml_backend_name(be)));
    std::vector<float> res;
    if (supported) {
        ggml_tensor * outc = ggml_is_contiguous(out) ? out : ggml_cont(g.ctx, out);
        ggml_cgraph * gf = ggml_new_graph(g.ctx);
        ggml_build_forward_expand(gf, outc);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
        REQUIRE(buf);
        for (auto & [t, bytes] : g.data) {
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        }
        REQUIRE(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS);
        res.resize(ggml_nelements(outc));
        ggml_backend_tensor_get(outc, res.data(), 0, ggml_nbytes(outc));
        ggml_backend_buffer_free(buf);
    }
    ggml_free(g.ctx);
    ggml_backend_free(be);
    return res;
}

// CPU result, compared with Metal when available
std::vector<float> run_and_compare(const Build & build, double tol) {
    auto cpu = run(tc::BackendKind::CPU, build);
    REQUIRE(!cpu.empty());
    for (float x : cpu) {
        REQUIRE(std::isfinite(x));
    }
    if (tct::have_metal() && !getenv("TRAINCPP_TEST_NO_METAL")) {
        const auto metal = run(tc::BackendKind::Metal, build);
        if (!metal.empty()) {
            REQUIRE(metal.size() == cpu.size());
            const double d = tct::rel_max_diff(metal, cpu);
            CHECK_MESSAGE(d < tol, "metal vs cpu " << d);
        }
    }
    return cpu;
}

}  // namespace

TEST_SUITE("ops") {

TEST_CASE("mul_mat_t matches a naive product for every weight type") {
    struct Shape {
        int64_t n, k, m, a2, b2;
        bool b_transposed;
    };
    const ggml_type types[] = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K,
                               GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS};
    for (ggml_type type : types) {
        const int64_t bs = ggml_blck_size(type);
        // partial tiles in every dimension, a full tile, broadcasting and a transposed b
        const std::vector<Shape> shapes = {
            {type == GGML_TYPE_F32 || type == GGML_TYPE_F16 ? 100 : bs * (bs >= 256 ? 2 : 5), 70, 45, 1, 1, false},
            {std::max<int64_t>(128, bs), 64, 64, 2, 4, false},
            {std::max<int64_t>(64, bs), 33, 17, 1, 2, true},
        };
        for (const auto & sh : shapes) {
            const std::string tn = ggml_type_name(type);
            CAPTURE(tn);
            CAPTURE(sh.n);
            CAPTURE(sh.k);
            CAPTURE(sh.m);
            CAPTURE(sh.b_transposed);
            std::vector<float> a_deq, b_val;
            const Build build = [&](OpGraph & g) {
                ggml_tensor * a = g.typed(type, {sh.n, sh.k, sh.a2}, &a_deq);
                ggml_tensor * b;
                if (sh.b_transposed) {
                    ggml_tensor * bt = g.f32({sh.m, sh.k, sh.b2});
                    b = ggml_transpose(g.ctx, bt);
                } else {
                    b = g.f32({sh.k, sh.m, sh.b2});
                }
                const auto & raw = g.data.back().second;
                b_val.assign((const float *) raw.data(), (const float *) (raw.data() + raw.size()));
                return ggml_mul_mat_t(g.ctx, a, b);
            };
            const auto cpu = run_and_compare(build, 1e-4);

            // naive: dst[i, j, p] = sum_l a[i, l, p / r2] b[l, j, p]
            std::vector<float> ref(sh.n * sh.m * sh.b2);
            const int64_t r2 = sh.b2 / sh.a2;
            for (int64_t p = 0; p < sh.b2; ++p) {
                for (int64_t j = 0; j < sh.m; ++j) {
                    for (int64_t i = 0; i < sh.n; ++i) {
                        double s = 0;
                        for (int64_t l = 0; l < sh.k; ++l) {
                            const float av = a_deq[(p / r2) * sh.n * sh.k + l * sh.n + i];
                            const float bv = sh.b_transposed ? b_val[p * sh.m * sh.k + l * sh.m + j]
                                                             : b_val[p * sh.k * sh.m + j * sh.k + l];
                            s += (double) av * bv;
                        }
                        ref[p * sh.n * sh.m + j * sh.n + i] = (float) s;
                    }
                }
            }
            CHECK(tct::rel_max_diff(cpu, ref) < 1e-5);
        }
    }
}

TEST_CASE("out_prod") {
    for (bool transposed : {false, true}) {
        CAPTURE(transposed);
        for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_Q8_0}) {
            const std::string tn = ggml_type_name(type);
            CAPTURE(tn);
            run_and_compare([&](OpGraph & g) {
                // the CPU backend broadcasts only F32 src0
                ggml_tensor * a = g.typed(type, {96, 37, type == GGML_TYPE_F32 ? 2 : 4});
                // b [m, k, ...], optionally as the transpose of a [k, m] tensor
                ggml_tensor * b = transposed ? ggml_transpose(g.ctx, g.f32({37, 50, 4})) : g.f32({50, 37, 4});
                return ggml_out_prod(g.ctx, a, b);
            }, 1e-4);
        }
    }
}

TEST_CASE("cross entropy with integer labels") {
    const auto loss = run_and_compare([](OpGraph & g) {
        ggml_tensor * x = g.f32({1000, 7, 2}, -4.0f, 4.0f);
        ggml_tensor * l = g.labels({7, 2}, 1000);
        return ggml_cross_entropy_loss_sparse(g.ctx, x, l);
    }, 1e-5);
    int n_zero = 0;
    for (float v : loss) n_zero += v == 0.0f;
    CHECK(n_zero == 3);  // rows with label -1

    run_and_compare([](OpGraph & g) {
        ggml_tensor * x  = g.f32({1000, 7, 2}, -4.0f, 4.0f);
        ggml_tensor * l  = g.labels({7, 2}, 1000);
        ggml_tensor * gr = g.f32({7, 2}, 0.1f, 1.0f);
        return ggml_cross_entropy_loss_sparse_back(g.ctx, gr, x, l);
    }, 1e-5);
}

TEST_CASE("rms_norm_back and soft_max_back") {
    for (bool permuted : {false, true}) {
        CAPTURE(permuted);
        run_and_compare([&](OpGraph & g) {
            ggml_tensor * dz = g.f32({300, 5, 3});
            ggml_tensor * x  = permuted ? ggml_permute(g.ctx, g.f32({300, 3, 5}), 0, 2, 1, 3) : g.f32({300, 5, 3});
            return ggml_rms_norm_back(g.ctx, dz, x, 1e-6f);
        }, 1e-5);
    }
    run_and_compare([](OpGraph & g) {
        ggml_tensor * dy = g.f32({77, 6, 2});
        ggml_tensor * y  = g.f32({77, 6, 2}, 0.0f, 0.1f);
        return ggml_soft_max_ext_back(g.ctx, dy, y, 0.7f, 0.0f);
    }, 1e-5);
}

TEST_CASE("sigmoid_back and silu_back on strided rows") {
    for (bool silu : {false, true}) {
        CAPTURE(silu);
        run_and_compare([&](OpGraph & g) {
            ggml_tensor * dyb = g.f32({64, 10, 3});
            ggml_tensor * xb  = g.f32({64, 10, 3}, -4.0f, 4.0f);
            // rows of 40 values out of 64
            ggml_tensor * dy = ggml_view_3d(g.ctx, dyb, 40, 10, 3, dyb->nb[1], dyb->nb[2], 8 * sizeof(float));
            ggml_tensor * x  = ggml_view_3d(g.ctx, xb, 40, 10, 3, xb->nb[1], xb->nb[2], 0);
            return silu ? ggml_silu_back(g.ctx, dy, x) : ggml_sigmoid_back(g.ctx, dy, x);
        }, 1e-6);
    }
}

TEST_CASE("repeat_back") {
    run_and_compare([](OpGraph & g) {
        ggml_tensor * src = g.f32({12, 6, 4, 2});
        ggml_tensor * shape = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, 3, 2, 4, 1);
        return ggml_repeat_back(g.ctx, src, shape);
    }, 1e-6);
}

TEST_CASE("ssm_conv_back") {
    const int64_t d = 50, n_t = 20, n_s = 2, nc = 4;
    const auto dsx = run_and_compare([&](OpGraph & g) {
        ggml_tensor * sx = g.f32({n_t + nc - 1, d, n_s});
        ggml_tensor * c  = g.f32({nc, d});
        ggml_tensor * gr = g.f32({d, n_t, n_s});
        return ggml_ssm_conv_back(g.ctx, sx, c, gr);
    }, 1e-6);
    CHECK(dsx.size() == (size_t) ((n_t + nc - 1) * d * n_s));
}

TEST_CASE("gated_delta_net_back") {
    struct Case {
        int64_t S, H_k, H_v, T, NS;
        int n_chunk;
    };
    const Case cases[] = {
        {128, 2, 4, 70, 2, 16},  // grouped value heads, partial last chunk
        {128, 2, 2, 9, 1, 64},   // one chunk, dq and dk written directly
        {64, 1, 3, 33, 1, 8},
    };
    for (const auto & c : cases) {
        CAPTURE(c.S);
        CAPTURE(c.H_v);
        CAPTURE(c.T);
        run_and_compare([&](OpGraph & g) {
            const float qs = 1.0f / std::sqrt((float) c.S);
            ggml_tensor * q  = g.f32({c.S, c.H_k, c.T, c.NS}, -qs, qs);
            ggml_tensor * k  = g.f32({c.S, c.H_k, c.T, c.NS}, -qs, qs);
            ggml_tensor * v  = g.f32({c.S, c.H_v, c.T, c.NS});
            ggml_tensor * gt = g.f32({1, c.H_v, c.T, c.NS}, -0.5f, 0.0f);
            ggml_tensor * be = g.f32({1, c.H_v, c.T, c.NS}, 0.0f, 1.0f);
            ggml_tensor * st = g.f32({c.S, c.S, c.H_v, c.NS}, -0.1f, 0.1f);
            ggml_tensor * gr = g.f32({c.S, c.H_v, c.T, c.NS});
            return ggml_gated_delta_net_back(g.ctx, q, k, v, gt, be, st, gr, nullptr, c.n_chunk, false);
        }, 1e-4);
    }
}

// L = <o, go> + <S_final, gs>: the backward with the final state gradient gs against finite differences of L in
// every input, including the initial state
TEST_CASE("gated_delta_net_back with state gradients") {
    const int64_t S = 64, H_k = 1, H_v = 2, T = 37, NS = 2;
    const int n_chunk = 16;
    const int64_t n_qk = S * H_k * T * NS, n_v = S * H_v * T * NS, n_g = H_v * T * NS, n_s = S * S * H_v * NS;

    struct In {
        ggml_tensor * t[6];  // q, k, v, g, beta, s0
        ggml_tensor * go;
        ggml_tensor * gs;
    };
    // the inputs are created in the same order in every graph so that they get the same values
    auto make = [&](OpGraph & g) {
        const float qs = 1.0f / std::sqrt((float) S);
        In in;
        in.t[0] = g.f32({S, H_k, T, NS}, -qs, qs);
        in.t[1] = g.f32({S, H_k, T, NS}, -qs, qs);
        in.t[2] = g.f32({S, H_v, T, NS});
        in.t[3] = g.f32({1, H_v, T, NS}, -0.5f, 0.0f);
        in.t[4] = g.f32({1, H_v, T, NS}, 0.0f, 1.0f);
        in.t[5] = g.f32({S, S, H_v, NS}, -0.1f, 0.1f);
        in.go   = g.f32({S, H_v, T, NS});
        in.gs   = g.f32({S, S, H_v, NS});
        return in;
    };

    const Build back = [&](OpGraph & g) {
        In in = make(g);
        return ggml_gated_delta_net_back(g.ctx, in.t[0], in.t[1], in.t[2], in.t[3], in.t[4], in.t[5], in.go, in.gs, n_chunk, true);
    };
    const auto grad = run_and_compare(back, 1e-4);
    REQUIRE((int64_t) grad.size() == 2 * n_qk + n_v + 2 * n_g + n_s);

    const int64_t offs[6] = {0, n_qk, 2 * n_qk, 2 * n_qk + n_v, 2 * n_qk + n_v + n_g, 2 * n_qk + n_v + 2 * n_g};
    const int64_t lens[6] = {n_qk, n_qk, n_v, n_g, n_g, n_s};
    const char *  names[6] = {"q", "k", "v", "g", "beta", "state"};
    for (int j = 0; j < 6; ++j) {
        CAPTURE(names[j]);
        // L with input j moved by h along a random direction (the last tensor created, so the inputs keep their values)
        auto loss_at = [&](float h) {
            const auto r = run(tc::BackendKind::CPU, [&](OpGraph & g) {
                In in = make(g);
                ggml_tensor * dir = g.f32({in.t[j]->ne[0], in.t[j]->ne[1], in.t[j]->ne[2], in.t[j]->ne[3]});
                ggml_tensor * x[6];
                for (int i = 0; i < 6; ++i) x[i] = in.t[i];
                x[j] = ggml_add(g.ctx, in.t[j], ggml_scale(g.ctx, dir, h));
                ggml_tensor * res = ggml_gated_delta_net_ext(g.ctx, x[0], x[1], x[2], x[3], x[4], x[5], nullptr, nullptr, nullptr,
                                                             nullptr, false);
                const size_t es = sizeof(float);
                ggml_tensor * o  = ggml_view_4d(g.ctx, res, S, H_v, T, NS, es * S, es * S * H_v, es * S * H_v * T, 0);
                ggml_tensor * sf = ggml_view_4d(g.ctx, res, S, S, H_v, NS, es * S, es * S * S, es * S * S * H_v, es * n_v);
                return ggml_add(g.ctx, ggml_sum(g.ctx, ggml_mul(g.ctx, o, in.go)), ggml_sum(g.ctx, ggml_mul(g.ctx, sf, in.gs)));
            });
            REQUIRE(r.size() == 1);
            return (double) r[0];
        };
        // the direction as created in loss_at
        const auto dir = run(tc::BackendKind::CPU, [&](OpGraph & g) {
            In in = make(g);
            return g.f32({in.t[j]->ne[0], in.t[j]->ne[1], in.t[j]->ne[2], in.t[j]->ne[3]});
        });
        REQUIRE((int64_t) dir.size() == lens[j]);
        double gd = 0.0;
        for (int64_t i = 0; i < lens[j]; ++i) gd += (double) grad[offs[j] + i] * dir[i];

        const float h = 1e-2f;
        const double f1 = (loss_at(h) - loss_at(-h)) / (2.0 * h);
        const double f2 = (loss_at(h / 2) - loss_at(-h / 2)) / h;
        const double fd = (4.0 * f2 - f1) / 3.0;
        CAPTURE(gd);
        CAPTURE(fd);
        CHECK(std::fabs(fd - gd) <= 1e-2 * std::fabs(gd) + 3e-4);
    }
}

// the view backward accumulates into rows of [head_dim * 2 * n_head] values, longer than one threadgroup
TEST_CASE("acc and set with rows longer than a threadgroup") {
    for (int64_t n : {1024, 2048, 5000}) {
        CAPTURE(n);
        run_and_compare([&](OpGraph & g) {
            ggml_tensor * base = g.f32({n, 20});
            ggml_tensor * src  = g.f32({n / 8, 4, 20});
            return ggml_acc(g.ctx, base, src, (n / 4) * sizeof(float), base->nb[1], ggml_nbytes(base), 0);
        }, 1e-6);
        run_and_compare([&](OpGraph & g) {
            ggml_tensor * base = g.f32({n, 20});
            ggml_tensor * src  = g.f32({n / 8, 4, 20});
            return ggml_set(g.ctx, base, src, (n / 4) * sizeof(float), base->nb[1], ggml_nbytes(base), sizeof(float));
        }, 1e-6);
    }
}

TEST_CASE("the training graph runs entirely on Metal") {
    if (!tct::have_metal() || getenv("TRAINCPP_TEST_NO_METAL")) {
        return;
    }
    for (bool fused : {false, true}) {
        CAPTURE(fused);
        for (ggml_type wt : {GGML_TYPE_F32, GGML_TYPE_Q4_K}) {
            TinyModelOptions o;
            o.fused_attn_qkv = fused;
            o.fused_ssm = fused;
            o.tied_output = !fused;
            o.weight_type = wt;
            auto model = tct::load(tct::tiny_model(o), tc::BackendKind::Metal);
            auto ad = tc::LoraAdapter::create(*model, {});
            const auto res = tc::audit_training_graph(*model, *ad, 2, 40);
            CHECK(res.n_nodes > 0);
            for (const auto & u : res.unsupported) {
                FAIL_CHECK("unsupported on Metal: " << u);
            }
        }
    }
}

}  // TEST_SUITE
