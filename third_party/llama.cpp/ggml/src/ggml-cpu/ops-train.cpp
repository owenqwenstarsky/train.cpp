// CPU kernels for training ops: mul_mat_t, ssm_conv_back, gated_delta_net_back, cross_entropy_loss_sparse(_back)

#include "ops.h"

#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "simd-gemm.h"
#include "vec.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

// ggml_compute_forward_mul_mat_t
//
// dst[i, j] = sum_l src0[i, l] * src1[l, j]
// rows of src0 are converted to F32 in tiles of GGML_MUL_MAT_T_KT rows that all threads share,
// each thread then multiplies its own range of dst columns (j) with the tile

size_t ggml_compute_forward_mul_mat_t_wsize(const struct ggml_tensor * dst, int n_tasks) {
    const struct ggml_tensor * src0 = dst->src[0];
    const int64_t n  = src0->ne[0];
    const int64_t m  = dst->ne[1];
    const int64_t mt = (m + n_tasks - 1) / n_tasks;
    return sizeof(float) * (GGML_MUL_MAT_T_KT * n + n_tasks * (mt * GGML_MUL_MAT_T_KT + CACHE_LINE_SIZE_F32)) + CACHE_LINE_SIZE;
}

void ggml_compute_forward_mul_mat_t(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS;

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(ne0 == ne00 && ne1 == ne11 && ne2 == ne12 && ne3 == ne13);
    GGML_ASSERT(ne01 == ne10);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t n  = ne00;
    const int64_t k  = ne01;
    const int64_t m  = ne1;
    const int64_t KT = GGML_MUL_MAT_T_KT;

    const int64_t mt = (m + nth - 1) / nth;
    const int64_t j0 = std::min(m, mt * ith);
    const int64_t j1 = std::min(m, j0 + mt);

    const enum ggml_type type0 = src0->type;
    const bool is_f32_cont = type0 == GGML_TYPE_F32 && nb00 == sizeof(float) && nb01 == n * sizeof(float);
    ggml_to_float_t const to_float = ggml_get_type_traits(type0)->to_float;
    if (ggml_is_quantized(type0)) {
        GGML_ASSERT(nb00 == ggml_type_size(type0));
    }

    float * btile = (float *) params->wdata;
    float * atile = btile + KT * n + ith * (mt * KT + CACHE_LINE_SIZE_F32);

    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    for (int64_t i3 = 0; i3 < ne3; ++i3) {
        for (int64_t i2 = 0; i2 < ne2; ++i2) {
            const int64_t i02 = i2 / r2;
            const int64_t i03 = i3 / r3;

            const char * a_base = (const char *) src0->data + i02 * nb02 + i03 * nb03;

            for (int64_t j = j0; j < j1; ++j) {
                float * d = (float *) ((char *) dst->data + j * nb1 + i2 * nb2 + i3 * nb3);
                memset(d, 0, n * sizeof(float));
            }

            for (int64_t l0 = 0; l0 < k; l0 += KT) {
                const int64_t kt = std::min(KT, k - l0);

                const float * B = nullptr;
                if (is_f32_cont) {
                    B = (const float *) (a_base + l0 * nb01);
                } else {
                    // threads convert disjoint rows of the tile
                    for (int64_t l = ith; l < kt; l += nth) {
                        const char * row = a_base + (l0 + l) * nb01;
                        float * out = btile + l * n;
                        if (type0 == GGML_TYPE_F32) {
                            for (int64_t i = 0; i < n; ++i) {
                                out[i] = *(const float *) (row + i * nb00);
                            }
                        } else if (type0 == GGML_TYPE_F16 && nb00 != sizeof(ggml_fp16_t)) {
                            for (int64_t i = 0; i < n; ++i) {
                                out[i] = GGML_CPU_FP16_TO_FP32(*(const ggml_fp16_t *) (row + i * nb00));
                            }
                        } else {
                            to_float(row, out, n);
                        }
                    }
                    ggml_barrier(params->threadpool);
                    B = btile;
                }

                if (j1 > j0) {
                    // A[jj][l] = src1[l0 + l, j0 + jj]
                    for (int64_t jj = 0; jj < j1 - j0; ++jj) {
                        const char * col = (const char *) src1->data + (j0 + jj) * nb11 + i2 * nb12 + i3 * nb13 + l0 * nb10;
                        float * a = atile + jj * kt;
                        if (nb10 == sizeof(float)) {
                            memcpy(a, col, kt * sizeof(float));
                        } else {
                            for (int64_t l = 0; l < kt; ++l) {
                                a[l] = *(const float *) (col + l * nb10);
                            }
                        }
                    }

                    float * C = (float *) ((char *) dst->data + j0 * nb1 + i2 * nb2 + i3 * nb3);
                    if (nb1 == n * sizeof(float)) {
                        simd_gemm(C, atile, B, (int) (j1 - j0), (int) kt, (int) n);
                    } else {
                        for (int64_t jj = 0; jj < j1 - j0; ++jj) {
                            float * c = (float *) ((char *) dst->data + (j0 + jj) * nb1 + i2 * nb2 + i3 * nb3);
                            simd_gemm(c, atile + jj * kt, B, 1, (int) kt, (int) n);
                        }
                    }
                }

                if (!is_f32_cont) {
                    // the tile is overwritten in the next iteration
                    ggml_barrier(params->threadpool);
                }
            }
        }
    }
}

// ggml_compute_forward_ssm_conv_back
//
// dsx[t', c, s] = sum_j grad[c, t' - j, s] * w[j, c] for 0 <= t' - j < n_t

void ggml_compute_forward_ssm_conv_back(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {
    const struct ggml_tensor * sx   = dst->src[0];
    const struct ggml_tensor * c    = dst->src[1];
    const struct ggml_tensor * grad = dst->src[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nc  = c->ne[0];
    const int64_t ncs = sx->ne[0];
    const int64_t nr  = sx->ne[1];
    const int64_t n_t = grad->ne[1];
    const int64_t n_s = grad->ne[2];

    GGML_ASSERT(c->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] == sizeof(float));

    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    for (int64_t i3 = 0; i3 < n_s; ++i3) {
        for (int64_t ir = ir0; ir < ir1; ++ir) {
            const float * w = (const float *) ((const char *) c->data + ir * c->nb[1]);
            float * d = (float *) ((char *) dst->data + ir * dst->nb[1] + i3 * dst->nb[2]);
            for (int64_t tp = 0; tp < ncs; ++tp) {
                float sum = 0.0f;
                for (int64_t j = 0; j < nc; ++j) {
                    const int64_t t = tp - j;
                    if (t >= 0 && t < n_t) {
                        sum += *(const float *) ((const char *) grad->data + ir * grad->nb[0] + t * grad->nb[1] + i3 * grad->nb[2]) * w[j];
                    }
                }
                d[tp] = sum;
            }
        }
    }
}

// ggml_compute_forward_gated_delta_net_back
//
// per value head, with S the [S_k, S_v] state and s = 1/sqrt(S_v):
//   P = exp(g) S_prev, u = P^T k, d = beta (v - u), S = P + k d^T, o = s S^T q
// the state of every n_chunk-th token is kept, the states inside a chunk are recomputed during the backward pass
// states use the same transposed layout as the forward kernel: M[j*S_v + i] = S[i][j]

size_t ggml_compute_forward_gated_delta_net_back_wsize(const struct ggml_tensor * dst, int n_tasks) {
    const int64_t S_v      = dst->src[2]->ne[0];
    const int64_t n_tokens = dst->src[2]->ne[2];
    const int64_t C        = ggml_get_op_params_i32(dst, 0);
    const int64_t n_ck     = (n_tokens + C - 1) / C;
    const int64_t per_thread = (n_ck + C + 1) * S_v * S_v + 4 * S_v + CACHE_LINE_SIZE_F32;
    return sizeof(float) * per_thread * n_tasks;
}

void ggml_compute_forward_gated_delta_net_back(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {
    const struct ggml_tensor * src_q     = dst->src[0];
    const struct ggml_tensor * src_k     = dst->src[1];
    const struct ggml_tensor * src_v     = dst->src[2];
    const struct ggml_tensor * src_g     = dst->src[3];
    const struct ggml_tensor * src_beta  = dst->src[4];
    const struct ggml_tensor * src_state = dst->src[5];
    const struct ggml_tensor * src_grad  = dst->src[6];
    const struct ggml_tensor * src_gs    = dst->src[7];  // gradient of the final state, optional

    const int64_t S   = src_v->ne[0];
    const int64_t H_v = src_v->ne[1];
    const int64_t T   = src_v->ne[2];
    const int64_t NS  = src_v->ne[3];
    const int64_t H_k = src_q->ne[1];
    const int64_t C   = ggml_get_op_params_i32(dst, 0);
    const int64_t n_ck = (T + C - 1) / C;
    const int64_t r   = H_v / H_k;
    const bool need_dstate = ggml_get_op_params_i32(dst, 1) != 0;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_is_contiguous_rows(src_grad));
    GGML_ASSERT(ggml_is_contiguous(src_state));
    GGML_ASSERT(src_gs == nullptr || ggml_is_contiguous(src_gs));

    const float scale = 1.0f / sqrtf((float) S);

    float * dq_base = (float *) dst->data;
    float * dk_base = dq_base + S * H_k * T * NS;
    float * dv_base = dk_base + S * H_k * T * NS;
    float * dg_base = dv_base + S * H_v * T * NS;
    float * db_base = dg_base + H_v * T * NS;
    float * ds_base = db_base + H_v * T * NS;  // gradient of the initial state, when need_dstate

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t per_thread = (n_ck + C + 1) * S * S + 4 * S + CACHE_LINE_SIZE_F32;
    float * ck   = (float *) params->wdata + ith * per_thread;
    float * cs   = ck + n_ck * S * S;
    float * dSM  = cs + C * S * S;
    float * u    = dSM + S * S;
    float * dl   = u + S;
    float * dd   = dl + S;
    float * dqa  = dd + S;

    const int64_t state_seq_stride = src_state->nb[3] / sizeof(float);

    auto ptr_q = [&](int64_t ih, int64_t t, int64_t s) {
        return (const float *) ((const char *) src_q->data + ih * src_q->nb[1] + t * src_q->nb[2] + s * src_q->nb[3]);
    };
    auto ptr_k = [&](int64_t ih, int64_t t, int64_t s) {
        return (const float *) ((const char *) src_k->data + ih * src_k->nb[1] + t * src_k->nb[2] + s * src_k->nb[3]);
    };
    auto ptr_v = [&](int64_t ih, int64_t t, int64_t s) {
        return (const float *) ((const char *) src_v->data + ih * src_v->nb[1] + t * src_v->nb[2] + s * src_v->nb[3]);
    };
    auto ptr_do = [&](int64_t ih, int64_t t, int64_t s) {
        return (const float *) ((const char *) src_grad->data + ih * src_grad->nb[1] + t * src_grad->nb[2] + s * src_grad->nb[3]);
    };
    auto val_g = [&](int64_t ih, int64_t t, int64_t s) {
        return *(const float *) ((const char *) src_g->data + ih * src_g->nb[1] + t * src_g->nb[2] + s * src_g->nb[3]);
    };
    auto val_b = [&](int64_t ih, int64_t t, int64_t s) {
        return *(const float *) ((const char *) src_beta->data + ih * src_beta->nb[1] + t * src_beta->nb[2] + s * src_beta->nb[3]);
    };

    // one step of the forward recurrence on M in place
    auto step = [&](float * M, int64_t iv, int64_t ik, int64_t t, int64_t s) {
        const float * k_d = ptr_k(ik, t, s);
        const float * v_d = ptr_v(iv, t, s);
        const float a  = expf(val_g(iv, t, s));
        const float be = val_b(iv, t, s);
        for (int64_t j = 0; j < S; ++j) {
            float * row = M + j * S;
            float sum = 0.0f;
            for (int64_t i = 0; i < S; ++i) {
                row[i] *= a;
                sum += row[i] * k_d[i];
            }
            const float d = be * (v_d[j] - sum);
            for (int64_t i = 0; i < S; ++i) {
                row[i] += k_d[i] * d;
            }
        }
    };

    // work items are (key head, sequence) pairs so that dq and dk have a single writer
    const int64_t n_items = H_k * NS;
    for (int64_t item = ith; item < n_items; item += nth) {
        const int64_t ik = item % H_k;
        const int64_t s  = item / H_k;

        for (int64_t t = 0; t < T; ++t) {
            memset(dq_base + S * (ik + H_k * (t + T * s)), 0, S * sizeof(float));
            memset(dk_base + S * (ik + H_k * (t + T * s)), 0, S * sizeof(float));
        }

        for (int64_t rr = 0; rr < r; ++rr) {
            const int64_t iv = rr * H_k + ik;

            // forward pass, keep checkpoints
            float * W = cs;
            memcpy(W, (const float *) src_state->data + s * state_seq_stride + iv * S * S, S * S * sizeof(float));
            for (int64_t t = 0; t < T; ++t) {
                if (t % C == 0) {
                    memcpy(ck + (t / C) * S * S, W, S * S * sizeof(float));
                }
                step(W, iv, ik, t, s);
            }

            // gradient of the state after the last token
            if (src_gs) {
                memcpy(dSM, (const float *) src_gs->data + (s * H_v + iv) * S * S, S * S * sizeof(float));
            } else {
                memset(dSM, 0, S * S * sizeof(float));
            }

            for (int64_t c = n_ck - 1; c >= 0; --c) {
                const int64_t t0 = c * C;
                const int64_t t1 = std::min(T, t0 + C);

                // cs[tt] = state before token t0 + tt
                memcpy(cs, ck + c * S * S, S * S * sizeof(float));
                for (int64_t t = t0; t < t1 - 1; ++t) {
                    float * next = cs + (t - t0 + 1) * S * S;
                    memcpy(next, cs + (t - t0) * S * S, S * S * sizeof(float));
                    step(next, iv, ik, t, s);
                }

                for (int64_t t = t1 - 1; t >= t0; --t) {
                    const float * Mp  = cs + (t - t0) * S * S;
                    const float * q_d = ptr_q(ik, t, s);
                    const float * k_d = ptr_k(ik, t, s);
                    const float * v_d = ptr_v(iv, t, s);
                    const float * o_d = ptr_do(iv, t, s);
                    const float a  = expf(val_g(iv, t, s));
                    const float be = val_b(iv, t, s);

                    float * dq = dq_base + S * (ik + H_k * (t + T * s));
                    float * dk = dk_base + S * (ik + H_k * (t + T * s));
                    float * dv = dv_base + S * (iv + H_v * (t + T * s));

                    // u[j] = sum_i P[i][j] k[i], d[j] = beta (v[j] - u[j])
                    for (int64_t j = 0; j < S; ++j) {
                        const float * row = Mp + j * S;
                        float sum = 0.0f;
                        for (int64_t i = 0; i < S; ++i) {
                            sum += row[i] * k_d[i];
                        }
                        u[j]  = a * sum;
                        dl[j] = be * (v_d[j] - u[j]);
                    }

                    // dq[i] += s * sum_j (a Mp[j][i] + d[j] k[i]) do[j]
                    float sum_dd = 0.0f;
                    memset(dqa, 0, S * sizeof(float));
                    for (int64_t j = 0; j < S; ++j) {
                        const float * row = Mp + j * S;
                        const float w = o_d[j];
                        for (int64_t i = 0; i < S; ++i) {
                            dqa[i] += w * row[i];
                        }
                        sum_dd += w * dl[j];
                    }
                    for (int64_t i = 0; i < S; ++i) {
                        dq[i] += scale * (a * dqa[i] + sum_dd * k_d[i]);
                    }

                    // dS' = dS + s q do^T, then the gradient of d
                    float dbeta = 0.0f;
                    for (int64_t j = 0; j < S; ++j) {
                        float * drow = dSM + j * S;
                        const float w = scale * o_d[j];
                        float sum = 0.0f;
                        for (int64_t i = 0; i < S; ++i) {
                            drow[i] += w * q_d[i];
                            sum += drow[i] * k_d[i];
                            dk[i] += drow[i] * dl[j];
                        }
                        dd[j] = sum;
                        dbeta += sum * (v_d[j] - u[j]);
                        dv[j] = be * sum;
                    }

                    // dP = dS' + k du^T with du = -beta dd, dk += P du, dg = <dP, P>, dS = a dP
                    float dgv = 0.0f;
                    for (int64_t j = 0; j < S; ++j) {
                        float * drow = dSM + j * S;
                        const float * row = Mp + j * S;
                        const float du = -be * dd[j];
                        float sum = 0.0f;
                        for (int64_t i = 0; i < S; ++i) {
                            const float p = a * row[i];
                            dk[i] += p * du;
                            drow[i] += k_d[i] * du;
                            sum += drow[i] * p;
                            drow[i] *= a;
                        }
                        dgv += sum;
                    }

                    dg_base[iv + H_v * (t + T * s)] = dgv;
                    db_base[iv + H_v * (t + T * s)] = dbeta;
                }
            }

            // dSM is now the gradient of the state before the first token
            if (need_dstate) {
                memcpy(ds_base + (s * H_v + iv) * S * S, dSM, S * S * sizeof(float));
            }
        }
    }
}

// ggml_compute_forward_cross_entropy_loss_sparse

void ggml_compute_forward_cross_entropy_loss_sparse(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {
    const struct ggml_tensor * logits = dst->src[0];
    const struct ggml_tensor * labels = dst->src[1];

    const int64_t nv = logits->ne[0];
    const int64_t nr = ggml_nrows(logits);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i1 = ir % logits->ne[1];
        const int64_t i2 = (ir / logits->ne[1]) % logits->ne[2];
        const int64_t i3 = ir / (logits->ne[1] * logits->ne[2]);

        const float * x = (const float *) ((const char *) logits->data + i1 * logits->nb[1] + i2 * logits->nb[2] + i3 * logits->nb[3]);
        const int32_t label = *(const int32_t *) ((const char *) labels->data + i1 * labels->nb[0] + i2 * labels->nb[1] + i3 * labels->nb[2]);
        float * d = (float *) ((char *) dst->data + i1 * dst->nb[0] + i2 * dst->nb[1] + i3 * dst->nb[2]);

        if (label < 0) {
            *d = 0.0f;
            continue;
        }
        GGML_ASSERT(label < nv);

        float mx = -INFINITY;
        for (int64_t i = 0; i < nv; ++i) {
            mx = std::max(mx, x[i]);
        }
        ggml_float sum = 0.0;
        for (int64_t i = 0; i < nv; ++i) {
            sum += (ggml_float) expf(x[i] - mx);
        }
        *d = (float) (log(sum) + mx - x[label]);
    }
}

void ggml_compute_forward_cross_entropy_loss_sparse_back(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {
    const struct ggml_tensor * grad   = dst->src[0];
    const struct ggml_tensor * logits = dst->src[1];
    const struct ggml_tensor * labels = dst->src[2];

    GGML_ASSERT(ggml_is_contiguous(grad));

    const int64_t nv = logits->ne[0];
    const int64_t nr = ggml_nrows(logits);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t dr  = (nr + nth - 1) / nth;
    const int64_t ir0 = dr * ith;
    const int64_t ir1 = std::min(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i1 = ir % logits->ne[1];
        const int64_t i2 = (ir / logits->ne[1]) % logits->ne[2];
        const int64_t i3 = ir / (logits->ne[1] * logits->ne[2]);

        const float * x = (const float *) ((const char *) logits->data + i1 * logits->nb[1] + i2 * logits->nb[2] + i3 * logits->nb[3]);
        const int32_t label = *(const int32_t *) ((const char *) labels->data + i1 * labels->nb[0] + i2 * labels->nb[1] + i3 * labels->nb[2]);
        float * d = (float *) ((char *) dst->data + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);

        if (label < 0) {
            memset(d, 0, nv * sizeof(float));
            continue;
        }

        const float gr = ((const float *) grad->data)[ir];

        float mx = -INFINITY;
        for (int64_t i = 0; i < nv; ++i) {
            mx = std::max(mx, x[i]);
        }
        ggml_float sum = 0.0;
        for (int64_t i = 0; i < nv; ++i) {
            const float e = expf(x[i] - mx);
            d[i] = e;
            sum += (ggml_float) e;
        }
        const float f = gr / (float) sum;
        for (int64_t i = 0; i < nv; ++i) {
            d[i] *= f;
        }
        d[label] -= gr;
    }
}
