#include "common.h"
#include "dequantize.h"

// kernels for training: mul_mat_t, out_prod, gated_delta_net_back, rms_norm_back, soft_max_back,
// sigmoid_back / silu_back with strided rows, repeat_back, ssm_conv_back and cross_entropy_loss_sparse(_back)

static inline float tc_reduce_sum(float v, threadgroup float * buf, ushort tiisg, ushort sgitg, ushort nsg) {
    v = simd_sum(v);
    if (nsg > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            buf[sgitg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = tiisg < nsg ? buf[tiisg] : 0.0f;
        v = simd_sum(v);
    }
    return v;
}

static inline float tc_reduce_max(float v, threadgroup float * buf, ushort tiisg, ushort sgitg, ushort nsg) {
    v = simd_max(v);
    if (nsg > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            buf[sgitg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = tiisg < nsg ? buf[tiisg] : -INFINITY;
        v = simd_max(v);
    }
    return v;
}

//
// dst[n, m] = sum_k A[n, k] B[k, m]
//
// A is src0 with rows along k: A[n, k] is element n of row k (any type with a dequantize function)
// B is F32 with arbitrary strides: B[k, m] at k*bk + m*bm
// tiles of 64 (n) x 32 (m), 32 values of k per iteration, 4 simdgroups of 32 (n) x 16 (m) each
//

#define MMT_NR0 64
#define MMT_NR1 32
#define MMT_NK  32

template<typename TE, typename block_q, short nl, void (*deq)(device const block_q *, short, thread float4x4 &), bool ELEM>
kernel void kernel_mul_mat_t_impl(
        constant ggml_metal_kargs_mul_mat_t & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup float * sa = (threadgroup float *) shmem;            // [NR0][NK]
    threadgroup float * sb = sa + MMT_NR0*MMT_NK;                     // [NK][NR1]

    const int m0 = tgpig.x*MMT_NR1;
    const int n0 = tgpig.y*MMT_NR0;
    const int i2 = tgpig.z % args.ne2;
    const int i3 = tgpig.z / args.ne2;

    device const char * a_plane = src0 + (i2/args.r2)*args.nb02 + (i3/args.r3)*args.nb03;
    device const char * b_plane = src1 + i2*args.nb12 + i3*args.nb13;

    // A loads: one row k, 16 consecutive values of n per thread
    const short ak = tiitg/4;
    const short an = (tiitg%4)*16;

    // B loads: one column m, 8 consecutive values of k per thread
    const short bmi = tiitg%32;
    const short bki = (tiitg/32)*8;

    // this simdgroup computes rows sn..sn+31 and columns sm..sm+15 of the tile
    const short sn = (sgitg%2)*32;
    const short sm = (sgitg/2)*16;

    simdgroup_float8x8 mc[4][2];
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        FOR_UNROLL (short j = 0; j < 2; ++j) {
            mc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    for (int k0 = 0; k0 < args.ne01; k0 += MMT_NK) {
        float4x4 ta = float4x4(0.0f);

        const int kr = k0 + ak;
        const int nn = n0 + an;
        if (kr < args.ne01 && nn < args.ne00) {
            device const char * row = a_plane + (uint64_t) kr*args.nb01;
            if (ELEM) {
                for (short i = 0; i < 16; ++i) {
                    ta[i/4][i%4] = nn + i < args.ne00 ? (float) *(device const TE *) (row + (uint64_t) (nn + i)*args.nb00) : 0.0f;
                }
            } else {
                // ne00 is a multiple of 16 for block types
                const int g = nn/16;
                deq((device const block_q *) row + g/nl, g%nl, ta);
            }
        }

        float tb[8];
        {
            const int mm = m0 + bmi;
            for (short i = 0; i < 8; ++i) {
                const int kk = k0 + bki + i;
                tb[i] = (kk < args.ne01 && mm < args.ne1) ? *(device const float *) (b_plane + (uint64_t) kk*args.bk + (uint64_t) mm*args.bm) : 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short i = 0; i < 16; ++i) {
            sa[(an + i)*MMT_NK + ak] = ta[i/4][i%4];
        }
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            sb[(bki + i)*MMT_NR1 + bmi] = tb[i];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short kk = 0; kk < MMT_NK; kk += 8) {
            simdgroup_float8x8 ma[4];
            simdgroup_float8x8 mb[2];
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], sa + (sn + 8*i)*MMT_NK + kk, MMT_NK);
            }
            FOR_UNROLL (short j = 0; j < 2; ++j) {
                simdgroup_load(mb[j], sb + kk*MMT_NR1 + sm + 8*j, MMT_NR1);
            }
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                FOR_UNROLL (short j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(mc[i][j], ma[i], mb[j], mc[i][j]);
                }
            }
        }
    }

    // dst[n, m] at n*4 + m*nb1, i.e. the transpose of the tile in memory
    device char * d_plane = dst + i2*args.nb2 + i3*args.nb3;
    const uint64_t ld = args.nb1/sizeof(float);

    if (n0 + MMT_NR0 <= args.ne00 && m0 + MMT_NR1 <= args.ne1) {
        device float * d = (device float *) d_plane;
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            FOR_UNROLL (short j = 0; j < 2; ++j) {
                simdgroup_store(mc[i][j], d + (uint64_t) (m0 + sm + 8*j)*ld + (n0 + sn + 8*i), ld, ulong2(0, 0), true);
            }
        }
    } else {
        threadgroup float * st = sa; // [NR1][NR0]

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short i = 0; i < 4; ++i) {
            FOR_UNROLL (short j = 0; j < 2; ++j) {
                simdgroup_store(mc[i][j], st + (sm + 8*j)*MMT_NR0 + sn + 8*i, MMT_NR0, ulong2(0, 0), true);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short idx = tiitg; idx < MMT_NR0*MMT_NR1; idx += 128) {
            const int mm = m0 + idx/MMT_NR0;
            const int nn = n0 + idx%MMT_NR0;
            if (mm < args.ne1 && nn < args.ne00) {
                *(device float *) (d_plane + (uint64_t) mm*args.nb1 + (uint64_t) nn*sizeof(float)) = st[idx];
            }
        }
    }
}

typedef decltype(kernel_mul_mat_t_impl<float, float4x4, 1, dequantize_f32, true>) mul_mat_t_t;

template [[host_name("kernel_mul_mat_t_f32")]]     kernel mul_mat_t_t kernel_mul_mat_t_impl<float, float4x4,     1,     dequantize_f32,     true>;
template [[host_name("kernel_mul_mat_t_f16")]]     kernel mul_mat_t_t kernel_mul_mat_t_impl<half,  float4x4,     1,     dequantize_f32,     true>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mat_t_bf16")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<bfloat, float4x4,    1,     dequantize_f32,     true>;
#endif
template [[host_name("kernel_mul_mat_t_q1_0")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q1_0,    8,     dequantize_q1_0,    false>;
template [[host_name("kernel_mul_mat_t_q2_0")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q2_0,    4,     dequantize_q2_0,    false>;
template [[host_name("kernel_mul_mat_t_q4_0")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q4_0,    2,     dequantize_q4_0,    false>;
template [[host_name("kernel_mul_mat_t_q4_1")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q4_1,    2,     dequantize_q4_1,    false>;
template [[host_name("kernel_mul_mat_t_q5_0")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q5_0,    2,     dequantize_q5_0,    false>;
template [[host_name("kernel_mul_mat_t_q5_1")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q5_1,    2,     dequantize_q5_1,    false>;
template [[host_name("kernel_mul_mat_t_q8_0")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q8_0,    2,     dequantize_q8_0,    false>;
template [[host_name("kernel_mul_mat_t_mxfp4")]]   kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_mxfp4,   2,     dequantize_mxfp4,   false>;
template [[host_name("kernel_mul_mat_t_nvfp4")]]   kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_nvfp4,   4,     dequantize_nvfp4,   false>;
template [[host_name("kernel_mul_mat_t_q2_K")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q2_K,    QK_NL, dequantize_q2_K,    false>;
template [[host_name("kernel_mul_mat_t_q3_K")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q3_K,    QK_NL, dequantize_q3_K,    false>;
template [[host_name("kernel_mul_mat_t_q4_K")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q4_K,    QK_NL, dequantize_q4_K,    false>;
template [[host_name("kernel_mul_mat_t_q5_K")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q5_K,    QK_NL, dequantize_q5_K,    false>;
template [[host_name("kernel_mul_mat_t_q6_K")]]    kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_q6_K,    QK_NL, dequantize_q6_K,    false>;
template [[host_name("kernel_mul_mat_t_iq2_xxs")]] kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, false>;
template [[host_name("kernel_mul_mat_t_iq2_xs")]]  kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  false>;
template [[host_name("kernel_mul_mat_t_iq3_xxs")]] kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, false>;
template [[host_name("kernel_mul_mat_t_iq3_s")]]   kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_iq3_s,   QK_NL, dequantize_iq3_s,   false>;
template [[host_name("kernel_mul_mat_t_iq2_s")]]   kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_iq2_s,   QK_NL, dequantize_iq2_s,   false>;
template [[host_name("kernel_mul_mat_t_iq1_s")]]   kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_iq1_s,   QK_NL, dequantize_iq1_s,   false>;
template [[host_name("kernel_mul_mat_t_iq1_m")]]   kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_iq1_m,   QK_NL, dequantize_iq1_m,   false>;
template [[host_name("kernel_mul_mat_t_iq4_nl")]]  kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_iq4_nl,  2,     dequantize_iq4_nl,  false>;
template [[host_name("kernel_mul_mat_t_iq4_xs")]]  kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  false>;
template [[host_name("kernel_mul_mat_t_tq2_0")]]   kernel mul_mat_t_t kernel_mul_mat_t_impl<float, block_tq2_0,   QK_NL, dequantize_tq2_0,   false>;

//
// gated delta net backward, see ggml_compute_forward_gated_delta_net_back
//
// one threadgroup per (value head, sequence), S/8 simdgroups with 8 state rows each
// a row j of the transposed state M[j][i] = S[i][j] is spread over the lanes, lane l holds i = l + 32*c
// tmp holds, per threadgroup, the checkpoints and the states of one chunk ((n_ck + C)*S*S floats),
// followed by dq and dk per value head when H_v != H_k
//

// rows j0..j0+7 of a transposed state, lane l holds the columns l + 32*c
template<short S>
static inline void gdnb_load(thread float * w, device const float * M, short j0, ushort tiisg) {
    FOR_UNROLL (short r = 0; r < 8; ++r) {
        FOR_UNROLL (short c = 0; c < S/32; ++c) {
            w[r*(S/32) + c] = M[(j0 + r)*S + tiisg + 32*c];
        }
    }
}

template<short S>
static inline void gdnb_store(thread const float * w, device float * M, short j0, ushort tiisg) {
    FOR_UNROLL (short r = 0; r < 8; ++r) {
        FOR_UNROLL (short c = 0; c < S/32; ++c) {
            M[(j0 + r)*S + tiisg + 32*c] = w[r*(S/32) + c];
        }
    }
}

// one step of the forward recurrence on the rows held by this thread
template<short S>
static inline void gdnb_step(thread float * w, device const float * kp, device const float * vp, float a, float be, short j0, ushort tiisg) {
    constexpr short NC = S/32;
    float kk[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        kk[c] = kp[tiisg + 32*c];
    }
    FOR_UNROLL (short r = 0; r < 8; ++r) {
        float sum = 0.0f;
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            w[r*NC + c] *= a;
            sum += w[r*NC + c]*kk[c];
        }
        sum = simd_sum(sum);
        const float d = be*(vp[j0 + r] - sum);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            w[r*NC + c] += kk[c]*d;
        }
    }
}

template<short S>
kernel void kernel_gated_delta_net_back_impl(
        constant ggml_metal_kargs_gated_delta_net_back & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * st,
        device const char * gr,
        device const char * gs,
        device       char * dst,
        device       char * tmp,
        threadgroup float * red [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NC  = S/32;
    constexpr short R   = 8;
    constexpr short RS  = 2*S + 4;

    const int iv = tgpig.x;
    const int s  = tgpig.y;
    const int H_k = args.H_k;
    const int H_v = args.H_v;
    const int T   = args.T;
    const int C   = args.C;
    const int ik  = iv % H_k;

    const short nsg = S/R;
    const short j0  = sgitg*R;

    const float scale = 1.0f/sqrt((float) S);

    const uint64_t SS = (uint64_t) S*S;

    device float * ck = (device float *) tmp + (uint64_t) (s*H_v + iv)*(args.n_ck + C)*SS;
    device float * cs = ck + (uint64_t) args.n_ck*SS;

    const uint64_t n_qk = (uint64_t) S*H_k*T*args.NS;
    const uint64_t n_v  = (uint64_t) S*H_v*T*args.NS;
    const uint64_t n_g  = (uint64_t) H_v*T*args.NS;

    device float * dq_base = (device float *) dst;
    device float * dk_base = dq_base + n_qk;
    device float * dv_base = dk_base + n_qk;
    device float * dg_base = dv_base + n_v;
    device float * db_base = dg_base + n_g;
    device float * ds_base = db_base + n_g; // gradient of the initial state, when need_ds

    // per value head dq and dk (reduced over the value heads of a key head afterwards)
    device float * dqv_base = (device float *) tmp + (uint64_t) H_v*args.NS*(args.n_ck + C)*SS;
    device float * dkv_base = dqv_base + n_v;

    #define TC_Q(t)  ((device const float *) (q  + ik*args.nbq1 + (t)*args.nbq2 + s*args.nbq3))
    #define TC_K(t)  ((device const float *) (k  + ik*args.nbk1 + (t)*args.nbk2 + s*args.nbk3))
    #define TC_V(t)  ((device const float *) (v  + iv*args.nbv1 + (t)*args.nbv2 + s*args.nbv3))
    #define TC_O(t)  ((device const float *) (gr + iv*args.nbo1 + (t)*args.nbo2 + s*args.nbo3))
    #define TC_G(t)  (*(device const float *) (g + iv*args.nbg1 + (t)*args.nbg2 + s*args.nbg3))
    #define TC_B(t)  (*(device const float *) (b + iv*args.nbb1 + (t)*args.nbb2 + s*args.nbb3))

    float w[R*NC];

    // forward pass, keep a checkpoint every C tokens
    // every thread reads back only the values it wrote itself, no synchronization is needed
    gdnb_load<S>(w, (device const float *) (st + s*args.nbs3) + (uint64_t) iv*SS, j0, tiisg);
    for (int t = 0; t < T; ++t) {
        if (t % C == 0) {
            gdnb_store<S>(w, ck + (uint64_t) (t/C)*SS, j0, tiisg);
        }
        gdnb_step<S>(w, TC_K(t), TC_V(t), exp(TC_G(t)), TC_B(t), j0, tiisg);
    }

    // gradient of the state after the last token
    float dsm[R][NC];
    if (args.has_gs) {
        device const float * gsp = (device const float *) gs + (uint64_t) (s*H_v + iv)*SS;
        FOR_UNROLL (short r = 0; r < R; ++r) {
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                dsm[r][c] = gsp[(j0 + r)*S + tiisg + 32*c];
            }
        }
    } else {
        FOR_UNROLL (short r = 0; r < R; ++r) {
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                dsm[r][c] = 0.0f;
            }
        }
    }

    for (int ic = args.n_ck - 1; ic >= 0; --ic) {
        const int t0 = ic*C;
        const int t1 = min(T, t0 + C);

        // cs[tt] = state before token t0 + tt
        gdnb_load<S>(w, ck + (uint64_t) ic*SS, j0, tiisg);
        for (int t = t0; t < t1; ++t) {
            gdnb_store<S>(w, cs + (uint64_t) (t - t0)*SS, j0, tiisg);
            if (t < t1 - 1) {
                gdnb_step<S>(w, TC_K(t), TC_V(t), exp(TC_G(t)), TC_B(t), j0, tiisg);
            }
        }

        for (int t = t1 - 1; t >= t0; --t) {
            device const float * Mp = cs + (uint64_t) (t - t0)*SS;
            device const float * qp = TC_Q(t);
            device const float * kp = TC_K(t);
            device const float * vp = TC_V(t);
            device const float * op = TC_O(t);
            const float a  = exp(TC_G(t));
            const float be = TC_B(t);

            float qq[NC];
            float kk[NC];
            float dqa[NC];
            float dkp[NC];
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                qq[c]  = qp[tiisg + 32*c];
                kk[c]  = kp[tiisg + 32*c];
                dqa[c] = 0.0f;
                dkp[c] = 0.0f;
            }

            float sdd   = 0.0f;
            float dbeta = 0.0f;
            float dgv   = 0.0f;

            device float * dv = dv_base + (uint64_t) S*(iv + H_v*(t + T*s));

            FOR_UNROLL (short r = 0; r < R; ++r) {
                const int j = j0 + r;

                float mp[NC];
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    mp[c] = Mp[j*S + tiisg + 32*c];
                }

                const float vj = vp[j];
                const float oj = op[j];

                float sum = 0.0f;
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    sum += mp[c]*kk[c];
                }
                const float uj  = a*simd_sum(sum);
                const float dlj = be*(vj - uj);

                // dq[i] += s sum_j (a Mp[j][i] + d[j] k[i]) do[j]
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    dqa[c] += oj*mp[c];
                }
                sdd += oj*dlj;

                // dS' = dS + s q do^T, dd = dS' k, dk += dS' d
                float sum2 = 0.0f;
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    dsm[r][c] += scale*oj*qq[c];
                    sum2 += dsm[r][c]*kk[c];
                    dkp[c] += dsm[r][c]*dlj;
                }
                const float ddj = simd_sum(sum2);
                dbeta += ddj*(vj - uj);
                if (tiisg == 0) {
                    dv[j] = be*ddj;
                }

                // dP = dS' + k du^T, dk += P du, dg += <dP, P>, dS = a dP
                const float duj = -be*ddj;
                float sum3 = 0.0f;
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    const float p = a*mp[c];
                    dkp[c] += p*duj;
                    dsm[r][c] += kk[c]*duj;
                    sum3 += dsm[r][c]*p;
                    dsm[r][c] *= a;
                }
                dgv += simd_sum(sum3);
            }

            threadgroup float * rr = red + sgitg*RS;
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                rr[tiisg + 32*c]     = dqa[c];
                rr[S + tiisg + 32*c] = dkp[c];
            }
            if (tiisg == 0) {
                rr[2*S + 0] = sdd;
                rr[2*S + 1] = dbeta;
                rr[2*S + 2] = dgv;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tiitg < S) {
                const short i = tiitg;
                float sq = 0.0f;
                float sk = 0.0f;
                float sd = 0.0f;
                for (short is = 0; is < nsg; ++is) {
                    sq += red[is*RS + i];
                    sk += red[is*RS + S + i];
                    sd += red[is*RS + 2*S];
                }
                const float dqi = scale*(a*sq + sd*kp[i]);
                if (args.direct) {
                    dq_base[(uint64_t) S*(ik + H_k*(t + T*s)) + i] = dqi;
                    dk_base[(uint64_t) S*(ik + H_k*(t + T*s)) + i] = sk;
                } else {
                    dqv_base[(uint64_t) S*(iv + H_v*(t + T*s)) + i] = dqi;
                    dkv_base[(uint64_t) S*(iv + H_v*(t + T*s)) + i] = sk;
                }
            } else if (tiitg == S) {
                float sb = 0.0f;
                float sg = 0.0f;
                for (short is = 0; is < nsg; ++is) {
                    sb += red[is*RS + 2*S + 1];
                    sg += red[is*RS + 2*S + 2];
                }
                dg_base[iv + H_v*(t + T*s)] = sg;
                db_base[iv + H_v*(t + T*s)] = sb;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // dsm is now the gradient of the state before the first token
    if (args.need_ds) {
        device float * dsp = ds_base + (uint64_t) (s*H_v + iv)*SS;
        FOR_UNROLL (short r = 0; r < R; ++r) {
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                dsp[(j0 + r)*S + tiisg + 32*c] = dsm[r][c];
            }
        }
    }

    #undef TC_Q
    #undef TC_K
    #undef TC_V
    #undef TC_O
    #undef TC_G
    #undef TC_B
}

typedef decltype(kernel_gated_delta_net_back_impl<128>) gated_delta_net_back_t;

template [[host_name("kernel_gated_delta_net_back_32")]]  kernel gated_delta_net_back_t kernel_gated_delta_net_back_impl<32>;
template [[host_name("kernel_gated_delta_net_back_64")]]  kernel gated_delta_net_back_t kernel_gated_delta_net_back_impl<64>;
template [[host_name("kernel_gated_delta_net_back_128")]] kernel gated_delta_net_back_t kernel_gated_delta_net_back_impl<128>;

// dq and dk of a key head are the sums over its value heads iv = rr*H_k + ik
kernel void kernel_gated_delta_net_back_reduce(
        constant ggml_metal_kargs_gated_delta_net_back & args,
        device       char * dst,
        device const char * tmp,
        uint tpig[[thread_position_in_grid]]) {
    const int S   = args.S;
    const int H_k = args.H_k;
    const int H_v = args.H_v;
    const int T   = args.T;

    const uint64_t n_qk = (uint64_t) S*H_k*T*args.NS;
    const uint64_t n_v  = (uint64_t) S*H_v*T*args.NS;

    if (tpig >= n_qk) {
        return;
    }

    const uint64_t SS = (uint64_t) S*S;

    device const float * dqv = (device const float *) tmp + (uint64_t) H_v*args.NS*(args.n_ck + args.C)*SS;
    device const float * dkv = dqv + n_v;

    const int i  = tpig % S;
    const int ik = (tpig / S) % H_k;
    const uint64_t ts = tpig / ((uint64_t) S*H_k); // t + T*s

    float sq = 0.0f;
    float sk = 0.0f;
    for (int iv = ik; iv < H_v; iv += H_k) {
        const uint64_t o = (uint64_t) S*(iv + H_v*ts) + i;
        sq += dqv[o];
        sk += dkv[o];
    }

    device float * dq = (device float *) dst;
    dq[tpig]        = sq;
    dq[n_qk + tpig] = sk;
}

//
// per-row kernels, one threadgroup per row (i1, i2, i3)
//

// src0 = dz, src1 = x, f0 = eps
kernel void kernel_rms_norm_back_f32(
        constant ggml_metal_kargs_train_rows & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * buf [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg3[[thread_position_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort tpitg = tpitg3.x;
    const ushort ntg   = ntg3.x;

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    device const float * dz = (device const float *) (src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03);
    device const float * x  = (device const float *) (src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13);
    device       float * dx = (device       float *) (dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3);

    const ushort nsg = (ntg + 31)/32;

    float sxx  = 0.0f;
    float sxdz = 0.0f;
    for (int i = tpitg; i < args.ne00; i += ntg) {
        sxx  += x[i]*x[i];
        sxdz += x[i]*dz[i];
    }
    sxx  = tc_reduce_sum(sxx,  buf, tiisg, sgitg, nsg);
    sxdz = tc_reduce_sum(sxdz, buf, tiisg, sgitg, nsg);

    const float eps      = args.f0;
    const float mean_eps = sxx/args.ne00 + eps;
    const float sum_eps  = sxx + eps*args.ne00;
    const float rrms     = 1.0f/sqrt(mean_eps);
    const float scale_x  = -sxdz/sum_eps;

    for (int i = tpitg; i < args.ne00; i += ntg) {
        dx[i] = (dz[i] + x[i]*scale_x)*rrms;
    }
}

// src0 = dy, src1 = y, f0 = scale
kernel void kernel_soft_max_back_f32(
        constant ggml_metal_kargs_train_rows & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * buf [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg3[[thread_position_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort tpitg = tpitg3.x;
    const ushort ntg   = ntg3.x;

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    device const float * dy = (device const float *) (src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03);
    device const float * y  = (device const float *) (src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13);
    device       float * dx = (device       float *) (dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3);

    const ushort nsg = (ntg + 31)/32;

    float dot = 0.0f;
    for (int i = tpitg; i < args.ne00; i += ntg) {
        dot += y[i]*dy[i];
    }
    dot = tc_reduce_sum(dot, buf, tiisg, sgitg, nsg);

    for (int i = tpitg; i < args.ne00; i += ntg) {
        dx[i] = args.f0*(dy[i] - dot)*y[i];
    }
}

// src0 = dy, src1 = x
// i0 = 0: sigmoid_back, dy s (1 - s)
// i0 = 1: silu_back,    dy s (1 + x (1 - s))
kernel void kernel_unary_back_f32(
        constant ggml_metal_kargs_train_rows & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg3[[thread_position_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort tpitg = tpitg3.x;
    const ushort ntg   = ntg3.x;

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    device const float * dy = (device const float *) (src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03);
    device const float * x  = (device const float *) (src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13);
    device       float * dx = (device       float *) (dst  + i1*args.nb1  + i2*args.nb2  + i3*args.nb3);

    for (int i = tpitg; i < args.ne00; i += ntg) {
        const float s = 1.0f/(1.0f + exp(-x[i]));
        dx[i] = args.i0 == 0 ? dy[i]*s*(1.0f - s) : dy[i]*s*(1.0f + x[i]*(1.0f - s));
    }
}

// src0 = logits [nv, ne01, ne02, ne03], src1 = labels I32 (strides nb11, nb12, nb13 for i1, i2, i3)
// dst F32 (strides nb1, nb2, nb3 for i1, i2, i3)
kernel void kernel_cross_entropy_loss_sparse_f32(
        constant ggml_metal_kargs_train_rows & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * buf [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg3[[thread_position_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort tpitg = tpitg3.x;
    const ushort ntg   = ntg3.x;

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    device const float * x = (device const float *) (src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03);
    const int32_t label = *(device const int32_t *) (src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13);
    device float * d = (device float *) (dst + i1*args.nb1 + i2*args.nb2 + i3*args.nb3);

    if (label < 0) {
        if (tpitg == 0) {
            *d = 0.0f;
        }
        return;
    }

    const ushort nsg = (ntg + 31)/32;

    float mx = -INFINITY;
    for (int i = tpitg; i < args.ne00; i += ntg) {
        mx = max(mx, x[i]);
    }
    mx = tc_reduce_max(mx, buf, tiisg, sgitg, nsg);

    float sum = 0.0f;
    for (int i = tpitg; i < args.ne00; i += ntg) {
        sum += exp(x[i] - mx);
    }
    sum = tc_reduce_sum(sum, buf, tiisg, sgitg, nsg);

    if (tpitg == 0) {
        *d = log(sum) + mx - x[label];
    }
}

// src0 = grad (contiguous, one value per row), src1 = logits, src2 = labels (strides nb21, nb22, nb23)
// dst like logits
kernel void kernel_cross_entropy_loss_sparse_back_f32(
        constant ggml_metal_kargs_train_rows & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        threadgroup float * buf [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg3[[thread_position_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort tpitg = tpitg3.x;
    const ushort ntg   = ntg3.x;

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    device const float * x = (device const float *) (src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13);
    const int32_t label = *(device const int32_t *) (src2 + i1*args.nb21 + i2*args.nb22 + i3*args.nb23);
    device float * d = (device float *) (dst + i1*args.nb1 + i2*args.nb2 + i3*args.nb3);

    if (label < 0) {
        for (int i = tpitg; i < args.ne00; i += ntg) {
            d[i] = 0.0f;
        }
        return;
    }

    const float gr = ((device const float *) src0)[i1 + args.ne01*(i2 + args.ne02*i3)];

    const ushort nsg = (ntg + 31)/32;

    float mx = -INFINITY;
    for (int i = tpitg; i < args.ne00; i += ntg) {
        mx = max(mx, x[i]);
    }
    mx = tc_reduce_max(mx, buf, tiisg, sgitg, nsg);

    float sum = 0.0f;
    for (int i = tpitg; i < args.ne00; i += ntg) {
        sum += exp(x[i] - mx);
    }
    sum = tc_reduce_sum(sum, buf, tiisg, sgitg, nsg);

    const float f = gr/sum;
    for (int i = tpitg; i < args.ne00; i += ntg) {
        d[i] = exp(x[i] - mx)*f - (i == label ? gr : 0.0f);
    }
}

// one thread per dst element, sums over the repeats
kernel void kernel_repeat_back_f32(
        constant ggml_metal_kargs_repeat_back & args,
        device const char * src0,
        device       char * dst,
        uint tpig[[thread_position_in_grid]]) {
    const uint64_t n = (uint64_t) args.ne0*args.ne1*args.ne2*args.ne3;
    if (tpig >= n) {
        return;
    }

    const int k0 = tpig % args.ne0;
    const int k1 = (tpig / args.ne0) % args.ne1;
    const int k2 = (tpig / ((uint64_t) args.ne0*args.ne1)) % args.ne2;
    const int k3 = tpig / ((uint64_t) args.ne0*args.ne1*args.ne2);

    const int nr0 = args.ne00/args.ne0;
    const int nr1 = args.ne01/args.ne1;
    const int nr2 = args.ne02/args.ne2;
    const int nr3 = args.ne03/args.ne3;

    float sum = 0.0f;
    for (int i3 = 0; i3 < nr3; ++i3) {
        for (int i2 = 0; i2 < nr2; ++i2) {
            for (int i1 = 0; i1 < nr1; ++i1) {
                device const char * row = src0 + (uint64_t) (i3*args.ne3 + k3)*args.nb03 + (uint64_t) (i2*args.ne2 + k2)*args.nb02 + (uint64_t) (i1*args.ne1 + k1)*args.nb01;
                for (int i0 = 0; i0 < nr0; ++i0) {
                    sum += *(device const float *) (row + (uint64_t) (i0*args.ne0 + k0)*args.nb00);
                }
            }
        }
    }

    *(device float *) (dst + k0*args.nb0 + k1*args.nb1 + k2*args.nb2 + k3*args.nb3) = sum;
}

// dsx[t', c, s] = sum_j grad[c, t' - j, s] w[j, c], one threadgroup per (c, s)
kernel void kernel_ssm_conv_back_f32(
        constant ggml_metal_kargs_ssm_conv_back & args,
        device const char * src_c,
        device const char * src_g,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg3[[thread_position_in_threadgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const ushort tpitg = tpitg3.x;
    const ushort ntg   = ntg3.x;

    const int ir = tgpig.x;
    const int i3 = tgpig.y;

    device const float * w = (device const float *) (src_c + ir*args.nbc1);
    device       float * d = (device       float *) (dst + ir*args.nb1 + i3*args.nb2);
    device const char  * gp = src_g + ir*args.nbg0 + i3*args.nbg2;

    for (int tp = tpitg; tp < args.ncs; tp += ntg) {
        float sum = 0.0f;
        for (int j = 0; j < args.nc; ++j) {
            const int t = tp - j;
            if (t >= 0 && t < args.n_t) {
                sum += *(device const float *) (gp + (uint64_t) t*args.nbg1)*w[j];
            }
        }
        d[tp] = sum;
    }
}
