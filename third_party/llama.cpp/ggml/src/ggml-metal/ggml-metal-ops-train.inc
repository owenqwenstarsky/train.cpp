// encoders for the training kernels in kernels/train.metal, included at the end of ggml-metal-ops.cpp

static ggml_metal_pipeline_with_params ggml_metal_train_pipeline(ggml_metal_library_t lib, const char * name) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }
    GGML_ASSERT(res.pipeline && "failed to compile a training kernel");
    return res;
}

// threads for one row of n values, a multiple of the SIMD width
static int ggml_metal_train_row_threads(ggml_metal_pipeline_with_params pipeline, int64_t n, int max_threads) {
    max_threads = std::min(max_threads, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    int nth = 32;
    while (nth < n && nth*2 <= max_threads) {
        nth *= 2;
    }
    return nth;
}

int ggml_metal_op_train_gemm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];

    const bool out_prod = op->op == GGML_OP_OUT_PROD;

    GGML_ASSERT(op->ne[0] == a->ne[0]);
    GGML_ASSERT(out_prod ? a->ne[1] == b->ne[1] : a->ne[1] == b->ne[0]);
    GGML_ASSERT(op->ne[2] % a->ne[2] == 0 && op->ne[3] % a->ne[3] == 0);

    ggml_metal_kargs_mul_mat_t args = {
        /*.ne00 =*/ (int32_t) a->ne[0],
        /*.ne01 =*/ (int32_t) a->ne[1],
        /*.ne1  =*/ (int32_t) op->ne[1],
        /*.ne2  =*/ (int32_t) op->ne[2],
        /*.nb00 =*/ a->nb[0],
        /*.nb01 =*/ a->nb[1],
        /*.nb02 =*/ a->nb[2],
        /*.nb03 =*/ a->nb[3],
        /*.bk   =*/ out_prod ? b->nb[1] : b->nb[0],
        /*.bm   =*/ out_prod ? b->nb[0] : b->nb[1],
        /*.nb12 =*/ b->nb[2],
        /*.nb13 =*/ b->nb[3],
        /*.nb1  =*/ op->nb[1],
        /*.nb2  =*/ op->nb[2],
        /*.nb3  =*/ op->nb[3],
        /*.r2   =*/ (int32_t) (op->ne[2]/a->ne[2]),
        /*.r3   =*/ (int32_t) (op->ne[3]/a->ne[3]),
    };

    char name[64];
    snprintf(name, sizeof(name), "kernel_mul_mat_t_%s", ggml_type_name(a->type));

    auto pipeline = ggml_metal_train_pipeline(lib, name);

    GGML_ASSERT(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 128);

    const size_t smem = (64*32 + 32*32)*sizeof(float);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(b),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (op->ne[1] + 31)/32, (op->ne[0] + 63)/64, op->ne[2]*op->ne[3], 128, 1, 1);

    return 1;
}

static void ggml_metal_gdn_back_dims(const ggml_tensor * op, int64_t & S, int64_t & H_k, int64_t & H_v, int64_t & T, int64_t & NS, int64_t & C, int64_t & n_ck) {
    S    = op->src[2]->ne[0];
    H_v  = op->src[2]->ne[1];
    T    = op->src[2]->ne[2];
    NS   = op->src[2]->ne[3];
    H_k  = op->src[0]->ne[1];
    C    = std::min<int64_t>(ggml_get_op_params_i32(op, 0), T);
    n_ck = (T + C - 1)/C;
}

size_t ggml_metal_op_gated_delta_net_back_extra(const ggml_tensor * op) {
    int64_t S, H_k, H_v, T, NS, C, n_ck;
    ggml_metal_gdn_back_dims(op, S, H_k, H_v, T, NS, C, n_ck);

    // checkpoints and the states of one chunk per (value head, sequence)
    size_t n = (size_t) (H_v*NS*(n_ck + C)*S*S);
    if (H_k != H_v) {
        // dq and dk per value head
        n += (size_t) (2*S*H_v*T*NS);
    }
    return n*sizeof(float);
}

int ggml_metal_op_train_gdn_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int64_t S, H_k, H_v, T, NS, C, n_ck;
    ggml_metal_gdn_back_dims(op, S, H_k, H_v, T, NS, C, n_ck);

    const ggml_tensor * q  = op->src[0];
    const ggml_tensor * k  = op->src[1];
    const ggml_tensor * v  = op->src[2];
    const ggml_tensor * g  = op->src[3];
    const ggml_tensor * be = op->src[4];
    const ggml_tensor * st = op->src[5];
    const ggml_tensor * gr = op->src[6];
    const ggml_tensor * gs = op->src[7];

    ggml_metal_kargs_gated_delta_net_back args = {
        /*.S      =*/ (int32_t) S,
        /*.H_k    =*/ (int32_t) H_k,
        /*.H_v    =*/ (int32_t) H_v,
        /*.T      =*/ (int32_t) T,
        /*.NS     =*/ (int32_t) NS,
        /*.C      =*/ (int32_t) C,
        /*.n_ck   =*/ (int32_t) n_ck,
        /*.direct =*/ H_k == H_v ? 1 : 0,
        /*.has_gs =*/ gs ? 1 : 0,
        /*.need_ds =*/ ggml_get_op_params_i32(op, 1) != 0 ? 1 : 0,
        q->nb[1],  q->nb[2],  q->nb[3],
        k->nb[1],  k->nb[2],  k->nb[3],
        v->nb[1],  v->nb[2],  v->nb[3],
        gr->nb[1], gr->nb[2], gr->nb[3],
        g->nb[1],  g->nb[2],  g->nb[3],
        be->nb[1], be->nb[2], be->nb[3],
        st->nb[3],
    };

    // the scratch memory after dst may overlap with buffers of nodes that are still running
    ggml_metal_op_concurrency_reset(ctx);

    ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    char name[64];
    snprintf(name, sizeof(name), "kernel_gated_delta_net_back_%d", (int) S);

    auto pipeline = ggml_metal_train_pipeline(lib, name);

    const int nth = (int) (4*S); // S/8 simdgroups
    GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = (size_t) ((S/8)*(2*S + 4))*sizeof(float);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(q),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(k),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(v),  3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(g),  4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(be), 5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(st), 6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gr), 7);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gs ? gs : gr), 8);
    ggml_metal_encoder_set_buffer  (enc, bid_dst, 9);
    ggml_metal_encoder_set_buffer  (enc, bid_tmp, 10);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, H_v, NS, 1, nth, 1, 1);

    if (H_k != H_v) {
        ggml_metal_op_concurrency_reset(ctx);

        auto pipeline_reduce = ggml_metal_train_pipeline(lib, "kernel_gated_delta_net_back_reduce");

        const int64_t n_qk = S*H_k*T*NS;

        ggml_metal_encoder_set_pipeline(enc, pipeline_reduce);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, (n_qk + 255)/256, 1, 1, 256, 1, 1);
    }

    return 1;
}

int ggml_metal_op_train_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_kargs_train_rows args = {};

    const ggml_tensor * rows = op->src[0]; // tensor that defines the rows
    const char * name = nullptr;
    bool reduce = true;
    int n_src = 2;

    auto set_src = [](uint64_t & n1, uint64_t & n2, uint64_t & n3, const ggml_tensor * t, int d) {
        n1 = t->nb[d + 0];
        n2 = t->nb[d + 1];
        n3 = t->nb[d + 2];
    };

    switch (op->op) {
        case GGML_OP_RMS_NORM_BACK:
            {
                name = "kernel_rms_norm_back_f32";
                memcpy(&args.f0, op->op_params, sizeof(float));
                set_src(args.nb01, args.nb02, args.nb03, op->src[0], 1);
                set_src(args.nb11, args.nb12, args.nb13, op->src[1], 1);
                set_src(args.nb1,  args.nb2,  args.nb3,  op,         1);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                name = "kernel_soft_max_back_f32";
                memcpy(&args.f0, op->op_params, sizeof(float));
                set_src(args.nb01, args.nb02, args.nb03, op->src[0], 1);
                set_src(args.nb11, args.nb12, args.nb13, op->src[1], 1);
                set_src(args.nb1,  args.nb2,  args.nb3,  op,         1);
            } break;
        case GGML_OP_SIGMOID_BACK:
        case GGML_OP_SILU_BACK:
            {
                name = "kernel_unary_back_f32";
                reduce = false;
                args.i0 = op->op == GGML_OP_SILU_BACK ? 1 : 0;
                set_src(args.nb01, args.nb02, args.nb03, op->src[0], 1);
                set_src(args.nb11, args.nb12, args.nb13, op->src[1], 1);
                set_src(args.nb1,  args.nb2,  args.nb3,  op,         1);
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS_SPARSE:
            {
                name = "kernel_cross_entropy_loss_sparse_f32";
                set_src(args.nb01, args.nb02, args.nb03, op->src[0], 1);
                set_src(args.nb11, args.nb12, args.nb13, op->src[1], 0);
                set_src(args.nb1,  args.nb2,  args.nb3,  op,         0);
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS_SPARSE_BACK:
            {
                name = "kernel_cross_entropy_loss_sparse_back_f32";
                rows = op->src[1];
                n_src = 3;
                set_src(args.nb11, args.nb12, args.nb13, op->src[1], 1);
                set_src(args.nb21, args.nb22, args.nb23, op->src[2], 0);
                set_src(args.nb1,  args.nb2,  args.nb3,  op,         1);
            } break;
        default:
            GGML_ABORT("unexpected op");
    }

    args.ne00 = (int32_t) rows->ne[0];
    args.ne01 = (int32_t) rows->ne[1];
    args.ne02 = (int32_t) rows->ne[2];
    args.ne03 = (int32_t) rows->ne[3];

    auto pipeline = ggml_metal_train_pipeline(lib, name);

    const int nth = ggml_metal_train_row_threads(pipeline, rows->ne[0], reduce ? 1024 : 256);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    for (int i = 0; i < n_src; ++i) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[i]), 1 + i);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 1 + n_src);
    if (reduce) {
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);
    }
    ggml_metal_encoder_dispatch_threadgroups(enc, rows->ne[1], rows->ne[2], rows->ne[3], nth, 1, 1);

    return 1;
}

int ggml_metal_op_train_repeat_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * src = op->src[0];

    ggml_metal_kargs_repeat_back args = {
        (int32_t) src->ne[0], (int32_t) src->ne[1], (int32_t) src->ne[2], (int32_t) src->ne[3],
        src->nb[0], src->nb[1], src->nb[2], src->nb[3],
        (int32_t) op->ne[0], (int32_t) op->ne[1], (int32_t) op->ne[2], (int32_t) op->ne[3],
        op->nb[0], op->nb[1], op->nb[2], op->nb[3],
    };

    auto pipeline = ggml_metal_train_pipeline(lib, "kernel_repeat_back_f32");

    const int64_t n = ggml_nelements(op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),  2);
    ggml_metal_encoder_dispatch_threadgroups(enc, (n + 255)/256, 1, 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_train_ssm_conv_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * sx = op->src[0];
    const ggml_tensor * c  = op->src[1];
    const ggml_tensor * gr = op->src[2];

    ggml_metal_kargs_ssm_conv_back args = {
        /*.nc   =*/ (int32_t) c->ne[0],
        /*.ncs  =*/ (int32_t) sx->ne[0],
        /*.nr   =*/ (int32_t) sx->ne[1],
        /*.n_t  =*/ (int32_t) gr->ne[1],
        /*.n_s  =*/ (int32_t) gr->ne[2],
        /*.nbc1 =*/ c->nb[1],
        gr->nb[0], gr->nb[1], gr->nb[2],
        op->nb[1], op->nb[2],
    };

    auto pipeline = ggml_metal_train_pipeline(lib, "kernel_ssm_conv_back_f32");

    const int nth = ggml_metal_train_row_threads(pipeline, sx->ne[0], 256);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(c),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gr), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_dispatch_threadgroups(enc, sx->ne[1], gr->ne[2], 1, nth, 1, 1);

    return 1;
}
