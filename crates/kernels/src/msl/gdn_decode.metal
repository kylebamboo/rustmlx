// Single-token (B = 1, T = 1) fused GatedDeltaNet decode kernels (0-ULP T2).
// Kept separate from `linear_attention.metal` so the multi-token recurrence keeps its single
// contracted schedule (`policy::gated_delta_rule_has_one_schedule`).

// Single-token (T == 1) specialization of `rx_gdr_f32`: identical 0-ULP arithmetic without the
// multi-token loop or shadow pipeline arrays `nk`/`nq` (24 -> 16 live floats/thread at Dk = 128).
template <uint NE>
[[kernel]] void rx_gdr_t1_f32(device const float*      q [[buffer(0)]],
                              device const float*      k [[buffer(1)]],
                              device const float*      v [[buffer(2)]],
                              device const float*  alpha [[buffer(3)]],
                              device const float*   beta [[buffer(4)]],
                              device const float*   s_in [[buffer(5)]],
                              device float*          out [[buffer(6)]],
                              constant RxGdrParams&    P [[buffer(7)]],
                              uint3 tg   [[threadgroup_position_in_grid]],
                              uint  sg   [[simdgroup_index_in_threadgroup]],
                              uint  lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.x * RX_GDR_COLS + sg;
    if (j >= P.dv) return;
    const uint h = tg.y, b = tg.z;
    const uint kh = h / (P.hv / P.hk);
    const ulong row = ((ulong(b) * P.hv + h) * P.dv + j) * P.dk;
    device float* y = out + ulong(P.b) * P.hv * P.dv * P.dk;
    const ulong qk = (ulong(b) * P.hk + kh) * P.dk;
    const ulong g = ulong(b) * P.hv + h;

    const float a = alpha[g];
    const float bt = beta[g];
    const float vj = v[g * P.dv + j];

    float s[NE], kk[NE], qq[NE];
    float p = 0.0f;
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        const bool ok = i < P.dk;
        s[e] = ok ? s_in[row + i] : 0.0f;
        kk[e] = ok ? k[qk + i] : 0.0f;
        qq[e] = ok ? q[qk + i] : 0.0f;
        if (ok) {
            s[e] = s[e] * a;
            p = fma(s[e], kk[e], p);
        }
    }
    const float kv = rx_butterfly_sum(p);
    const float d = (vj - kv) * bt;
    float o = 0.0f;
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        if (i < P.dk) {
            s[e] = fma(kk[e], d, s[e]);
            o = fma(s[e], qq[e], o);
            out[row + i] = canon(s[e]);
        }
    }
    o = rx_butterfly_sum(o);
    if (lane == 0) y[g * P.dv + j] = canon(o);
}

RX_INSTANTIATE("gdr_t1_f32_e1", rx_gdr_t1_f32, 1)
RX_INSTANTIATE("gdr_t1_f32_e2", rx_gdr_t1_f32, 2)
RX_INSTANTIATE("gdr_t1_f32_e3", rx_gdr_t1_f32, 3)
RX_INSTANTIATE("gdr_t1_f32_e4", rx_gdr_t1_f32, 4)
RX_INSTANTIATE("gdr_t1_f32_e5", rx_gdr_t1_f32, 5)
RX_INSTANTIATE("gdr_t1_f32_e6", rx_gdr_t1_f32, 6)
RX_INSTANTIATE("gdr_t1_f32_e7", rx_gdr_t1_f32, 7)
RX_INSTANTIATE("gdr_t1_f32_e8", rx_gdr_t1_f32, 8)

struct RxGdnPreParams {
    uint hk, hv, dk, dv;
    uint kk, c_total, bl_rs, t;
    float eps, q_scale;
    uint al_rs, qkv_rs;
};

static inline float rx_gdn_silu(float x) { return x / (1.0f + rx_exp(-x)); }
static inline float rx_gdn_sigmoid(float x) { return 1.0f / (1.0f + rx_exp(-x)); }
static inline float rx_gdn_softplus(float x) {
    return (rx_flush(x) > 20.0f) ? x : rx_log(1.0f + rx_exp(x));
}

// Collapses B=1, T>=1 GDN pre-GDR stages (causal conv + SiLU, q/k L2 norm + q_scale, v cast,
// beta sigmoid, alpha exp(neg_a * softplus(al + dt_bias))) into 1 dispatch (0-ULP T2).
// Grid: (2 * Hk + Hv, T, 1), 256 threads/TG.
template <typename T>
[[kernel]] void rx_gdn_pre_t1(device const typename T::bits* xp      [[buffer(0)]],
                              device const typename T::bits* conv_w  [[buffer(1)]],
                              device const typename T::bits* bl      [[buffer(2)]],
                              device const typename T::bits* al      [[buffer(3)]],
                              device const float*            dt_bias [[buffer(4)]],
                              device const float*            neg_a   [[buffer(5)]],
                              device float*                  out     [[buffer(6)]],
                              constant RxGdnPreParams&       P       [[buffer(7)]],
                              uint2 tg   [[threadgroup_position_in_grid]],
                              uint  tid  [[thread_index_in_threadgroup]],
                              uint  lane [[thread_index_in_simdgroup]],
                              uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint tg_x = tg.x;
    const uint ti = tg.y;
    if (ti >= P.t) return;
    threadgroup float partial[RX_TG / RX_SIMD];
    const ulong nk = ulong(P.hk) * P.dk;
    const ulong nv = ulong(P.hv) * P.dv;
    const ulong t_nk = ulong(P.t) * nk;
    const ulong t_nv = ulong(P.t) * nv;
    const ulong t_hv = ulong(P.t) * P.hv;
    device float* q_out = out;
    device float* k_out = q_out + t_nk;
    device float* v_out = k_out + t_nk;
    device float* a_out = v_out + t_nv;
    device float* b_out = a_out + t_hv;

    if (tg_x < 2u * P.hk) {
        const bool is_q = tg_x < P.hk;
        const uint head = is_q ? tg_x : (tg_x - P.hk);
        const uint c_base = (is_q ? 0u : uint(nk)) + head * P.dk;
        float acc_sq = 0.0f;
        float u_val = 0.0f;
        if (tid < P.dk) {
            const uint c = c_base + tid;
            float conv_acc = 0.0f;
            for (uint j = 0u; j < P.kk; ++j) {
                const float xj = T::load(xp[ulong(ti + j) * P.c_total + c]);
                const float wj = T::load(conv_w[ulong(c) * P.kk + j]);
                const float prod = xj * wj;
                conv_acc = (j == 0u) ? prod : (conv_acc + prod);
            }
            const float c_dt = T::load(T::store(conv_acc));
            u_val = T::load(T::store(rx_gdn_silu(c_dt)));
            acc_sq = u_val * u_val;
        }
        const float ss = rx_tg_sum(acc_sq, partial, lane, sg);
        const float inv = rsqrt(ss + P.eps);
        if (tid < P.dk) {
            const float normed = u_val * inv;
            const ulong dst = (ulong(ti) * P.hk + head) * P.dk + tid;
            if (is_q) {
                q_out[dst] = canon(normed * P.q_scale);
            } else {
                k_out[dst] = canon(normed);
            }
        }
    } else {
        const uint h = tg_x - 2u * P.hk;
        if (h >= P.hv) return;
        const uint c_base = 2u * uint(nk) + h * P.dv;
        const ulong v_base = (ulong(ti) * P.hv + h) * P.dv;
        for (uint d = tid; d < P.dv; d += RX_TG) {
            const uint c = c_base + d;
            float conv_acc = 0.0f;
            for (uint j = 0u; j < P.kk; ++j) {
                const float xj = T::load(xp[ulong(ti + j) * P.c_total + c]);
                const float wj = T::load(conv_w[ulong(c) * P.kk + j]);
                const float prod = xj * wj;
                conv_acc = (j == 0u) ? prod : (conv_acc + prod);
            }
            const float c_dt = T::load(T::store(conv_acc));
            v_out[v_base + d] = canon(T::load(T::store(rx_gdn_silu(c_dt))));
        }
        if (tid == 0u) {
            const ulong th = ulong(ti) * P.hv + h;
            const float bf = T::load(bl[ulong(ti) * P.bl_rs + h]);
            b_out[th] = canon(T::load(T::store(rx_gdn_sigmoid(bf))));
            const float af = T::load(al[ulong(ti) * P.al_rs + h]) + dt_bias[h];
            a_out[th] = canon(rx_exp(neg_a[h] * rx_gdn_softplus(af)));
        }
    }
}

RX_INSTANTIATE("gdn_pre_t1_f32", rx_gdn_pre_t1, RxF32)
RX_INSTANTIATE("gdn_pre_t1_f16", rx_gdn_pre_t1, RxF16)
RX_INSTANTIATE("gdn_pre_t1_bf16", rx_gdn_pre_t1, RxBF16)

struct RxGdnPostParams {
    uint hv, dv, out_tiled_hk, norm_w_f32;
    uint sigmoid_gate, t, z_rs, _pad2;
    float eps, _pad3;
};

// Collapses B=1, T>=1 GDN post-GDR stages (y -> R_dt -> RmsNorm(ones, eps) -> *norm_w * gate(z) ->
// R_dt -> out_tiled head reorder) into 1 dispatch with zero intermediate copy buffer (0-ULP T2).
// Grid: (Hv, T, 1), 256 threads/TG.
template <typename T>
[[kernel]] void rx_gdn_post_norm_t1(device const float*            y      [[buffer(0)]],
                                    device const uint*             norm_w [[buffer(1)]],
                                    device const typename T::bits* z      [[buffer(2)]],
                                    device typename T::bits*       out    [[buffer(3)]],
                                    constant RxGdnPostParams&      P      [[buffer(4)]],
                                    uint2 tg  [[threadgroup_position_in_grid]],
                                    uint tid  [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg   [[simdgroup_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint ti = tg.y;
    if (h >= P.hv || ti >= P.t) return;
    threadgroup float partial[RX_TG / RX_SIMD];
    const ulong base = (ulong(ti) * P.hv + h) * P.dv;
    float acc = 0.0f;
    for (uint d = tid; d < P.dv; d += RX_TG) {
        const float o = T::load(T::store(y[base + d]));
        acc = acc + o * o;
    }
    const float ss = rx_tg_sum(acc, partial, lane, sg);
    const float r = rsqrt(ss / float(P.dv) + P.eps);
    const uint dst_h = (P.out_tiled_hk > 0u)
        ? ((h % (P.hv / P.out_tiled_hk)) * P.out_tiled_hk + (h / (P.hv / P.out_tiled_hk)))
        : h;
    const ulong dst_base = (ulong(ti) * P.hv + dst_h) * P.dv;
    device const float* nw_f32 = (device const float*)norm_w;
    device const typename T::bits* nw_t = (device const typename T::bits*)norm_w;
    for (uint d = tid; d < P.dv; d += RX_TG) {
        const float o = T::load(T::store(y[base + d]));
        const float n = T::load(T::store((o * r) * 1.0f));
        const float m = (P.norm_w_f32 != 0u)
            ? (n * nw_f32[d])
            : T::load(T::store(n * T::load(nw_t[d])));
        const float zf = T::load(z[ulong(ti) * P.z_rs + ulong(h) * P.dv + d]);
        const float gate = (P.sigmoid_gate != 0u) ? rx_gdn_sigmoid(zf) : rx_gdn_silu(zf);
        out[dst_base + d] = T::store(m * gate);
    }
}

RX_INSTANTIATE("gdn_post_norm_t1_f32", rx_gdn_post_norm_t1, RxF32)
RX_INSTANTIATE("gdn_post_norm_t1_f16", rx_gdn_post_norm_t1, RxF16)
RX_INSTANTIATE("gdn_post_norm_t1_bf16", rx_gdn_post_norm_t1, RxBF16)

// Kimi Delta Attention (KDA) recurrence: channel-wise diagonal decay alpha [B, T, Hv, Dk].
// Twin of `reference::linear_attention::kda_column` (0-ULP T2).
template <uint NE>
[[kernel]] void rx_kda_f32(device const float*      q [[buffer(0)]],
                           device const float*      k [[buffer(1)]],
                           device const float*      v [[buffer(2)]],
                           device const float*  alpha [[buffer(3)]],
                           device const float*   beta [[buffer(4)]],
                           device const float*   s_in [[buffer(5)]],
                           device float*          out [[buffer(6)]],
                           constant RxGdrParams&    P [[buffer(7)]],
                           uint3 tg   [[threadgroup_position_in_grid]],
                           uint  sg   [[simdgroup_index_in_threadgroup]],
                           uint  lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.x * RX_GDR_COLS + sg;
    if (j >= P.dv) return;
    const uint h = tg.y, b = tg.z;
    const uint kh = h / (P.hv / P.hk);
    const ulong row = ((ulong(b) * P.hv + h) * P.dv + j) * P.dk;
    device float* y = out + ulong(P.b) * P.hv * P.dv * P.dk;

    float s[NE];
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        s[e] = i < P.dk ? s_in[row + i] : 0.0f;
    }
    for (uint t = 0; t < P.t; ++t) {
        const ulong qk = ((ulong(b) * P.t + t) * P.hk + kh) * P.dk;
        const ulong g = (ulong(b) * P.t + t) * P.hv + h;
        const ulong a_base = g * P.dk;
        const float bt = beta[g];
        const float vj = v[g * P.dv + j];

        float kk[NE], qq[NE];
        float p = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            if (i < P.dk) {
                kk[e] = k[qk + i];
                qq[e] = q[qk + i];
                s[e] = s[e] * alpha[a_base + i];
                p = fma(s[e], kk[e], p);
            } else {
                kk[e] = 0.0f;
                qq[e] = 0.0f;
            }
        }
        const float kv = rx_butterfly_sum(p);
        const float d = (vj - kv) * bt;
        float o = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            if (i < P.dk) {
                s[e] = fma(kk[e], d, s[e]);
                o = fma(s[e], qq[e], o);
            }
        }
        o = rx_butterfly_sum(o);
        if (lane == 0) y[g * P.dv + j] = canon(o);
    }
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        if (i < P.dk) out[row + i] = canon(s[e]);
    }
}

RX_INSTANTIATE("gdr_kda_f32_e1", rx_kda_f32, 1)
RX_INSTANTIATE("gdr_kda_f32_e2", rx_kda_f32, 2)
RX_INSTANTIATE("gdr_kda_f32_e3", rx_kda_f32, 3)
RX_INSTANTIATE("gdr_kda_f32_e4", rx_kda_f32, 4)
RX_INSTANTIATE("gdr_kda_f32_e5", rx_kda_f32, 5)
RX_INSTANTIATE("gdr_kda_f32_e6", rx_kda_f32, 6)
RX_INSTANTIATE("gdr_kda_f32_e7", rx_kda_f32, 7)
RX_INSTANTIATE("gdr_kda_f32_e8", rx_kda_f32, 8)

// ---- Zero-copy pointer-array ragged batched GDN decode (B >= 2, T >= 1 per slot, 0-ULP T2) ----

struct RxGdnConvShiftParams {
    uint c_total, kk, b, qkv_rs;
};

template <typename T>
[[kernel]] void rx_gdn_conv_shift_batch(device const typename T::bits* qkv       [[buffer(0)]],
                                        constant ulong*                conv_ptrs [[buffer(1)]],
                                        device typename T::bits*       out       [[buffer(2)]],
                                        constant RxGdnConvShiftParams& P         [[buffer(3)]],
                                        device const uint2*            ranges    [[buffer(4)]],
                                        uint2 tg  [[threadgroup_position_in_grid]],
                                        uint  tid [[thread_index_in_threadgroup]]) {
    const uint c = tg.x * RX_TG + tid;
    const uint bi = tg.y;
    if (c >= P.c_total || bi >= P.b || P.kk <= 1u) return;
    const uint k1 = P.kk - 1u;
    const uint2 rg = ranges[bi];
    const uint lo = rg.x;
    const uint m = rg.y - lo;
    device const typename T::bits* cin = (device const typename T::bits*)(conv_ptrs[bi]);
    device typename T::bits* dst = out + ulong(bi) * k1 * P.c_total;
    for (uint j = 0u; j < k1; ++j) {
        const uint src = j + m;
        dst[ulong(j) * P.c_total + c] = (src < k1)
            ? cin[ulong(src) * P.c_total + c]
            : qkv[ulong(lo + (src - k1)) * P.qkv_rs + c];
    }
}

RX_INSTANTIATE("gdn_conv_shift_batch_f32", rx_gdn_conv_shift_batch, RxF32)
RX_INSTANTIATE("gdn_conv_shift_batch_f16", rx_gdn_conv_shift_batch, RxF16)
RX_INSTANTIATE("gdn_conv_shift_batch_bf16", rx_gdn_conv_shift_batch, RxBF16)

template <typename T>
[[kernel]] void rx_gdn_pre_batch_t1(device const typename T::bits* qkv       [[buffer(0)]],
                                    device const typename T::bits* conv_w    [[buffer(1)]],
                                    device const typename T::bits* bl        [[buffer(2)]],
                                    device const typename T::bits* al        [[buffer(3)]],
                                    device const float*            dt_bias   [[buffer(4)]],
                                    device const float*            neg_a     [[buffer(5)]],
                                    device float*                  out       [[buffer(6)]],
                                    constant RxGdnPreParams&       P         [[buffer(7)]],
                                    constant ulong*                conv_ptrs [[buffer(8)]],
                                    device const uint2*            tok_meta  [[buffer(9)]],
                                    uint2 tg   [[threadgroup_position_in_grid]],
                                    uint  tid  [[thread_index_in_threadgroup]],
                                    uint  lane [[thread_index_in_simdgroup]],
                                    uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint tg_x = tg.x;
    const uint mi = tg.y;
    if (mi >= P.t) return;
    threadgroup float partial[RX_TG / RX_SIMD];
    const ulong nk = ulong(P.hk) * P.dk;
    const ulong nv = ulong(P.hv) * P.dv;
    const ulong b_nk = ulong(P.t) * nk;
    const ulong b_nv = ulong(P.t) * nv;
    const ulong b_hv = ulong(P.t) * P.hv;
    device float* q_out = out;
    device float* k_out = q_out + b_nk;
    device float* v_out = k_out + b_nk;
    device float* a_out = v_out + b_nv;
    device float* b_out = a_out + b_hv;
    const uint2 meta = tok_meta[mi];
    const uint bi = meta.x;
    const uint step = meta.y;
    const uint lo = mi - step;
    const uint k1 = P.kk - 1u;
    device const typename T::bits* cin = (device const typename T::bits*)(conv_ptrs[bi]);
    const uint qkv_rs = P.qkv_rs;

    if (tg_x < 2u * P.hk) {
        const bool is_q = tg_x < P.hk;
        const uint head = is_q ? tg_x : (tg_x - P.hk);
        const uint c_base = (is_q ? 0u : uint(nk)) + head * P.dk;
        float acc_sq = 0.0f;
        float u_val = 0.0f;
        if (tid < P.dk) {
            const uint c = c_base + tid;
            float conv_acc = 0.0f;
            for (uint j = 0u; j < P.kk; ++j) {
                const uint pos = step + j;
                const float xj = (pos < k1)
                    ? T::load(cin[ulong(pos) * P.c_total + c])
                    : T::load(qkv[ulong(lo + (pos - k1)) * qkv_rs + c]);
                const float wj = T::load(conv_w[ulong(c) * P.kk + j]);
                const float prod = xj * wj;
                conv_acc = (j == 0u) ? prod : (conv_acc + prod);
            }
            const float c_dt = T::load(T::store(conv_acc));
            u_val = T::load(T::store(rx_gdn_silu(c_dt)));
            acc_sq = u_val * u_val;
        }
        const float ss = rx_tg_sum(acc_sq, partial, lane, sg);
        const float inv = rsqrt(ss + P.eps);
        if (tid < P.dk) {
            const float normed = u_val * inv;
            const ulong dst = (ulong(mi) * P.hk + head) * P.dk + tid;
            if (is_q) q_out[dst] = canon(normed * P.q_scale);
            else      k_out[dst] = canon(normed);
        }
    } else {
        const uint h = tg_x - 2u * P.hk;
        if (h >= P.hv) return;
        const uint c_base = 2u * uint(nk) + h * P.dv;
        const ulong v_base = (ulong(mi) * P.hv + h) * P.dv;
        for (uint d = tid; d < P.dv; d += RX_TG) {
            const uint c = c_base + d;
            float conv_acc = 0.0f;
            for (uint j = 0u; j < P.kk; ++j) {
                const uint pos = step + j;
                const float xj = (pos < k1)
                    ? T::load(cin[ulong(pos) * P.c_total + c])
                    : T::load(qkv[ulong(lo + (pos - k1)) * qkv_rs + c]);
                const float wj = T::load(conv_w[ulong(c) * P.kk + j]);
                const float prod = xj * wj;
                conv_acc = (j == 0u) ? prod : (conv_acc + prod);
            }
            const float c_dt = T::load(T::store(conv_acc));
            v_out[v_base + d] = canon(T::load(T::store(rx_gdn_silu(c_dt))));
        }
        if (tid == 0u) {
            const ulong bh = ulong(mi) * P.hv + h;
            const float bf = T::load(bl[ulong(mi) * P.bl_rs + h]);
            b_out[bh] = canon(T::load(T::store(rx_gdn_sigmoid(bf))));
            const float af = T::load(al[ulong(mi) * P.al_rs + h]) + dt_bias[h];
            a_out[bh] = canon(rx_exp(neg_a[h] * rx_gdn_softplus(af)));
        }
    }
}

RX_INSTANTIATE("gdn_pre_batch_t1_f32", rx_gdn_pre_batch_t1, RxF32)
RX_INSTANTIATE("gdn_pre_batch_t1_f16", rx_gdn_pre_batch_t1, RxF16)
RX_INSTANTIATE("gdn_pre_batch_t1_bf16", rx_gdn_pre_batch_t1, RxBF16)

template <uint NE>
[[kernel]] void rx_gdr_t1_batch_f32(device const float*   q      [[buffer(0)]],
                                    device const float*   k      [[buffer(1)]],
                                    device const float*   v      [[buffer(2)]],
                                    device const float*   alpha  [[buffer(3)]],
                                    device const float*   beta   [[buffer(4)]],
                                    constant ulong*       s_ptrs [[buffer(5)]],
                                    device float*         out    [[buffer(6)]],
                                    constant RxGdrParams& P      [[buffer(7)]],
                                    device const uint2*   ranges [[buffer(8)]],
                                    uint3 tg   [[threadgroup_position_in_grid]],
                                    uint  sg   [[simdgroup_index_in_threadgroup]],
                                    uint  lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.x * RX_GDR_COLS + sg;
    if (j >= P.dv) return;
    const uint h = tg.y, b = tg.z;
    if (h >= P.hv || b >= P.b) return;
    const uint kh = h / (P.hv / P.hk);
    const uint2 rg = ranges[b];
    const uint lo = rg.x;
    const uint hi = rg.y;
    device const float* s_in = (device const float*)(s_ptrs[b]);
    const ulong in_row = (ulong(h) * P.dv + j) * P.dk;
    const ulong out_row = ((ulong(b) * P.hv + h) * P.dv + j) * P.dk;
    device float* y = out + ulong(P.b) * P.hv * P.dv * P.dk;

    float s[NE];
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        s[e] = (i < P.dk) ? s_in[in_row + i] : 0.0f;
    }
    for (uint m = lo; m < hi; ++m) {
        const ulong qk = (ulong(m) * P.hk + kh) * P.dk;
        const ulong g = ulong(m) * P.hv + h;
        const float a = alpha[g];
        const float bt = beta[g];
        const float vj = v[g * P.dv + j];
        float kk[NE], qq[NE];
        float p = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            if (i < P.dk) {
                kk[e] = k[qk + i];
                qq[e] = q[qk + i];
                s[e] = s[e] * a;
                p = fma(s[e], kk[e], p);
            } else {
                kk[e] = 0.0f;
                qq[e] = 0.0f;
            }
        }
        const float kv = rx_butterfly_sum(p);
        const float d = (vj - kv) * bt;
        float o = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            if (i < P.dk) {
                s[e] = fma(kk[e], d, s[e]);
                o = fma(s[e], qq[e], o);
            }
        }
        o = rx_butterfly_sum(o);
        if (lane == 0) y[g * P.dv + j] = canon(o);
    }
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        if (i < P.dk) out[out_row + i] = canon(s[e]);
    }
}

RX_INSTANTIATE("gdr_t1_batch_f32_e1", rx_gdr_t1_batch_f32, 1)
RX_INSTANTIATE("gdr_t1_batch_f32_e2", rx_gdr_t1_batch_f32, 2)
RX_INSTANTIATE("gdr_t1_batch_f32_e3", rx_gdr_t1_batch_f32, 3)
RX_INSTANTIATE("gdr_t1_batch_f32_e4", rx_gdr_t1_batch_f32, 4)
RX_INSTANTIATE("gdr_t1_batch_f32_e5", rx_gdr_t1_batch_f32, 5)
RX_INSTANTIATE("gdr_t1_batch_f32_e6", rx_gdr_t1_batch_f32, 6)
RX_INSTANTIATE("gdr_t1_batch_f32_e7", rx_gdr_t1_batch_f32, 7)
RX_INSTANTIATE("gdr_t1_batch_f32_e8", rx_gdr_t1_batch_f32, 8)

// ---- Fused Qwen4 Hyper-Connection stream reduce & combine (0-ULP T2) ----

struct RxHcParams {
    uint bt, hc, d, _pad;
    float inv_hc;
    float _pad2;
};

// `out[bt, d] = inv_hc * sum_{s=0..hc-1} (xn[bt, s, d] * R_dt(sigmoid(gate[bt, s, d])))`
// Grid: (ceil(d / RX_TG), bt, 1), RX_TG threads/TG.
template <typename T>
[[kernel]] void rx_hc_reduce(device const typename T::bits* xn   [[buffer(0)]],
                             device const typename T::bits* gate [[buffer(1)]],
                             device typename T::bits*       out  [[buffer(2)]],
                             constant RxHcParams&           P    [[buffer(3)]],
                             uint2 tg  [[threadgroup_position_in_grid]],
                             uint  tid [[thread_index_in_threadgroup]]) {
    const uint d = tg.x * RX_TG + tid;
    const uint bt = tg.y;
    if (d >= P.d || bt >= P.bt) return;
    const ulong base = ulong(bt) * P.hc * P.d + d;
    float acc = 0.0f;
    for (uint s = 0u; s < P.hc; ++s) {
        const ulong idx = base + ulong(s) * P.d;
        const float sig = T::load(T::store(rx_gdn_sigmoid(T::load(gate[idx]))));
        const float prod = T::load(T::store(T::load(xn[idx]) * sig));
        acc = (s == 0u) ? prod : T::load(T::store(acc + prod));
    }
    out[ulong(bt) * P.d + d] = T::store(acc * P.inv_hc);
}

RX_INSTANTIATE("hc_reduce_f32", rx_hc_reduce, RxF32)
RX_INSTANTIATE("hc_reduce_f16", rx_hc_reduce, RxF16)
RX_INSTANTIATE("hc_reduce_bf16", rx_hc_reduce, RxBF16)

// `out[bt, s, d] = res_hc[bt, s, d] + block_out[bt, d] * (2 * R_dt(sigmoid(inject[bt, s])))`
// Grid: (ceil(d / RX_TG), bt, hc), RX_TG threads/TG.
template <typename T>
[[kernel]] void rx_hc_combine(device const typename T::bits* res_hc    [[buffer(0)]],
                              device const typename T::bits* block_out [[buffer(1)]],
                              device const typename T::bits* inject    [[buffer(2)]],
                              device typename T::bits*       out       [[buffer(3)]],
                              constant RxHcParams&           P         [[buffer(4)]],
                              uint3 tg  [[threadgroup_position_in_grid]],
                              uint  tid [[thread_index_in_threadgroup]]) {
    const uint d = tg.x * RX_TG + tid;
    const uint bt = tg.y;
    const uint s = tg.z;
    if (d >= P.d || bt >= P.bt || s >= P.hc) return;
    const float sig = T::load(T::store(rx_gdn_sigmoid(T::load(inject[ulong(bt) * P.hc + s]))));
    const float w = T::load(T::store(sig * 2.0f));
    const float scaled = T::load(T::store(T::load(block_out[ulong(bt) * P.d + d]) * w));
    const ulong idx = (ulong(bt) * P.hc + s) * P.d + d;
    out[idx] = T::store(T::load(res_hc[idx]) + scaled);
}

RX_INSTANTIATE("hc_combine_f32", rx_hc_combine, RxF32)
RX_INSTANTIATE("hc_combine_f16", rx_hc_combine, RxF16)
RX_INSTANTIATE("hc_combine_bf16", rx_hc_combine, RxBF16)
