// VJP of the gated delta rule over one chunk of tokens. Twin of `column_vjp` in
// crates/reference/src/linear_attention.rs; pinned in docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md.
//
// One simdgroup per value column (b, h, j), 4 per threadgroup, lane l owning state elements
// i = l + 32e (as the forward, linear_attention.metal, whose RxGdrParams this reuses; t = the
// chunk's token count). Phase 1 recomputes the chunk's states with the forward's step and writes
// S_t into token t's Kc slot, and Qc_t = dy_t * S_t. Phase 2 runs the backward steps for
// t = T-1..0, reading S_{t-1} from slot t-1 (the start state for t = 0) and overwriting slot t
// with Kc_t (slot t was last read at token t+1). Each lane touches only its own elements.
// Inputs (f32, row-major): q, k [B, T, Hk, Dk]; v [B, T, Hv, Dv]; alpha, beta [B, T, Hv]; the start
// state and dS [B, Hv, Dv, Dk]; dy [B, T, Hv, Dv]. Output:
// [Kc (N) | Qc (N) | dv (M) | dbeta (M) | dalpha (M) | dS0 (B·Hv·Dv·Dk)], N = M·Dk, M = B·T·Hv·Dv.

template <uint NE>
[[kernel]] void rx_gdr_vjp_f32(device const float*      q [[buffer(0)]],
                               device const float*      k [[buffer(1)]],
                               device const float*      v [[buffer(2)]],
                               device const float*  alpha [[buffer(3)]],
                               device const float*   beta [[buffer(4)]],
                               device const float*   s_in [[buffer(5)]],
                               device const float*     dy [[buffer(6)]],
                               device const float*     ds [[buffer(7)]],
                               device float*          out [[buffer(8)]],
                               constant RxGdrParams&    P [[buffer(9)]],
                               uint3 tg   [[threadgroup_position_in_grid]],
                               uint  sg   [[simdgroup_index_in_threadgroup]],
                               uint  lane [[thread_index_in_simdgroup]]) {
    const uint j = tg.x * RX_GDR_COLS + sg;
    if (j >= P.dv) return; // uniform per simdgroup; no barriers below
    const uint h = tg.y, b = tg.z;
    const uint kh = h / (P.hv / P.hk);
    const ulong row = ((ulong(b) * P.hv + h) * P.dv + j) * P.dk;
    const ulong m = ulong(P.b) * P.t * P.hv * P.dv;
    const ulong n = m * P.dk;
    device float* kc = out;
    device float* qc = out + n;
    device float* dvo = out + 2 * n;
    device float* dbo = dvo + m;
    device float* dao = dbo + m;
    device float* ds0 = dao + m;
    auto at = [&](uint t) { return ((ulong(b) * P.t + t) * P.hk + kh) * P.dk; };
    auto gi = [&](uint t) { return (ulong(b) * P.t + t) * P.hv + h; };
    auto slot = [&](uint t) { return (gi(t) * P.dv + j) * P.dk; };

    // phase 1: the forward's step (decay, lane chain of s·k, butterfly, delta, fma update)
    float s[NE];
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        s[e] = i < P.dk ? s_in[row + i] : 0.0f;
    }
    for (uint t = 0; t < P.t; ++t) {
        const ulong o = at(t), g = gi(t);
        const float a = alpha[g], bt = beta[g], vj = v[g * P.dv + j], dyt = dy[g * P.dv + j];
        float p = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            if (i < P.dk) {
                s[e] = s[e] * a;
                p = fma(s[e], k[o + i], p);
            }
        }
        const float kv = rx_butterfly_sum(p);
        const float d = (vj - kv) * bt;
        const ulong sl = slot(t);
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            if (i < P.dk) {
                s[e] = fma(k[o + i], d, s[e]);
                kc[sl + i] = canon(s[e]);
                qc[sl + i] = canon(dyt * s[e]);
            }
        }
    }

    // phase 2: backward, D = the cotangent of S_t
    float dd[NE];
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        dd[e] = i < P.dk ? ds[row + i] : 0.0f;
    }
    for (uint t = P.t; t-- > 0;) {
        const ulong o = at(t), g = gi(t);
        const float a = alpha[g], bt = beta[g], vj = v[g * P.dv + j], dyt = dy[g * P.dv + j];
        device const float* prev = t == 0 ? s_in + row : kc + slot(t - 1);
        float sp[NE], pr[NE], gg[NE], kk[NE];
        float p = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            pr[e] = 0.0f;
            sp[e] = 0.0f;
            kk[e] = 0.0f;
            if (i < P.dk) {
                pr[e] = prev[i];
                kk[e] = k[o + i];
                sp[e] = pr[e] * a;
                p = fma(sp[e], kk[e], p);
            }
        }
        const float kv = rx_butterfly_sum(p);
        const float r = vj - kv;
        const float delta = r * bt;
        float pd = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            gg[e] = 0.0f;
            if (i < P.dk) {
                gg[e] = fma(q[o + i], dyt, dd[e]);
                pd = fma(gg[e], kk[e], pd);
            }
        }
        const float ddelta = rx_butterfly_sum(pd);
        const float dvt = ddelta * bt;
        const float dkv = -dvt;
        float pa = 0.0f;
        const ulong sl = slot(t);
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            if (i < P.dk) {
                const float pe = fma(kk[e], dkv, gg[e]);
                pa = fma(pe, pr[e], pa);
                kc[sl + i] = canon(fma(delta, gg[e], dkv * sp[e]));
                dd[e] = pe * a;
            }
        }
        pa = rx_butterfly_sum(pa);
        if (lane == 0) {
            const ulong sc = g * P.dv + j;
            dvo[sc] = canon(dvt);
            dbo[sc] = canon(ddelta * r);
            dao[sc] = canon(pa);
        }
    }
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        if (i < P.dk) ds0[row + i] = canon(dd[e]);
    }
}

RX_INSTANTIATE("gdr_vjp_f32_e1", rx_gdr_vjp_f32, 1)
RX_INSTANTIATE("gdr_vjp_f32_e2", rx_gdr_vjp_f32, 2)
RX_INSTANTIATE("gdr_vjp_f32_e3", rx_gdr_vjp_f32, 3)
RX_INSTANTIATE("gdr_vjp_f32_e4", rx_gdr_vjp_f32, 4)
RX_INSTANTIATE("gdr_vjp_f32_e5", rx_gdr_vjp_f32, 5)
RX_INSTANTIATE("gdr_vjp_f32_e6", rx_gdr_vjp_f32, 6)
RX_INSTANTIATE("gdr_vjp_f32_e7", rx_gdr_vjp_f32, 7)
RX_INSTANTIATE("gdr_vjp_f32_e8", rx_gdr_vjp_f32, 8)
