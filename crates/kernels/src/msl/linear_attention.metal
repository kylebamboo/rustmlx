// Gated delta rule (linear attention). Twin of crates/reference/src/linear_attention.rs; the
// definition is pinned in docs/FP_CONTRACT.md, "Linear attention (gated delta rule)".
//
// One simdgroup per value column (b, h, j); 4 simdgroups per threadgroup (columns 4x..4x+3 of
// head h). Lane l owns state elements i = l + 32e (e < NE, i < Dk) of row S[b, h, j, :] and
// keeps them in registers for all T tokens. Per token: decay, the lane FMA chain of s·k and the
// butterfly, the delta, the update, the lane chain of s·q and the butterfly; lane 0 writes y.
// Inputs (f32, row-major, offsets applied at binding): q, k [B, T, Hk, Dk]; v [B, T, Hv, Dv];
// alpha, beta [B, T, Hv]; state [B, Hv, Dv, Dk]. Output: [state (B·Hv·Dv·Dk) | y (B·T·Hv·Dv)].
// The output is always a new buffer: a re-run after a failed evaluation reads the old state.

#define RX_GDR_COLS 4u

// Mirrors `kernels::GdrParams` (layout checked by gdr_params_layout below).
struct RxGdrParams {
    uint b;
    uint t;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
};

template <uint NE>
[[kernel]] void rx_gdr_f32(device const float*      q [[buffer(0)]],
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
    if (j >= P.dv) return; // uniform per simdgroup; no barriers below
    const uint h = tg.y, b = tg.z;
    const uint kh = h / (P.hv / P.hk);
    const ulong row = ((ulong(b) * P.hv + h) * P.dv + j) * P.dk;
    device float* y = out + ulong(P.b) * P.hv * P.dv * P.dk;

    float s[NE];
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        s[e] = i < P.dk ? s_in[row + i] : 0.0f;
    }
    // token t's inputs are loaded during token t-1's arithmetic (software pipelining: the
    // same loads and the same ops in the same order, only issued earlier)
    float kk[NE], qq[NE], nk[NE], nq[NE];
    float a = 0.0f, bt = 0.0f, vj = 0.0f;
    auto load = [&](uint t, thread float* kd, thread float* qd, thread float& ad, thread float& bd, thread float& vd) {
        const ulong qk = ((ulong(b) * P.t + t) * P.hk + kh) * P.dk;
        const ulong g = (ulong(b) * P.t + t) * P.hv + h;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            kd[e] = i < P.dk ? k[qk + i] : 0.0f;
            qd[e] = i < P.dk ? q[qk + i] : 0.0f;
        }
        ad = alpha[g];
        bd = beta[g];
        vd = v[g * P.dv + j];
    };
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        nk[e] = 0.0f;
        nq[e] = 0.0f;
    }
    // T >= 1: the host refuses T = 0 (Array::try_gated_delta_rule; test gdr_refuses_zero_tokens)
    load(0, kk, qq, a, bt, vj);
    for (uint t = 0; t < P.t; ++t) {
        float na = 0.0f, nb = 0.0f, nv = 0.0f;
        if (t + 1 < P.t) load(t + 1, nk, nq, na, nb, nv);
        float p = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            if (i < P.dk) {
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
            }
        }
        o = rx_butterfly_sum(o);
        if (lane == 0) y[((ulong(b) * P.t + t) * P.hv + h) * P.dv + j] = canon(o);
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            kk[e] = nk[e];
            qq[e] = nq[e];
        }
        a = na;
        bt = nb;
        vj = nv;
    }
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        if (i < P.dk) out[row + i] = canon(s[e]);
    }
}

RX_INSTANTIATE("gdr_f32_e1", rx_gdr_f32, 1)
RX_INSTANTIATE("gdr_f32_e2", rx_gdr_f32, 2)
RX_INSTANTIATE("gdr_f32_e3", rx_gdr_f32, 3)
RX_INSTANTIATE("gdr_f32_e4", rx_gdr_f32, 4)
RX_INSTANTIATE("gdr_f32_e5", rx_gdr_f32, 5)
RX_INSTANTIATE("gdr_f32_e6", rx_gdr_f32, 6)
RX_INSTANTIATE("gdr_f32_e7", rx_gdr_f32, 7)
RX_INSTANTIATE("gdr_f32_e8", rx_gdr_f32, 8)

// Not a schedule: echoes sizeof and the fields in declaration order so the kernels unit test
// checks GdrParams::to_bytes against the compiler's layout.
kernel void gdr_params_layout(constant RxGdrParams& P [[buffer(0)]], device uint* y [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        y[0] = uint(sizeof(RxGdrParams));
        y[1] = P.b; y[2] = P.t; y[3] = P.hk; y[4] = P.hv; y[5] = P.dk; y[6] = P.dv;
    }
}
