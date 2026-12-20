// Gated delta rule (linear attention). Twin of crates/reference/src/linear_attention.rs; the
// definition is pinned in docs/FP_CONTRACT.md, "Linear attention (gated delta rule)".
//
// Bulk kernel: one simdgroup per RX_GDR_CPS (4) consecutive value columns (b, h, j0..j0+3); 4
// simdgroups per threadgroup (16 columns of head h). The single-token, KDA and VJP kernels keep
// one simdgroup per column. Lane l owns state elements i = l + 32e (e < NE, i < Dk) of rows
// S[b, h, j, :] and keeps them in registers for all T tokens. Per token and column: decay, the
// lane FMA chain of s·k and the butterfly, the delta, the update, the lane chain of s·q and the
// butterfly; lane c (c < 4) stores y of column j0 + c (the bulk kernel), lane 0 in the others.
// Inputs (f32, row-major, offsets applied at binding): q, k [B, T, Hk, Dk]; v [B, T, Hv, Dv];
// alpha, beta [B, T, Hv]; state [B, Hv, Dv, Dk]. Output: [state (B·Hv·Dv·Dk) | y (B·T·Hv·Dv)].
// The output is always a new buffer: a re-run after a failed evaluation reads the old state.

#define RX_GDR_COLS 4u
#define RX_GDR_CPS 4u // value columns per simdgroup (`GDR_CPS` in linear/prim.rs)

// Mirrors `kernels::GdrParams` (layout checked by gdr_params_layout below).
struct RxGdrParams {
    uint b;
    uint t;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
};

template <uint NE, uint CPS>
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
    // CPS consecutive value columns per simdgroup: independent chains (same per-column ops in the
    // same order, so the same bits) that share the k / q loads and overlap each other's latency.
    const uint j0 = (tg.x * RX_GDR_COLS + sg) * CPS;
    if (j0 >= P.dv) return; // uniform per simdgroup; no barriers below
    const uint h = tg.y, b = tg.z;
    const uint kh = h / (P.hv / P.hk);
    const ulong row0 = ((ulong(b) * P.hv + h) * P.dv + j0) * P.dk;
    device float* y = out + ulong(P.b) * P.hv * P.dv * P.dk;

    float s[CPS][NE];
    _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            s[c][e] = (i < P.dk && j0 + c < P.dv) ? s_in[row0 + ulong(c) * P.dk + i] : 0.0f;
        }
    }
    // token t's inputs are loaded during token t-1's arithmetic (software pipelining: the
    // same loads and the same ops in the same order, only issued earlier)
    float kk[NE], qq[NE], nk[NE], nq[NE];
    float a = 0.0f, bt = 0.0f, vj[CPS], nv[CPS];
    auto load = [&](uint t, thread float* kd, thread float* qd, thread float& ad, thread float& bd, thread float* vd) {
        const ulong qk = ((ulong(b) * P.t + t) * P.hk + kh) * P.dk;
        const ulong g = (ulong(b) * P.t + t) * P.hv + h;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            kd[e] = i < P.dk ? k[qk + i] : 0.0f;
            qd[e] = i < P.dk ? q[qk + i] : 0.0f;
        }
        ad = alpha[g];
        bd = beta[g];
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
            vd[c] = j0 + c < P.dv ? v[g * P.dv + j0 + c] : 0.0f;
        }
    };
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        nk[e] = 0.0f;
        nq[e] = 0.0f;
    }
    // T >= 1: the host refuses T = 0 (Array::try_gated_delta_rule; test gdr_refuses_zero_tokens)
    load(0, kk, qq, a, bt, vj);
    for (uint t = 0; t < P.t; ++t) {
        float na = 0.0f, nb = 0.0f;
        if (t + 1 < P.t) load(t + 1, nk, nq, na, nb, nv);
        float p[CPS];
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
            p[c] = 0.0f;
            _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
                const uint i = lane + RX_SIMD * e;
                if (i < P.dk) {
                    s[c][e] = s[c][e] * a;
                    p[c] = fma(s[c][e], kk[e], p[c]);
                }
            }
        }
        float o[CPS];
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
            const float kv = rx_butterfly_sum(p[c]);
            const float d = (vj[c] - kv) * bt;
            o[c] = 0.0f;
            _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
                const uint i = lane + RX_SIMD * e;
                if (i < P.dk) {
                    s[c][e] = fma(kk[e], d, s[c][e]);
                    o[c] = fma(s[c][e], qq[e], o[c]);
                }
            }
        }
        // the butterfly leaves each column's sum in every lane: lane c stores column c, so the CPS
        // results of a token leave as one contiguous store
        float mine = 0.0f;
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
            const float oc = rx_butterfly_sum(o[c]);
            if (lane == c) mine = oc;
        }
        if (lane < CPS && j0 + lane < P.dv) y[((ulong(b) * P.t + t) * P.hv + h) * P.dv + j0 + lane] = canon(mine);
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            kk[e] = nk[e];
            qq[e] = nq[e];
        }
        a = na;
        bt = nb;
        _Pragma("unroll") for (uint c = 0; c < CPS; ++c) vj[c] = nv[c];
    }
    _Pragma("unroll") for (uint c = 0; c < CPS; ++c) {
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            if (i < P.dk && j0 + c < P.dv) out[row0 + ulong(c) * P.dk + i] = canon(s[c][e]);
        }
    }
}

RX_INSTANTIATE("gdr_f32_e1", rx_gdr_f32, 1, RX_GDR_CPS)
RX_INSTANTIATE("gdr_f32_e2", rx_gdr_f32, 2, RX_GDR_CPS)
RX_INSTANTIATE("gdr_f32_e3", rx_gdr_f32, 3, RX_GDR_CPS)
RX_INSTANTIATE("gdr_f32_e4", rx_gdr_f32, 4, RX_GDR_CPS)
RX_INSTANTIATE("gdr_f32_e5", rx_gdr_f32, 5, RX_GDR_CPS)
RX_INSTANTIATE("gdr_f32_e6", rx_gdr_f32, 6, RX_GDR_CPS)
RX_INSTANTIATE("gdr_f32_e7", rx_gdr_f32, 7, RX_GDR_CPS)
RX_INSTANTIATE("gdr_f32_e8", rx_gdr_f32, 8, RX_GDR_CPS)

// Not a schedule: echoes sizeof and the fields in declaration order so the kernels unit test
// checks GdrParams::to_bytes against the compiler's layout.
kernel void gdr_params_layout(constant RxGdrParams& P [[buffer(0)]], device uint* y [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        y[0] = uint(sizeof(RxGdrParams));
        y[1] = P.b; y[2] = P.t; y[3] = P.hk; y[4] = P.hv; y[5] = P.dk; y[6] = P.dv;
    }
}
