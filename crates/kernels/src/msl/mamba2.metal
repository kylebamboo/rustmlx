// Mamba2 selective state-space scan (Nemotron-H). Twin of crates/reference/src/mamba2.rs; the
// definition is pinned in docs/FP_CONTRACT_NEMOTRON_H.md.
//
// One simdgroup per channel (b, h, p); 4 simdgroups per threadgroup (channels 4x..4x+3 of head
// h). Lane l owns state elements n = l + 32e (e < NE, n < N) of row S[b, h, p, :] and keeps them
// in registers for all T tokens. Per token: s = (s * da) + (B * (x * dt)) (separately rounded),
// then the lane FMA chain of s·C and the butterfly; lane 0 writes y.
// Inputs (f32, row-major, offsets applied at binding): x [B, T, H, P]; dt, da [B, T, H];
// B, C [B, T, G, N]; state [B, H, P, N]. Output: [state (B·H·P·N) | y (B·T·H·P)] in a new buffer.

#define RX_M2_COLS 4u

// Mirrors `kernels::Mamba2Params` (layout checked by mamba2_params_layout below).
struct RxMamba2Params {
    uint b;
    uint t;
    uint g;
    uint h;
    uint n;
    uint p;
};

template <uint NE>
[[kernel]] void rx_mamba2_scan_f32(device const float*      x [[buffer(0)]],
                                   device const float*     dt [[buffer(1)]],
                                   device const float*     da [[buffer(2)]],
                                   device const float*     bm [[buffer(3)]],
                                   device const float*     cm [[buffer(4)]],
                                   device const float*   s_in [[buffer(5)]],
                                   device float*          out [[buffer(6)]],
                                   constant RxMamba2Params& P [[buffer(7)]],
                                   uint3 tg   [[threadgroup_position_in_grid]],
                                   uint  sg   [[simdgroup_index_in_threadgroup]],
                                   uint  lane [[thread_index_in_simdgroup]]) {
    const uint p = tg.x * RX_M2_COLS + sg;
    if (p >= P.p) return; // uniform per simdgroup; no barriers below
    const uint h = tg.y, b = tg.z;
    const uint g = h / (P.h / P.g);
    const ulong row = ((ulong(b) * P.h + h) * P.p + p) * P.n;
    device float* y = out + ulong(P.b) * P.h * P.p * P.n;

    float s[NE];
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        s[e] = i < P.n ? s_in[row + i] : 0.0f;
    }
    for (uint t = 0; t < P.t; ++t) {
        const ulong gh = (ulong(b) * P.t + t) * P.h + h;
        const ulong bc = ((ulong(b) * P.t + t) * P.g + g) * P.n;
        const float x_dt = x[gh * P.p + p] * dt[gh];
        const float a = da[gh];
        float o = 0.0f;
        _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
            const uint i = lane + RX_SIMD * e;
            if (i < P.n) {
                const float sa = s[e] * a;
                const float bx = bm[bc + i] * x_dt;
                s[e] = sa + bx;
                o = fma(s[e], cm[bc + i], o);
            }
        }
        o = rx_butterfly_sum(o);
        if (lane == 0) y[gh * P.p + p] = canon(o);
    }
    _Pragma("unroll") for (uint e = 0; e < NE; ++e) {
        const uint i = lane + RX_SIMD * e;
        if (i < P.n) out[row + i] = canon(s[e]);
    }
}

RX_INSTANTIATE("mamba2_scan_f32_e1", rx_mamba2_scan_f32, 1)
RX_INSTANTIATE("mamba2_scan_f32_e2", rx_mamba2_scan_f32, 2)
RX_INSTANTIATE("mamba2_scan_f32_e3", rx_mamba2_scan_f32, 3)
RX_INSTANTIATE("mamba2_scan_f32_e4", rx_mamba2_scan_f32, 4)
RX_INSTANTIATE("mamba2_scan_f32_e5", rx_mamba2_scan_f32, 5)
RX_INSTANTIATE("mamba2_scan_f32_e6", rx_mamba2_scan_f32, 6)
RX_INSTANTIATE("mamba2_scan_f32_e7", rx_mamba2_scan_f32, 7)
RX_INSTANTIATE("mamba2_scan_f32_e8", rx_mamba2_scan_f32, 8)

// Not a schedule: echoes sizeof and the fields in declaration order so the kernels unit test
// checks Mamba2Params::to_bytes against the compiler's layout.
kernel void mamba2_params_layout(constant RxMamba2Params& P [[buffer(0)]], device uint* y [[buffer(1)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        y[0] = uint(sizeof(RxMamba2Params));
        y[1] = P.b; y[2] = P.t; y[3] = P.g; y[4] = P.h; y[5] = P.n; y[6] = P.p;
    }
}
