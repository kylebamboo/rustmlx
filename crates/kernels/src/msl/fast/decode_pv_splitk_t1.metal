// Tier T1 Split-K Decode Attention P.V (`ExecMode::Fast`, Tq <= 4, Tk >= 512).
// Lifts decode P.V occupancy from `H * ceil(D/256)` (e.g. 32 TGs on Gemma 4 global D=512)
// to `H * ceil(D/32) * S` (256..4096 simdgroups across 80 cores on M3 Ultra), followed by a
// deterministic ascending-order reduction over the `S` partial f32 accumulators.

struct T1SplitKPvParams {
    uint b, h, hkv, tq;
    uint tk, d, r0, rows_in_pass;
    uint splits, _pad0;
    ulong v_hs;
    ulong v_off;
};

template <typename PT, typename VT>
[[kernel]] void t1_attn_pv_splitk(
    device const PT*            P_scores [[buffer(0)]],
    device const VT*            V        [[buffer(1)]],
    device float*               partials [[buffer(2)]],
    constant T1SplitKPvParams&  P        [[buffer(3)]],
    uint3                       tg       [[threadgroup_position_in_grid]],
    uint                        lane     [[thread_index_in_simdgroup]]
) {
    const uint d_idx = tg.x * 32u + lane;
    const uint lr = tg.y;
    const uint sp = tg.z;
    if (d_idx >= P.d || lr >= P.rows_in_pass || sp >= P.splits) return;

    const uint gr = P.r0 + lr;
    const uint bh = gr / P.tq;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    const uint kv_h = h / (P.h / P.hkv);

    const uint chunk = (P.tk + P.splits - 1u) / P.splits;
    const uint k_lo = sp * chunk;
    const uint k_hi = min(k_lo + chunk, P.tk);

    const ulong p_base = ulong(lr) * P.tk;
    const ulong v_base = P.v_off + ulong(b * P.hkv + kv_h) * P.v_hs + ulong(d_idx);

    float acc = 0.0f;
    for (uint k = k_lo; k < k_hi; ++k) {
        acc = fma(t1_to_f32(P_scores[p_base + k]), t1_to_f32(V[v_base + ulong(k) * P.d]), acc);
    }
    partials[(ulong(lr) * P.splits + sp) * P.d + d_idx] = acc;
}

template <typename OutT>
[[kernel]] void t1_attn_pv_reduce(
    device const float*         partials [[buffer(0)]],
    device OutT*                O        [[buffer(1)]],
    constant T1SplitKPvParams&  P        [[buffer(2)]],
    uint3                       tg       [[threadgroup_position_in_grid]],
    uint                        lane     [[thread_index_in_simdgroup]]
) {
    const uint d_idx = tg.x * 32u + lane;
    const uint lr = tg.y;
    if (d_idx >= P.d || lr >= P.rows_in_pass) return;

    const ulong base = ulong(lr) * P.splits * P.d + d_idx;
    float sum = 0.0f;
    for (uint sp = 0; sp < P.splits; ++sp) {
        sum += partials[base + ulong(sp) * P.d];
    }
    const uint gr = P.r0 + lr;
    O[ulong(gr) * P.d + d_idx] = t1_from_f32<OutT>(sum);
}

#define RX_T1_SPLITK_PV_INST(DTAG, PT, VT)                                                         \
    template [[host_name("t1_attn_pv_splitk_" #DTAG)]]                                             \
    [[kernel]] void t1_attn_pv_splitk<PT, VT>(                                                     \
        device const PT*, device const VT*, device float*, constant T1SplitKPvParams&, uint3, uint);

RX_T1_SPLITK_PV_INST(f32, float, float)
RX_T1_SPLITK_PV_INST(f16, half, half)
RX_T1_SPLITK_PV_INST(bf16, bfloat, bfloat)
RX_T1_SPLITK_PV_INST(f32_kvf16, float, half)
RX_T1_SPLITK_PV_INST(f32_kvbf16, float, bfloat)

#define RX_T1_SPLITK_RED_INST(DTAG, OUT_T)                                                         \
    template [[host_name("t1_attn_pv_reduce_" #DTAG)]]                                             \
    [[kernel]] void t1_attn_pv_reduce<OUT_T>(                                                      \
        device const float*, device OUT_T*, constant T1SplitKPvParams&, uint3, uint);

RX_T1_SPLITK_RED_INST(f32, float)
RX_T1_SPLITK_RED_INST(f16, half)
RX_T1_SPLITK_RED_INST(bf16, bfloat)
