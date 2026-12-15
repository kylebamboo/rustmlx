// Tier T2 exact Multi-head Latent Attention (MLA) over a compressed single-head latent KV cache
// (`H_kv = 1`, `K_lat: [B, 1, T_kv, D_k]`, `V = K_lat[..., :D_v]`, `D_k <= 640`, `D_v <= D_k`).
// Twin of `crates/reference/src/mla.rs`: 0-ULP GPU == CPU across F32/F16/BF16 and mixed KV dtypes.

// Must match `kernels::MlaAttnParams::to_bytes`.
struct RxMlaAttnParams {
    uint b, h, tq, tk, dk, dv;
    uint offset, causal;
    uint q_i0, q_c;
    uint kv_bs; // elements between batches in kv_lat (stride_b)
    float scale; // already rounded to T on the host
};

// Stage 1: S[row * tk + j] = R_T(R_T(dot_chain(q[b, h, i, :], kv_lat[b, 0, j, :])) * scale)
// for `0 <= j < n_vis`. Dispatched as 2-D `(ceil(tk / RX_TG), B * H * q_c, 1)` of `RX_TG` threads.
template <typename T, typename KV>
[[kernel]] void mla_scores(device const typename T::bits*  Q      [[buffer(0)]],
                           device const typename KV::bits* KV_lat [[buffer(1)]],
                           device typename T::bits*        S      [[buffer(2)]],
                           constant RxMlaAttnParams&       P      [[buffer(3)]],
                           uint2 tg  [[threadgroup_position_in_grid]],
                           uint2 lt  [[thread_position_in_threadgroup]]) {
    threadgroup typename T::bits qs[640];
    const uint tid = lt.x;
    const uint row = tg.y;
    if (row >= P.b * P.h * P.q_c) return;
    const uint il = row % P.q_c;
    const uint bh = row / P.q_c;
    const uint h = bh % P.h;
    const uint b = bh / P.h;
    const uint i = P.q_i0 + il;

    device const typename T::bits* q_ptr = Q + ((ulong(b) * P.h + h) * P.tq + i) * P.dk;
    for (uint dd = tid; dd < P.dk; dd += RX_TG) {
        qs[dd] = q_ptr[dd];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_vis = P.causal ? uint(min(ulong(P.offset) + ulong(i) + 1ul, ulong(P.tk))) : P.tk;
    const uint j = tg.x * RX_TG + tid;
    if (j >= n_vis) return;

    device const typename KV::bits* k_ptr = KV_lat + ulong(b) * P.kv_bs + ulong(j) * P.dk;
    float acc = 0.0f;
    for (uint dd = 0u; dd < P.dk; ++dd) {
        acc = fma(T::load(qs[dd]), KV::load(k_ptr[dd]), acc);
    }
    float s = T::load(T::store(acc));
    S[ulong(row) * P.tk + j] = T::store(s * P.scale);
}

// Stage 2: Exact 256-lane softmax over `0..n_vis` in place (twin of `reference::norm::softmax_row`).
template <typename T>
[[kernel]] void mla_softmax(device typename T::bits*  S [[buffer(0)]],
                            constant RxMlaAttnParams& P [[buffer(1)]],
                            uint row  [[threadgroup_position_in_grid]],
                            uint t    [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    if (row >= P.b * P.h * P.q_c) return;
    const uint il = row % P.q_c;
    const uint i = P.q_i0 + il;
    const uint n_vis = P.causal ? uint(min(ulong(P.offset) + ulong(i) + 1ul, ulong(P.tk))) : P.tk;
    if (n_vis == 0u) return;
    device typename T::bits* s_row = S + ulong(row) * P.tk;
    float m = -INFINITY;
    for (uint j = t; j < n_vis; j += RX_TG) m = rx_max(m, rx_flush(T::load(s_row[j])));
    m = rx_tg_max(m, partial, lane, sg);
    float s = 0.0f;
    for (uint j = t; j < n_vis; j += RX_TG) s = s + rx_exp(T::load(s_row[j]) - m);
    s = rx_tg_sum(s, partial, lane, sg);
    for (uint j = t; j < n_vis; j += RX_TG) s_row[j] = T::store(rx_exp(T::load(s_row[j]) - m) / s);
}

// Stage 3: O[b, h, i, dd] = R_T(dot_chain(j = 0..n_vis-1, S[j], KV_lat[b, 0, j, dd])) for dd < dv.
// Dispatched as 2-D `(ceil(dv / RX_TG), B * H * q_c, 1)` of `RX_TG` threads.
template <typename T, typename KV>
[[kernel]] void mla_pv(device const typename T::bits*  S      [[buffer(0)]],
                       device const typename KV::bits* KV_lat [[buffer(1)]],
                       device typename T::bits*        O      [[buffer(2)]],
                       constant RxMlaAttnParams&       P      [[buffer(3)]],
                       uint2 tg  [[threadgroup_position_in_grid]],
                       uint2 lt  [[thread_position_in_threadgroup]]) {
    const uint tid = lt.x;
    const uint row = tg.y;
    const uint dd = tg.x * RX_TG + tid;
    if (row >= P.b * P.h * P.q_c || dd >= P.dv) return;
    const uint il = row % P.q_c;
    const uint bh = row / P.q_c;
    const uint h = bh % P.h;
    const uint b = bh / P.h;
    const uint i = P.q_i0 + il;
    const uint n_vis = P.causal ? uint(min(ulong(P.offset) + ulong(i) + 1ul, ulong(P.tk))) : P.tk;
    device typename T::bits* o_ptr = O + ((ulong(b) * P.h + h) * P.tq + i) * P.dv + dd;
    if (n_vis == 0u) {
        *o_ptr = T::store(as_type<float>(CANONICAL_NAN_F32));
        return;
    }
    device const typename T::bits* s_row = S + ulong(row) * P.tk;
    device const typename KV::bits* kv_base = KV_lat + ulong(b) * P.kv_bs + dd;
    float acc = 0.0f;
    for (uint j = 0u; j < n_vis; ++j) {
        acc = fma(T::load(s_row[j]), KV::load(kv_base[ulong(j) * P.dk]), acc);
    }
    *o_ptr = T::store(acc);
}

#ifndef RX_GENERATED
#define RX_INST_MLA_PAIR(TAG, T, KV)                                                               \
    template [[host_name("mla_scores_" #TAG)]] [[kernel]] void mla_scores<T, KV>(                  \
        device const typename T::bits*, device const typename KV::bits*, device typename T::bits*, \
        constant RxMlaAttnParams&, uint2, uint2);                                                  \
    template [[host_name("mla_pv_" #TAG)]] [[kernel]] void mla_pv<T, KV>(                          \
        device const typename T::bits*, device const typename KV::bits*, device typename T::bits*, \
        constant RxMlaAttnParams&, uint2, uint2);

#define RX_INST_MLA_SM(TAG, T)                                                                     \
    template [[host_name("mla_softmax_" #TAG)]] [[kernel]] void mla_softmax<T>(                    \
        device typename T::bits*, constant RxMlaAttnParams&, uint, uint, uint, uint);

RX_INST_MLA_SM(f32, RxF32)
RX_INST_MLA_SM(f16, RxF16)
RX_INST_MLA_SM(bf16, RxBF16)

RX_INST_MLA_PAIR(f32, RxF32, RxF32)
RX_INST_MLA_PAIR(f16, RxF16, RxF16)
RX_INST_MLA_PAIR(bf16, RxBF16, RxBF16)
RX_INST_MLA_PAIR(f32_f16, RxF32, RxF16)
RX_INST_MLA_PAIR(f32_bf16, RxF32, RxBF16)
#endif
