// Indirect-indexed QSA sparse GQA attention (docs/FP_CONTRACT_QWEN4.md §3.5).
// Equal, op for op and 0-ULP bit for bit, to `sparse_gqa_attention_gathered` over compacted
// ascending selected key indices `key_idx` [B, Tq, max_keys] and per-query counts `counts` [B, Tq],
// without materialising `[Tq, max_keys, D]` `TakeRows` K/V copies.
// Shares each gathered K/V row read across up to 8 GQA query heads (`g0 .. g0 + gc`, `gc <= 8`).

// Must match `kernels::QsaAttnParams::to_bytes`.
struct RxQsaAttnParams {
    uint b, h, hkv, tq, max_keys, cap, d;
    uint kv_bs, kv_hs; // elements between batches and KV heads in K/V
    uint q_i0, q_c;    // query chunk start `i0` and count `c` in this scratch pass
    uint g0, gc;       // GQA head-group slice `g0 .. g0 + gc` (`1 <= gc <= 8`)
    float scale;       // already rounded to T on the host
};

// Stage 1: S[((b * H + h) * q_c + il) * max_keys + m] = R_T(R_T(dot(q, K[idx])) * scale)
// for `0 <= m < counts[b, i]`, sharing each `K[idx]` load across `gc <= 8` query heads.
// Dispatched as `(ceil(max_keys / RX_TG), B * Hkv * q_c)` threadgroups of `RX_TG` (256) threads.
template <typename T, typename KV>
[[kernel]] void qsa_scores(device const typename T::bits*  Q       [[buffer(0)]],
                           device const typename KV::bits* K       [[buffer(1)]],
                           device const uint*              key_idx [[buffer(2)]],
                           device const uint*              counts  [[buffer(3)]],
                           device typename T::bits*        S       [[buffer(4)]],
                           constant RxQsaAttnParams&       P       [[buffer(5)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint2 lt [[thread_position_in_threadgroup]]) {
    threadgroup typename T::bits qs[8][256];
    const uint tid = lt.x;
    const uint m = tg.x * RX_TG + tid;
    const uint q_grp = tg.y;
    const uint il = q_grp % P.q_c;
    const uint bhk = q_grp / P.q_c;
    const uint hk = bhk % P.hkv;
    const uint b = bhk / P.hkv;
    const uint i = P.q_i0 + il;
    const uint G = P.h / P.hkv;

    for (uint g = 0; g < P.gc; ++g) {
        const uint h = hk * G + P.g0 + g;
        device const typename T::bits* q_ptr = Q + ((ulong(b) * P.h + h) * P.tq + i) * P.d;
        for (uint dd = tid; dd < P.d; dd += RX_TG) {
            qs[g][dd] = q_ptr[dd];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = min(counts[ulong(b) * P.tq + i], P.max_keys);
    if (m >= cnt) return;
    const uint idx = key_idx[(ulong(b) * P.tq + i) * P.max_keys + m];
    if (idx >= P.cap) {
        for (uint g = 0; g < P.gc; ++g) {
            const uint h = hk * G + P.g0 + g;
            S[((ulong(b) * P.h + h) * P.q_c + il) * P.max_keys + m] = T::store(as_type<float>(CANONICAL_NAN_F32));
        }
        return;
    }
    device const typename KV::bits* k_ptr = K + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs + ulong(idx) * P.d;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint dd = 0; dd < P.d; ++dd) {
        const float kv = KV::load(k_ptr[dd]);
        for (uint g = 0; g < P.gc; ++g) {
            acc[g] = fma(T::load(qs[g][dd]), kv, acc[g]);
        }
    }
    for (uint g = 0; g < P.gc; ++g) {
        float s = rx_round<T>(acc[g]);
        s = rx_round<T>(s * P.scale);
        const uint h = hk * G + P.g0 + g;
        S[((ulong(b) * P.h + h) * P.q_c + il) * P.max_keys + m] = T::store(s);
    }
}

// Stage 2: per `(b, h, il)` row (`B * H * q_c` threadgroups of `RX_TG` threads), exact 256-lane
// softmax over `0..counts[b, i]` in place.
template <typename T>
[[kernel]] void qsa_softmax(device typename T::bits*  S      [[buffer(0)]],
                            device const uint*        counts [[buffer(1)]],
                            constant RxQsaAttnParams& P      [[buffer(2)]],
                            uint row  [[threadgroup_position_in_grid]],
                            uint t    [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    const uint il = row % P.q_c;
    const uint b = row / (P.h * P.q_c);
    const uint i = P.q_i0 + il;
    const uint cnt = min(counts[ulong(b) * P.tq + i], P.max_keys);
    if (cnt == 0) return;
    device typename T::bits* s_row = S + ulong(row) * P.max_keys;
    float m = -INFINITY;
    for (uint j = t; j < cnt; j += RX_TG) m = rx_max(m, rx_flush(T::load(s_row[j])));
    m = rx_tg_max(m, partial, lane, sg);
    float s = 0.0f;
    for (uint j = t; j < cnt; j += RX_TG) s = s + rx_exp(T::load(s_row[j]) - m);
    s = rx_tg_sum(s, partial, lane, sg);
    for (uint j = t; j < cnt; j += RX_TG) s_row[j] = T::store(rx_exp(T::load(s_row[j]) - m) / s);
}

// Stage 3: O[b, h, i, dd] = dot_chain(m = 0..cnt-1, p[m], V[idx[m], dd]), sharing each
// gathered `V[idx[m], dd]` read across `gc <= 8` GQA query heads. Grid `(d, B * Hkv * q_c)`.
template <typename T, typename KV>
[[kernel]] void qsa_pv(device const typename T::bits*  S       [[buffer(0)]],
                       device const typename KV::bits* V       [[buffer(1)]],
                       device const uint*              key_idx [[buffer(2)]],
                       device const uint*              counts  [[buffer(3)]],
                       device typename T::bits*        O       [[buffer(4)]],
                       constant RxQsaAttnParams&       P       [[buffer(5)]],
                       uint3 gid [[thread_position_in_grid]]) {
    const uint dd = gid.x, q_grp = gid.y;
    if (dd >= P.d || q_grp >= P.b * P.hkv * P.q_c) return;
    const uint il = q_grp % P.q_c;
    const uint bhk = q_grp / P.q_c;
    const uint hk = bhk % P.hkv;
    const uint b = bhk / P.hkv;
    const uint i = P.q_i0 + il;
    const uint G = P.h / P.hkv;
    const uint cnt = min(counts[ulong(b) * P.tq + i], P.max_keys);
    if (cnt == 0) {
        for (uint g = 0; g < P.gc; ++g) {
            const uint h = hk * G + P.g0 + g;
            O[((ulong(b) * P.h + h) * P.tq + i) * P.d + dd] = T::store(as_type<float>(CANONICAL_NAN_F32));
        }
        return;
    }
    device const uint* idx_row = key_idx + (ulong(b) * P.tq + i) * P.max_keys;
    device const typename KV::bits* v_head = V + ulong(b) * P.kv_bs + ulong(hk) * P.kv_hs + dd;
    const ulong p_stride = ulong(P.q_c) * P.max_keys;
    device const typename T::bits* p0 = S + ((ulong(b) * P.h + hk * G + P.g0) * P.q_c + il) * P.max_keys;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint m = 0;
    for (; m + 16u <= cnt; m += 16u) {
        uint idx_u[16];
        float vv_u[16];
        _Pragma("unroll") for (uint u = 0; u < 16u; ++u) {
            idx_u[u] = idx_row[m + u];
        }
        _Pragma("unroll") for (uint u = 0; u < 16u; ++u) {
            const uint idx = idx_u[u];
            vv_u[u] = idx < P.cap ? KV::load(v_head[ulong(idx) * P.d]) : as_type<float>(CANONICAL_NAN_F32);
        }
        _Pragma("unroll") for (uint u = 0; u < 16u; ++u) {
            const float vv = vv_u[u];
            for (uint g = 0; g < P.gc; ++g) {
                acc[g] = fma(T::load(p0[ulong(g) * p_stride + m + u]), vv, acc[g]);
            }
        }
    }
    for (; m < cnt; ++m) {
        const uint idx = idx_row[m];
        const float vv = idx < P.cap ? KV::load(v_head[ulong(idx) * P.d]) : as_type<float>(CANONICAL_NAN_F32);
        for (uint g = 0; g < P.gc; ++g) {
            acc[g] = fma(T::load(p0[ulong(g) * p_stride + m]), vv, acc[g]);
        }
    }
    for (uint g = 0; g < P.gc; ++g) {
        const uint h = hk * G + P.g0 + g;
        O[((ulong(b) * P.h + h) * P.tq + i) * P.d + dd] = T::store(acc[g]);
    }
}

#define RX_INST_QSA_KV(N, T, KV)                         \
    RX_INSTANTIATE("qsa_scores_" N, qsa_scores, T, KV)   \
    RX_INSTANTIATE("qsa_pv_" N, qsa_pv, T, KV)

RX_INST_QSA_KV("f32", RxF32, RxF32)
RX_INST_QSA_KV("f16", RxF16, RxF16)
RX_INST_QSA_KV("bf16", RxBF16, RxBF16)
RX_INST_QSA_KV("f32_kvf16", RxF32, RxF16)
RX_INST_QSA_KV("f32_kvbf16", RxF32, RxBF16)

RX_INSTANTIATE("qsa_softmax_f32", qsa_softmax, RxF32)
RX_INSTANTIATE("qsa_softmax_f16", qsa_softmax, RxF16)
RX_INSTANTIATE("qsa_softmax_bf16", qsa_softmax, RxBF16)

kernel void qsa_attn_params_layout(constant RxQsaAttnParams& P [[buffer(0)]],
                                   device uint*              y [[buffer(1)]],
                                   uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        y[0] = uint(sizeof(RxQsaAttnParams));
        y[1] = P.b; y[2] = P.h; y[3] = P.hkv; y[4] = P.tq; y[5] = P.max_keys; y[6] = P.cap; y[7] = P.d;
        y[8] = P.kv_bs; y[9] = P.kv_hs; y[10] = P.q_i0; y[11] = P.q_c; y[12] = P.g0; y[13] = P.gc;
        y[14] = as_type<uint>(P.scale);
    }
}
