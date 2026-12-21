// Tier T1 simdgroup_matrix Flash Attention prefill (`ExecMode::Fast`).
// Computes `O [B, H, Tq, D] = softmax(scale * Q @ K^T + mask) @ V` using hardware
// `simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8` and `fast::exp2` online
// softmax.
//   - 128 threads (4 simdgroups), Br = 32 query rows (8 per SG), Bc = 32 key/value rows
//   - Supports GQA (H % Hkv == 0), causal mask + offset, sliding window, symmetric bidirectional window, and strided KV head views
//   - Head dimensions D in {64, 128} (here) and {256, 512} (`t1_attn_flash_prefill_wide` in flash_attn_wide_t1.metal), Q/O in {f32, f16, bf16}, KV in {Q's dtype, f16, bf16}.

struct T1FlashAttnParams {
    uint b, h, hkv, tq;
    uint tk, d, offset, window;
    uint mask_mode, vec4; // mask_mode: 0 = None, 1 = Causal, 2 = BidirectionalWindow (|i - j| <= window); vec4: 1 when Q/K/V offsets and kv_hs allow vec4 loads
    float scale;
    float _pad2;
    ulong kv_hs;
    ulong k_off;
    ulong v_off;
};

template <typename T>
inline half4 t1_fa_load_half4(device const T* p) {
    return half4(
        half(t1_to_f32(p[0])),
        half(t1_to_f32(p[1])),
        half(t1_to_f32(p[2])),
        half(t1_to_f32(p[3]))
    );
}
template <> inline half4 t1_fa_load_half4<half>(device const half* p) {
    return *(device const half4*)p;
}
template <> inline half4 t1_fa_load_half4<float>(device const float* p) {
    return half4(*(device const float4*)p);
}
template <> inline half4 t1_fa_load_half4<bfloat>(device const bfloat* p) {
    return half4(float4(*(device const bfloat4*)p));
}

// Four elements from `p` as half: one vector load when `vec4` (offsets known 4-aligned), else scalar.
template <typename T>
inline half4 t1_fa_load4(device const T* p, bool vec4) {
    return vec4 ? t1_fa_load_half4<T>(p) : half4(half(t1_to_f32(p[0])), half(t1_to_f32(p[1])), half(t1_to_f32(p[2])), half(t1_to_f32(p[3])));
}

// Element `i` of an 8x8 simdgroup fragment held by `lane`: row `fm`, columns `fn` and `fn + 1`
// (the layout `thread_elements()` exposes; rows are shared by the four lanes that differ in
// lane bits 0 and 3, so a row reduction is a shuffle-xor over 1 and 8).
inline ushort2 t1_fa_frag_coord(ushort lane) {
    return ushort2(((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u), ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u);
}

// Stage a [32, D] tile of K or V (rows >= `rows_valid` zero) as half; `vec4` is uniform across the grid.
template <typename T, uint D>
inline void t1_fa_stage_tile(threadgroup half (*dst)[D + 8], device const T* src, uint k0, uint rows_valid, uint tid, bool vec4) {
    constexpr uint D4 = D / 4;
    if (vec4) {
        _Pragma("unroll") for (uint idx = tid; idx < 32u * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint c = (idx % D4) << 2;
            *(threadgroup half4*)&dst[r][c] = (k0 + r < rows_valid) ? t1_fa_load_half4<T>(src + ulong(k0 + r) * D + c) : half4(0.0h);
        }
    } else {
        _Pragma("unroll") for (uint idx = tid; idx < 32u * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint c = (idx % D4) << 2;
            half4 v = half4(0.0h);
            if (k0 + r < rows_valid) {
                device const T* p = src + ulong(k0 + r) * D + c;
                v = half4(half(t1_to_f32(p[0])), half(t1_to_f32(p[1])), half(t1_to_f32(p[2])), half(t1_to_f32(p[3])));
            }
            *(threadgroup half4*)&dst[r][c] = v;
        }
    }
}

// Prefill flash attention, D in {64, 128}: BR = 32 query rows (4 simdgroups x 8 rows), BC = 32 keys.
// S = Q K^T stays in registers: the online softmax runs on each lane's fragment elements (row max / sum
// by shuffle-xor), P goes straight into half fragments for P V, so there is no S / P round trip through
// threadgroup memory and the only barriers are the K and V tile loads (vectorised, whole head dim at
// once). Q is staged once in threadgroup memory; its fragments are reloaded from there for every key tile.
template <typename QT, typename KVT, uint D>
[[kernel]] void t1_attn_flash_prefill(
    device const QT*            Q [[buffer(0)]],
    device const KVT*           K [[buffer(1)]],
    device const KVT*           V [[buffer(2)]],
    device QT*                  O [[buffer(3)]],
    constant T1FlashAttnParams& P [[buffer(4)]],
    uint3                       tg [[threadgroup_position_in_grid]],
    uint                        tid [[thread_index_in_threadgroup]],
    uint                        sg_id [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BR = 32;
    constexpr uint BC = 32;
    constexpr uint STRIDE = D + 8;
    constexpr uint DB = D / 8;
    constexpr uint D4 = D / 4;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.402823466e+38f; // finite sentinel safe under math_mode(fast)

    const uint q0 = tg.x * BR;
    const uint bh = tg.y;
    const uint b = bh / P.h;
    const uint h = bh % P.h;
    if (b >= P.b || q0 >= P.tq) return;

    const bool vec4 = P.vec4 != 0u;
    const uint kv_h = h / (P.h / P.hkv);
    const ulong q_base = (ulong(bh) * P.tq) * D;
    const ulong k_base = P.k_off + ulong(b * P.hkv + kv_h) * P.kv_hs;
    const ulong v_base = P.v_off + ulong(b * P.hkv + kv_h) * P.kv_hs;

    threadgroup half Qs[BR][STRIDE];
    threadgroup half KVs[BC][STRIDE];

    t1_fa_stage_tile<QT, D>(Qs, Q + q_base, q0, P.tq, tid, vec4);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_r0 = sg_id * 8u;

    const ushort2 fc = t1_fa_frag_coord(ushort(lane));
    const uint fm = fc.x;
    const uint fn = fc.y;
    const uint gq_row = q0 + sg_r0 + fm; // the query row this lane's fragment elements belong to
    const float scale_log2 = P.scale * LOG2E;

    float m_row = NEG_LARGE; // running max in the scaled log2 domain
    float l_row = 0.0f;      // this lane's partial sum (reduced across the row's four lanes at the end)

    simdgroup_float8x8 o_acc[DB];
    _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
        o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_last = min(q0 + BR - 1u, P.tq - 1u);
    uint k_start = 0u;
    uint k_end = P.tk;
    if (P.mask_mode == 1u) {
        k_end = min(P.tk, P.offset + q_last + 1u);
        if (P.window > 0u && P.offset + q0 + 1u > P.window) {
            k_start = (P.offset + q0 + 1u - P.window) & ~31u;
        }
    } else if (P.mask_mode == 2u) {
        k_start = (q0 > P.window) ? (q0 - P.window) : 0u;
        k_end = uint(min(ulong(P.tk), ulong(q_last) + ulong(P.window) + 1ul));
    }

    for (uint k0 = k_start; k0 < k_end; k0 += BC) {
        threadgroup_barrier(mem_flags::mem_threadgroup); // previous tile (or Q stage) consumed
        t1_fa_stage_tile<KVT, D>(KVs, K + k_base, k0, P.tk, tid, vec4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[4];
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
            if ((db & 3u) == 0u) simdgroup_barrier(mem_flags::mem_none); // keep the compiler from hoisting every fragment load
            simdgroup_half8x8 mq;
            simdgroup_load(mq, &Qs[sg_r0][db * 8u], STRIDE);
            _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, &KVs[j * 8u][db * 8u], STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[j], mq, mk, s_acc[j]);
            }
        }

        // Masked, scaled scores of this lane's fragment elements (`sv`) and their validity (`valid`) stay in
        // registers for the softmax. V reuses KVs, so the V tile is only written after every simdgroup has
        // finished reading K (barrier below).
        float sv[8];
        bool valid[8];
        float rmax = NEG_LARGE;
        const uint q_abs = P.offset + gq_row;
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            _Pragma("unroll") for (uint e = 0; e < 2u; ++e) {
                const uint k_pos = k0 + j * 8u + fn + e;
                bool ok = (k_pos < P.tk) && (gq_row < P.tq);
                if (ok && P.mask_mode == 1u) {
                    ok = (k_pos <= q_abs);
                    if (ok && P.window > 0u) {
                        ok = (q_abs < P.window || k_pos > q_abs - P.window);
                    }
                } else if (ok && P.mask_mode == 2u) {
                    const uint dist = (gq_row >= k_pos) ? (gq_row - k_pos) : (k_pos - gq_row);
                    ok = (dist <= P.window);
                }
                const float v = ok ? s_acc[j].thread_elements()[e] * scale_log2 : NEG_LARGE;
                valid[j * 2u + e] = ok;
                sv[j * 2u + e] = v;
                rmax = max(rmax, v);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));

        float alpha = 1.0f;
        float new_m = m_row;
        if (rmax > NEG_LARGE) { // at least one valid key for this row in the tile
            new_m = max(m_row, rmax);
            alpha = (m_row > NEG_LARGE) ? fast::exp2(m_row - new_m) : 0.0f;
        }
        float psum = 0.0f;
        simdgroup_half8x8 mp[4];
        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            half2 ph;
            _Pragma("unroll") for (uint e = 0; e < 2u; ++e) {
                const float p = valid[j * 2u + e] ? fast::exp2(sv[j * 2u + e] - new_m) : 0.0f;
                psum += p;
                ph[e] = half(p);
            }
            mp[j].thread_elements()[0] = ph[0];
            mp[j].thread_elements()[1] = ph[1];
        }
        l_row = l_row * alpha + psum;
        m_row = new_m;
        // Rescale O by diag(alpha) with a matrix multiply: writing accumulator elements through
        // thread_elements() is several times slower than the MMA it replaces. Skipped (uniformly)
        // when no row's running max moved, which is the common case after the first tiles.
        if (simd_any(alpha != 1.0f)) {
            simdgroup_float8x8 dg;
            dg.thread_elements()[0] = (fm == fn) ? alpha : 0.0f;
            dg.thread_elements()[1] = (fm == fn + 1u) ? alpha : 0.0f;
            const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
                simdgroup_multiply_accumulate(o_acc[db], dg, o_acc[db], zero);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup); // every simdgroup is done with the K tile
        t1_fa_stage_tile<KVT, D>(KVs, V + v_base, k0, P.tk, tid, vec4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll") for (uint j = 0; j < 4u; ++j) {
            _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
                if ((db & 3u) == 0u) simdgroup_barrier(mem_flags::mem_none);
                simdgroup_half8x8 mv;
                simdgroup_load(mv, &KVs[j * 8u][db * 8u], STRIDE);
                simdgroup_multiply_accumulate(o_acc[db], mp[j], mv, o_acc[db]);
            }
        }
    }

    // Epilogue: reduce the row sum over the row's four lanes, normalise, store.
    l_row += simd_shuffle_xor(l_row, ushort(1));
    l_row += simd_shuffle_xor(l_row, ushort(8));
    const float qnan = as_type<float>(0x7fc00000u); // lint:allow
    threadgroup_barrier(mem_flags::mem_threadgroup); // other simdgroups may still read the last V tile
    threadgroup float* cs = (threadgroup float*)&KVs[0][0] + sg_id * 64u;
    _Pragma("unroll") for (uint db = 0; db < DB; ++db) {
        simdgroup_store(o_acc[db], cs, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (gq_row < P.tq) {
            _Pragma("unroll") for (uint e = 0; e < 2u; ++e) {
                O[q_base + ulong(gq_row) * D + db * 8u + fn + e] = t1_from_f32<QT>(l_row > 0.0f ? cs[fm * 8u + fn + e] / l_row : qnan);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define RX_T1_FLASH_INST(DTAG, QT, KVT, D)                                                         \
    template [[host_name("t1_attn_flash_prefill_d" #D "_" #DTAG)]]                                 \
    [[kernel]] void t1_attn_flash_prefill<QT, KVT, D>(                                             \
        device const QT*, device const KVT*, device const KVT*, device QT*,                        \
        constant T1FlashAttnParams&, uint3, uint, uint, uint);

#define RX_T1_FLASH_ALL_D(DTAG, QT, KVT)                                                           \
    RX_T1_FLASH_INST(DTAG, QT, KVT, 64)                                                            \
    RX_T1_FLASH_INST(DTAG, QT, KVT, 128)

RX_T1_FLASH_ALL_D(f32, float, float)
RX_T1_FLASH_ALL_D(f16, half, half)
RX_T1_FLASH_ALL_D(bf16, bfloat, bfloat)
RX_T1_FLASH_ALL_D(f32_kvf16, float, half)
RX_T1_FLASH_ALL_D(f32_kvbf16, float, bfloat)
