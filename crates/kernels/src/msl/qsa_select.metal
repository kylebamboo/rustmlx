// On-device QSA block top-k selection, ascending block->key expansion, and causal tail append
// (docs/FP_CONTRACT_QWEN4.md §3.4).

// Must match `kernels::QsaSelectParams::to_bytes`.
struct RxQsaSelectParams {
    uint b, tq, pool_width, n_pool, offset, r, b_top, max_keys;
};

// Fast single-dispatch QSA block top-k + ascending block->key expansion + tail append when
// `P.n_pool <= RX_MOE_MAX_E` (4096 complete blocks = `T_k <= 16,387` at `r = 4`).
// Uses a 4-pass 256-bin radix order-statistic search (12 barriers total vs 81 bitonic barriers).
// Writes `out[0 .. B*Tq]` = `counts[b, i]` and `out[B*Tq .. B*Tq*(1 + max_keys)]` = `key_idx`.
[[kernel]] void qsa_select_small(device const float*         s_vis [[buffer(0)]],
                                 device uint*                out   [[buffer(1)]],
                                 constant RxQsaSelectParams& P     [[buffer(2)]],
                                 uint row  [[threadgroup_position_in_grid]],
                                 uint tid  [[thread_position_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint keys[RX_MOE_MAX_E];
    threadgroup atomic_uint hist[RX_TG];
    threadgroup uint sg_sums[RX_TG / RX_SIMD];
    threadgroup uint3 rad_state;
    const uint bt = P.b * P.tq;
    if (row >= bt) return;
    const uint i = row % P.tq;
    const uint p1 = P.offset + i + 1u;
    const uint nv = min(p1 / P.r, P.n_pool);
    const uint kb = min(nv, P.b_top);
    const uint tail_start = nv * P.r;
    const uint tail_len = p1 - tail_start;
    const uint m_i = kb * P.r + tail_len;
    if (tid == 0u) out[row] = m_i;
    device uint* idx_out = out + ulong(bt) + ulong(row) * P.max_keys;
    if (kb == nv) {
        for (uint col = tid; col < P.max_keys; col += RX_TG) {
            idx_out[col] = col < m_i ? col : 0u;
        }
        return;
    }
    device const float* s_row = s_vis + ulong(row) * P.pool_width;
    for (uint bl = tid; bl < nv; bl += RX_TG) {
        keys[bl] = rx_desc_key(s_row[bl]);
    }
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = (3u - pass) * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        if (pass == 0u && tid == 0u) rad_state = uint3(0u, 0u, kb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cur_pfx = rad_state.x, cur_msk = rad_state.y;
        for (uint bl = tid; bl < nv; bl += RX_TG) {
            const uint k = keys[bl];
            if ((k & cur_msk) == cur_pfx) {
                atomic_fetch_add_explicit(&hist[(k >> shift) & 0xffu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uint s8 = 0u, c8[8];
            _Pragma("unroll") for (uint j = 0u; j < 8u; ++j) {
                c8[j] = atomic_load_explicit(&hist[lane * 8u + j], memory_order_relaxed);
                s8 += c8[j];
            }
            const uint base8 = simd_prefix_exclusive_sum(s8);
            const uint cur_rem = rad_state.z;
            if (base8 <= cur_rem && cur_rem < base8 + s8) {
                uint acc = base8;
                for (uint j = 0u; j < 8u; ++j) {
                    if (cur_rem < acc + c8[j]) {
                        const uint b_win = lane * 8u + j;
                        rad_state = uint3(cur_pfx | (b_win << shift), cur_msk | (0xffu << shift), cur_rem - acc);
                        break;
                    }
                    acc += c8[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thresh = rad_state.x, ties_needed = rad_state.z;
    uint blk_pos = 0u, tie_seen = 0u;
    for (uint base = 0u; base < nv; base += RX_TG) {
        const uint bl = base + tid;
        const bool in_n = bl < nv;
        const uint k = in_n ? keys[bl] : 0xffffffffu;
        uint tie_chunk = 0u;
        const uint tie_pos = rx_tg_excl_scan_u32(uint(in_n && k == thresh), lane, sg, sg_sums, tie_chunk);
        const uint flag = uint(in_n && (k < thresh || (k == thresh && (tie_seen + tie_pos) < ties_needed)));
        tie_seen += tie_chunk;
        uint chunk_sum = 0u;
        const uint pos = rx_tg_excl_scan_u32(flag, lane, sg, sg_sums, chunk_sum);
        if (flag != 0u) {
            const uint dst = (blk_pos + pos) * P.r, src = bl * P.r;
            for (uint sub = 0u; sub < P.r; ++sub) idx_out[dst + sub] = src + sub;
        }
        blk_pos += chunk_sum;
    }
    for (uint col = kb * P.r + tid; col < P.max_keys; col += RX_TG) {
        const uint t = col - kb * P.r;
        idx_out[col] = t < tail_len ? (tail_start + t) : 0u;
    }
}

// On-device large-pool path (`P.n_pool > 4096`, up to `2^24` blocks) via global 64-bit bitonic sort.
[[kernel]] void qsa_select_init_keys(device const float*         s_vis [[buffer(0)]],
                                     device ulong*               keys  [[buffer(1)]],
                                     constant RxQsaSelectParams& P     [[buffer(2)]],
                                     constant uint&              npow2 [[buffer(3)]],
                                     constant uint&              total [[buffer(4)]],
                                     uint g [[thread_position_in_grid]]) {
    if (g >= total) return;
    const uint row = g / npow2;
    const uint bl = g % npow2;
    const uint i = row % P.tq;
    const uint nv = min((P.offset + i + 1u) / P.r, P.n_pool);
    keys[g] = bl < nv
        ? ((ulong(rx_desc_key(s_vis[ulong(row) * P.pool_width + bl])) << 32) | ulong(bl))
        : ~ulong(0);
}

[[kernel]] void qsa_select_rekey_asc(device const ulong*         keys     [[buffer(0)]],
                                     device ulong*               asc_keys [[buffer(1)]],
                                     constant RxQsaSelectParams& P        [[buffer(2)]],
                                     constant uint&              npow2    [[buffer(3)]],
                                     constant uint&              b_pow2   [[buffer(4)]],
                                     constant uint&              total_b  [[buffer(5)]],
                                     uint g [[thread_position_in_grid]]) {
    if (g >= total_b) return;
    const uint row = g / b_pow2;
    const uint u = g % b_pow2;
    const uint i = row % P.tq;
    const uint nv = min((P.offset + i + 1u) / P.r, P.n_pool);
    const uint kb = min(nv, P.b_top);
    asc_keys[g] = (kb < nv && u < kb) ? ulong(uint(keys[ulong(row) * npow2 + u])) : ~ulong(0);
}

[[kernel]] void qsa_select_emit_large(device const ulong*         asc_keys  [[buffer(0)]],
                                      device uint*                out       [[buffer(1)]],
                                      constant RxQsaSelectParams& P         [[buffer(2)]],
                                      constant uint&              b_pow2    [[buffer(3)]],
                                      constant uint&              total_out [[buffer(4)]],
                                      uint g [[thread_position_in_grid]]) {
    if (g >= total_out) return;
    const uint bt = P.b * P.tq;
    const uint stride_out = 1u + P.max_keys;
    const uint row = g / stride_out;
    const uint slot = g % stride_out;
    const uint i = row % P.tq;
    const uint p1 = P.offset + i + 1u;
    const uint nv = min(p1 / P.r, P.n_pool);
    const uint kb = min(nv, P.b_top);
    const uint tail_start = nv * P.r;
    const uint tail_len = p1 - tail_start;
    const uint m_i = kb * P.r + tail_len;
    if (slot == 0u) {
        out[row] = m_i;
        return;
    }
    const uint col = slot - 1u;
    device uint* idx_out = out + ulong(bt) + ulong(row) * P.max_keys;
    if (kb == nv) {
        idx_out[col] = col < m_i ? col : 0u;
    } else if (col < kb * P.r) {
        const uint u = col / P.r;
        const uint sub = col % P.r;
        const uint bl = uint(asc_keys[ulong(row) * b_pow2 + u]);
        idx_out[col] = bl * P.r + sub;
    } else if (col < m_i) {
        idx_out[col] = tail_start + (col - kb * P.r);
    } else {
        idx_out[col] = 0u;
    }
}

kernel void qsa_select_params_layout(constant RxQsaSelectParams& P [[buffer(0)]],
                                     device uint*                y [[buffer(1)]],
                                     uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        y[0] = uint(sizeof(RxQsaSelectParams));
        y[1] = P.b; y[2] = P.tq; y[3] = P.pool_width; y[4] = P.n_pool;
        y[5] = P.offset; y[6] = P.r; y[7] = P.b_top; y[8] = P.max_keys;
    }
}
