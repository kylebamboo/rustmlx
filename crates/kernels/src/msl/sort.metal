// Row sorts, inverse permutations, gathers and prefix sums. Twin of
// crates/reference/src/sort.rs and reference::index::gather_last.
//
// Sort: each row of n elements becomes npow2 (next power of two) 64-bit keys
// (K(x) << 32 | index), padded with ~0. Keys are unique, so the sorted order is unique and
// any correct network yields it: here a bitonic network, run as global compare-exchange
// steps for large distances and threadgroup-memory passes for distances < RX_SORT_BLOCK.

constant constexpr uint RX_SORT_BLOCK = 2048; // keys per threadgroup pass (16 KB)
constant constexpr uint RX_SORT_TPG = 256;    // threads per threadgroup pass

// Total-order key (reference::sort::sort_key): NaN last, -0 == +0, subnormals flushed.
static inline uint rx_sort_key(float x) {
    uint b = as_type<uint>(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;
    b = as_type<uint>(rx_flush(x));
    if ((b & 0x7fffffffu) == 0u) return 0x80000000u;
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

template <typename T>
[[kernel]] void sort_keys(device const typename T::bits* x [[buffer(0)]],
                          device ulong*                  keys [[buffer(1)]],
                          constant uint&                 n [[buffer(2)]],
                          constant uint&             x_off [[buffer(3)]],
                          constant uint&             npow2 [[buffer(4)]],
                          constant uint&             total [[buffer(5)]],
                          uint g [[thread_position_in_grid]]) {
    if (g >= total) return;
    const uint r = g / npow2, p = g % npow2;
    keys[g] = p < n ? ((ulong(rx_sort_key(T::load(x[x_off + ulong(r) * n + p]))) << 32) | ulong(p)) : ~ulong(0);
}
RX_INSTANTIATE("sort_keys_f32", sort_keys, RxF32)
RX_INSTANTIATE("sort_keys_f16", sort_keys, RxF16)
RX_INSTANTIATE("sort_keys_bf16", sort_keys, RxBF16)

static inline void rx_sort_cmpx(thread ulong& a, thread ulong& b, bool asc) {
    if (asc ? (a > b) : (a < b)) {
        const ulong t = a;
        a = b;
        b = t;
    }
}

// One global compare-exchange step (distance j, stage k) over rows of npow2 keys.
[[kernel]] void sort_bitonic_step(device ulong*  keys  [[buffer(0)]],
                                  constant uint& j     [[buffer(1)]],
                                  constant uint& k     [[buffer(2)]],
                                  constant uint& npow2 [[buffer(3)]],
                                  constant uint& total [[buffer(4)]],
                                  uint g [[thread_position_in_grid]]) {
    if (g >= total) return;
    const uint t = g & (npow2 - 1u);
    const uint l = t ^ j;
    if (l <= t) return;
    const uint h = g - t + l;
    ulong a = keys[g], b = keys[h];
    rx_sort_cmpx(a, b, (t & k) == 0u);
    keys[g] = a;
    keys[h] = b;
}

// Stages k_start..=k_end (doubling), each with distances min(k, bs)/2 .. 1, on blocks of
// bs = min(npow2, RX_SORT_BLOCK) keys in threadgroup memory. Every distance is < bs, so each
// block is independent; the direction uses the key's position within its row.
[[kernel]] void sort_bitonic_local(device ulong*  keys    [[buffer(0)]],
                                   constant uint& k_start [[buffer(1)]],
                                   constant uint& k_end   [[buffer(2)]],
                                   constant uint& npow2   [[buffer(3)]],
                                   uint tg [[threadgroup_position_in_grid]],
                                   uint t  [[thread_position_in_threadgroup]]) {
    threadgroup ulong s[RX_SORT_BLOCK];
    const uint bs = min(npow2, RX_SORT_BLOCK);
    const ulong base = ulong(tg) * bs;
    const uint row_pos = uint(base & ulong(npow2 - 1u));
    for (uint i = t; i < bs; i += RX_SORT_TPG) s[i] = keys[base + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = k_start; k <= k_end; k <<= 1) {
        for (uint j = min(k, bs) >> 1; j > 0u; j >>= 1) {
            for (uint q = t; q < bs / 2u; q += RX_SORT_TPG) {
                const uint i = ((q & ~(j - 1u)) << 1) | (q & (j - 1u));
                ulong a = s[i], b = s[i | j];
                rx_sort_cmpx(a, b, ((row_pos + i) & k) == 0u);
                s[i] = a;
                s[i | j] = b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = t; i < bs; i += RX_SORT_TPG) keys[base + i] = s[i];
}

// Sorted indices: out[r, p] = low word of keys[r, p] (p < n).
[[kernel]] void sort_emit(device const ulong* keys  [[buffer(0)]],
                          device uint*        out   [[buffer(1)]],
                          constant uint&      n     [[buffer(2)]],
                          constant uint&      npow2 [[buffer(3)]],
                          constant uint&      total [[buffer(4)]],
                          uint g [[thread_position_in_grid]]) {
    if (g >= total) return;
    const uint r = g / n, p = g % n;
    out[g] = uint(keys[ulong(r) * npow2 + p]);
}

// ranks[r, idx[r, p]] = p for a row-wise permutation idx (reference::sort::invert_permutation).
[[kernel]] void invert_permutation(device const uint* idx   [[buffer(0)]],
                                   device uint*       out   [[buffer(1)]],
                                   constant uint&     n     [[buffer(2)]],
                                   constant uint&     i_off [[buffer(3)]],
                                   constant uint&     total [[buffer(4)]],
                                   uint g [[thread_position_in_grid]]) {
    if (g >= total) return;
    const uint r = g / n, p = g % n;
    const uint i = idx[i_off + g];
    if (i < n) out[ulong(r) * n + i] = p;
}

// out[r, j] = x[r, idx[r, j]] (bit move); an index >= n gives `oob` (canonical NaN).
template <typename B>
[[kernel]] void gather_last(device const B*    x     [[buffer(0)]],
                            device const uint* idx   [[buffer(1)]],
                            device B*          y     [[buffer(2)]],
                            constant uint&     n     [[buffer(3)]],
                            constant uint&     m     [[buffer(4)]],
                            constant uint&     x_off [[buffer(5)]],
                            constant uint&     i_off [[buffer(6)]],
                            constant uint&     oob   [[buffer(7)]],
                            constant uint&     total [[buffer(8)]],
                            uint g [[thread_position_in_grid]]) {
    if (g >= total) return;
    const uint r = g / m;
    const uint j = idx[i_off + g];
    y[g] = j < n ? x[x_off + ulong(r) * n + j] : B(oob);
}
RX_INSTANTIATE("gather_last_b32", gather_last, uint)
RX_INSTANTIATE("gather_last_b16", gather_last, ushort)

// Sequential prefix sum, one thread per row: acc = +0; acc = acc + x_j; y_j = store(acc).
template <typename T>
[[kernel]] void cumsum_rows(device const typename T::bits* x [[buffer(0)]],
                            device typename T::bits*       y [[buffer(1)]],
                            constant uint&                 n [[buffer(2)]],
                            constant uint&             x_off [[buffer(3)]],
                            constant uint&              rows [[buffer(4)]],
                            uint r [[thread_position_in_grid]]) {
    if (r >= rows) return;
    device const typename T::bits* xr = x + x_off + ulong(r) * n;
    device typename T::bits* yr = y + ulong(r) * n;
    float acc = 0.0f;
    for (uint j = 0; j < n; ++j) {
        acc = acc + T::load(xr[j]);
        yr[j] = T::store(acc);
    }
}
RX_INSTANTIATE("cumsum_rows_f32", cumsum_rows, RxF32)
RX_INSTANTIATE("cumsum_rows_f16", cumsum_rows, RxF16)
RX_INSTANTIATE("cumsum_rows_bf16", cumsum_rows, RxBF16)

// ---- shared threadgroup bitonic sort & exclusive prefix scan (moe_topk / qsa_select) --------

static inline uint rx_next_pow2(uint x) {
    if (x <= 1u) return 1u;
    uint v = x - 1u;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

// In-threadgroup bitonic sort of `(keys[0..npow2), idx[0..npow2))` ascending by `(key, idx)`
// across `RX_TG` (256) threads (`npow2` a power of two `<= 4096`; caller populates `keys`/`idx`
// and runs `threadgroup_barrier` beforehand; ends after a `threadgroup_barrier`).
// Stages with `j < RX_SIMD` (32) run in registers via `simd_shuffle_xor`, eliminating 30 of 36
// barriers at `npow2 = 256` and 60 of 78 barriers at `npow2 = 4096`.
static inline void rx_bitonic_u32_u16(threadgroup uint* keys, threadgroup ushort* idx, uint npow2, uint tid) {
    if (npow2 <= 1u) return;
    const uint lane = tid & (RX_SIMD - 1u), sg_base = tid & ~(RX_SIMD - 1u);
    const uint k_reg = min(npow2, uint(RX_SIMD));
    for (uint b = sg_base; b < npow2; b += RX_TG) {
        const uint pos = b + lane;
        uint kv = keys[pos];
        ushort iv = idx[pos];
        for (uint k = 2u; k <= k_reg; k <<= 1) {
            const bool asc = (pos & k) == 0u;
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                const uint ok = simd_shuffle_xor(kv, ushort(j));
                const ushort oi = simd_shuffle_xor(iv, ushort(j));
                const bool upper = (pos & j) != 0u;
                const bool take = (asc == upper) ? ((ok > kv) || (ok == kv && oi > iv))
                                                 : ((ok < kv) || (ok == kv && oi < iv));
                if (take) {
                    kv = ok;
                    iv = oi;
                }
            }
        }
        keys[pos] = kv;
        idx[pos] = iv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = RX_SIMD << 1; k <= npow2; k <<= 1) {
        for (uint j = k >> 1; j >= RX_SIMD; j >>= 1) {
            for (uint q = tid; q < npow2 / 2u; q += RX_TG) {
                const uint i = ((q & ~(j - 1u)) << 1) | (q & (j - 1u));
                const uint l = i | j;
                const uint ka = keys[i], kb = keys[l];
                const ushort ia = idx[i], ib = idx[l];
                const bool asc = (i & k) == 0u;
                const bool swap = asc ? ((ka > kb) || (ka == kb && ia > ib))
                                      : ((ka < kb) || (ka == kb && ia < ib));
                if (swap) {
                    keys[i] = kb;
                    keys[l] = ka;
                    idx[i] = ib;
                    idx[l] = ia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint b = sg_base; b < npow2; b += RX_TG) {
            const uint pos = b + lane;
            uint kv = keys[pos];
            ushort iv = idx[pos];
            const bool asc = (pos & k) == 0u;
            _Pragma("unroll") for (uint j = RX_SIMD >> 1; j > 0u; j >>= 1) {
                const uint ok = simd_shuffle_xor(kv, ushort(j));
                const ushort oi = simd_shuffle_xor(iv, ushort(j));
                const bool upper = (pos & j) != 0u;
                const bool take = (asc == upper) ? ((ok > kv) || (ok == kv && oi > iv))
                                                 : ((ok < kv) || (ok == kv && oi < iv));
                if (take) {
                    kv = ok;
                    iv = oi;
                }
            }
            keys[pos] = kv;
            idx[pos] = iv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 256-thread (`RX_TG`) exclusive prefix sum of `val`, also setting `tg_total` to the sum over
// all `RX_TG` threads (`sg_sums` has `RX_TG / RX_SIMD` = 8 `uint`s).
static inline uint rx_tg_excl_scan_u32(uint val, uint lane, uint sg, threadgroup uint* sg_sums, thread uint& tg_total) {
    const uint s_excl = simd_prefix_exclusive_sum(val);
    if (lane == RX_SIMD - 1u) {
        sg_sums[sg] = s_excl + val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sg_val = lane < (RX_TG / RX_SIMD) ? sg_sums[lane] : 0u;
    const uint sg_pref = simd_prefix_exclusive_sum(sg_val);
    const uint base = simd_shuffle(sg_pref, ushort(sg));
    tg_total = simd_shuffle(sg_pref + sg_val, ushort((RX_TG / RX_SIMD) - 1u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return base + s_excl;
}
