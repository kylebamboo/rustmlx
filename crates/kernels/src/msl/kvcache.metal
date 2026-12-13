// KV cache modes (docs/FP_CONTRACT.md "KV cache modes"). Twin of crates/reference/src/kvcache.rs.
//
// - kv_quantize / kv_dequantize: the packed (token, KV head) row of the quantised cache.
// - kv_scores / kv_softmax / kv_pv: attention of query rows over a cache buffer, each row over its
//   own visible set V(p) in logical (ascending position) order, read through the storage map
//   (sinks at rows 0..S-1, ring rows S..S+R-1). The three stages repeat the decode schedule of
//   attention.metal (same ops, same order); the differences are the per-row key list, the
//   softmax tree slot of a key (its position), and P.V chains over visible keys only.
// Storage readers: RxKvDense<T, KV> (rows of D values in KV: T, or f16/bf16 under f32 T, a 16-bit
// store widened exactly, docs/FP_CONTRACT_KV_DTYPE.md) and RxKvQuant<T, BITS> (packed rows,
// dequantised in registers as R(fma(s, q, b))).

// Must match `kernels::KvParams::to_bytes`.
struct RxKvParams {
    uint b, h, hkv, tq, d;
    uint offset;               // position of query row 0
    uint sinks, window, ring;  // window 0: unlimited; ring 0: position j at row j
    uint tk;                   // scratch row stride (most visible keys of a dispatched row)
    uint i0, c;                // this dispatch covers query rows i0 .. i0 + c of every head
    float scale;               // already rounded to the dtype
    uint kv_hs;                // storage elements between KV heads
    uint row_len;              // storage elements per position row
    uint group;                // quantised: values per group
    uint shift;                // ring 0: position j >= sinks at row j - shift (a gathered key range)
    uint nu;                   // kv_softmax_dots: keys per row of the dot-product matrix
    uint r0;                   // first row of this pass within the [b, h, c] rows (scratch row r - r0)
};

template <typename T>
static inline float rx_kv_round(float x) { return T::load(T::store(x)); }

struct RxKvVis { uint s_vis, w0, n; };

// V(p) = [0, s_vis) ∪ [w0, p]
static inline RxKvVis rx_kv_visible(uint p, constant RxKvParams& P) {
    RxKvVis v;
    v.s_vis = min(P.sinks, p + 1);
    v.w0 = P.sinks;
    if (P.window != 0 && p + 1 > P.window) v.w0 = max(v.w0, p + 1 - P.window);
    v.n = v.s_vis + (p >= v.w0 ? p - v.w0 + 1 : 0u);
    return v;
}

static inline uint rx_kv_row(uint j, constant RxKvParams& P) {
    if (j < P.sinks) return j;
    return P.ring == 0 ? j - P.shift : P.sinks + (j - P.sinks) % P.ring;
}

template <typename T, typename KV = T>
struct RxKvDense {
    typedef typename KV::bits elem;
    static float at(device const elem* row, uint dd, constant RxKvParams& P) { return KV::load(row[dd]); }
    // value dd of successive rows (index arithmetic hoisted out of P.V chains)
    struct Col {
        uint dd;
        Col(uint dd_, constant RxKvParams& P) : dd(dd_) {}
        float at(device const elem* row) const thread { return KV::load(row[dd]); }
    };
    // FMA chain over dd = 0..d-1 from +0 of q[dd] * row[dd]
    static float dot(threadgroup const typename T::bits* q, device const elem* row, constant RxKvParams& P) {
        float acc = 0.0f;
        for (uint dd = 0; dd < P.d; ++dd) acc = fma(T::load(q[dd]), KV::load(row[dd]), acc);
        return acc;
    }
};

// (scale, bias) of group g: 16-bit dtypes one word (scale low half, bias high half), f32 two words
template <typename T>
static inline void rx_kv_param(device const uint* row, uint vw, uint g, thread float& s, thread float& b) {
    if (sizeof(typename T::bits) == 4) {
        s = T::load(typename T::bits(row[vw + 2 * g]));
        b = T::load(typename T::bits(row[vw + 2 * g + 1]));
    } else {
        uint w = row[vw + g];
        s = T::load(typename T::bits(w & 0xffffu));
        b = T::load(typename T::bits(w >> 16));
    }
}

template <typename T, uint BITS>
struct RxKvQuant {
    typedef uint elem;
    static float at(device const uint* row, uint dd, constant RxKvParams& P) {
        const uint per = 32u / BITS;
        float q = float((row[dd / per] >> ((dd % per) * BITS)) & ((1u << BITS) - 1u)); // exact
        float s, b;
        rx_kv_param<T>(row, P.d * BITS / 32u, dd / P.group, s, b);
        return rx_kv_round<T>(fma(s, q, b));
    }
    struct Col {
        uint wi, sh, pi;
        Col(uint dd, constant RxKvParams& P) {
            const uint per = 32u / BITS, g = dd / P.group;
            wi = dd / per;
            sh = (dd % per) * BITS;
            pi = P.d * BITS / 32u + (sizeof(typename T::bits) == 4 ? 2 * g : g);
        }
        float at(device const uint* row) const thread {
            float q = float((row[wi] >> sh) & ((1u << BITS) - 1u));
            float s, b;
            if (sizeof(typename T::bits) == 4) {
                s = T::load(typename T::bits(row[pi]));
                b = T::load(typename T::bits(row[pi + 1]));
            } else {
                uint w = row[pi];
                s = T::load(typename T::bits(w & 0xffffu));
                b = T::load(typename T::bits(w >> 16));
            }
            return rx_kv_round<T>(fma(s, q, b));
        }
    };
    // the same chain as RxKvDense::dot over the dequantised row: each word and each group's
    // parameters loaded once
    static float dot(threadgroup const typename T::bits* q, device const uint* row, constant RxKvParams& P) {
        const uint per = 32u / BITS, vw = P.d * BITS / 32u;
        float acc = 0.0f;
        for (uint g = 0; g < P.d / P.group; ++g) {
            float s, b;
            rx_kv_param<T>(row, vw, g, s, b);
            for (uint w = g * P.group / per; w < (g + 1) * P.group / per; ++w) {
                const uint word = row[w];
                for (uint u = 0; u < per; ++u) {
                    float x = rx_kv_round<T>(fma(s, float((word >> (u * BITS)) & ((1u << BITS) - 1u)), b));
                    acc = fma(T::load(q[w * per + u]), x, acc);
                }
            }
        }
        return acc;
    }
};

// ---- quantise / dequantise ------------------------------------------------------------------

// One thread per (row, group). X [rows, d] row-major; Y [rows, row words].
template <typename T, uint BITS>
[[kernel]] void kv_quantize(device const typename T::bits* X [[buffer(0)]],
                            device uint*                   Y [[buffer(1)]],
                            constant uint& rows  [[buffer(2)]],
                            constant uint& d     [[buffer(3)]],
                            constant uint& group [[buffer(4)]],
                            uint gid [[thread_position_in_grid]]) {
    const uint gpr = d / group;
    if (gid >= rows * gpr) return;
    const uint row = gid / gpr, g = gid % gpr;
    const uint vw = d * BITS / 32u, pw = sizeof(typename T::bits) == 4 ? 2u : 1u;
    device const typename T::bits* x = X + ulong(row) * d + g * group;
    device uint* y = Y + ulong(row) * (vw + gpr * pw);
    const float levels = float((1u << BITS) - 1u);
    float lo = INFINITY, hi = -INFINITY;
    bool finite = true;
    for (uint k = 0; k < group; ++k) {
        float v = rx_flush(T::load(x[k]));
        finite = finite && isfinite(v);
        if (v < lo || (v == lo && signbit(v))) lo = v;   // selection, -0 < +0
        if (v > hi || (v == hi && !signbit(v))) hi = v;
    }
    const uint nan_bits = uint(T::store(as_type<float>(CANONICAL_NAN_F32)));
    uint sb = nan_bits, bb = nan_bits;
    float s = NAN, b = NAN;
    if (finite) {
        float range = hi - lo;
        float scale = range > 0.0f ? range / levels : 1.0f;
        uint sb2 = uint(T::store(scale)), bb2 = uint(T::store(lo));
        float s2 = T::load(typename T::bits(sb2)), b2 = T::load(typename T::bits(bb2));
        if (isfinite(range) && isfinite(s2) && isfinite(b2)) {
            sb = sb2; bb = bb2; s = s2; b = b2;
        }
    }
    const uint per = 32u / BITS;
    const bool ok = isfinite(s);
    for (uint w = 0; w < group / per; ++w) {
        uint word = 0;
        for (uint u = 0; u < per; ++u) {
            uint qv = 0;
            if (ok) {
                float r = rint((rx_flush(T::load(x[w * per + u])) - b) / s);
                qv = (isnan(r) || r <= 0.0f) ? 0u : (r >= levels ? uint(levels) : uint(r));
            }
            word |= qv << (u * BITS);
        }
        y[(g * group) / per + w] = word;
    }
    if (pw == 2) {
        y[vw + 2 * g] = sb;
        y[vw + 2 * g + 1] = bb;
    } else {
        y[vw + g] = sb | (bb << 16);
    }
}

// Dense rows of a quantised store: X heads of P.kv_hs words (rows of P.row_len words), the
// first P.tk rows of each of P.b * P.hkv heads -> Y [b * hkv, tk, d] row-major.
template <typename T, uint BITS>
[[kernel]] void kv_dequantize(device const uint*       X [[buffer(0)]],
                              device typename T::bits* Y [[buffer(1)]],
                              constant RxKvParams&     P [[buffer(2)]],
                              uint3 gid [[thread_position_in_grid]]) {
    const uint dd = gid.x, j = gid.y, hd = gid.z;
    if (dd >= P.d || j >= P.tk) return;
    device const uint* row = X + ulong(hd) * P.kv_hs + ulong(j) * P.row_len;
    Y[(ulong(hd) * P.tk + j) * P.d + dd] = T::store(RxKvQuant<T, BITS>::at(row, dd, P));
}

// ---- attention ------------------------------------------------------------------------------

// Row passes: a dispatch covers rows r = P.r0 + y (r = (bb * H + hh) * c + il) and holds row r's
// scores at scratch row y, so the scratch stays under the decode cap
// (docs/FP_CONTRACT_ATTENTION_SCRATCH.md). Rows never interact: the passes change no bit. A row
// past the call's rows (batch index >= B) is skipped: never read, written or scored.

// Stage 1: S[y, l] = score of the l-th visible key of row r (the masked-mode rounding sequence
// of rx_attn_score with a visible mask entry: R(dot), R(* scale), R(+ 0)). Grid (tk, pass
// rows): one thread per (key, row).
template <typename T, typename S>
[[kernel]] void kv_scores(device const typename T::bits* Q  [[buffer(0)]],
                          device const typename S::elem* K  [[buffer(1)]],
                          device typename T::bits*       Sc [[buffer(2)]],
                          constant RxKvParams&           P  [[buffer(3)]],
                          uint3 gid [[thread_position_in_grid]],
                          uint3 lt  [[thread_position_in_threadgroup]],
                          uint3 tpg [[threads_per_threadgroup]]) {
    threadgroup typename T::bits qs[256];
    const uint l = gid.x, r = P.r0 + gid.y;
    const uint il = r % P.c, hh = (r / P.c) % P.h, bb = r / (P.c * P.h);
    const uint i = P.i0 + il;
    const ulong qrow = (ulong(bb) * P.h + hh) * P.tq + i;
    const bool live = bb < P.b;
    if (live)
        for (uint dd = lt.x; dd < P.d; dd += tpg.x) qs[dd] = Q[qrow * P.d + dd];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const RxKvVis v = rx_kv_visible(P.offset + i, P);
    if (!live || l >= v.n) return;
    const uint j = l < v.s_vis ? l : v.w0 + (l - v.s_vis);
    const uint hk = hh / (P.h / P.hkv);
    device const typename S::elem* k = K + (ulong(bb) * P.hkv + hk) * ulong(P.kv_hs) + ulong(rx_kv_row(j, P)) * P.row_len;
    float acc = S::dot(qs, k, P);
    float s = rx_kv_round<T>(acc);
    s = rx_kv_round<T>(s * P.scale);
    s = rx_kv_round<T>(s + 0.0f);
    Sc[ulong(gid.y) * P.tk + l] = T::store(s);
}

// Stage 2: per row, max over the visible scores (a selection: any order), the fixed-tree sum
// with key position j in tree slot j (thread j mod RX_TG takes its positions in ascending
// order: its sinks, then its window keys), then S[r, l] <- R(exp(s - m) / sum).
template <typename T>
[[kernel]] void kv_softmax(device typename T::bits* Sc [[buffer(0)]],
                           constant RxKvParams&     P  [[buffer(1)]],
                           uint y    [[threadgroup_position_in_grid]],
                           uint t    [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    if ((P.r0 + y) / (P.c * P.h) >= P.b) return; // the whole threadgroup: no barrier is split
    const RxKvVis v = rx_kv_visible(P.offset + P.i0 + (P.r0 + y) % P.c, P);
    device typename T::bits* s_row = Sc + ulong(y) * P.tk;
    float m = -INFINITY;
    for (uint l = t; l < v.n; l += RX_TG) m = rx_max(m, rx_flush(T::load(s_row[l])));
    m = rx_tg_max(m, partial, lane, sg);
    float s = 0.0f;
    for (uint l = t; l < v.s_vis; l += RX_TG) s = s + rx_exp(T::load(s_row[l]) - m);
    const uint nw = v.n - v.s_vis;
    for (uint k = (t + RX_TG - v.w0 % RX_TG) % RX_TG; k < nw; k += RX_TG) s = s + rx_exp(T::load(s_row[v.s_vis + k]) - m);
    s = rx_tg_sum(s, partial, lane, sg);
    for (uint l = t; l < v.n; l += RX_TG) s_row[l] = T::store(rx_exp(T::load(s_row[l]) - m) / s);
}

// Multi-row calls (prefill chunks). The call's key range is gathered dense: key position j at
// column rx_kv_row(j) (sinks, then the window range shifted by P.shift), nu columns.
//
// kv_softmax_dots: Dm [b, hkv, G * tq, nu] holds R(dot_chain_d(q, k)) (a matmul computes exactly
// that chain); row r = ((bb * hkv + hk) * G + g) * tq + i is query head hk * G + g at query i.
// Per row: the score roundings R(R(dot * scale) + 0), then kv_softmax's max, position-slot tree
// and division, written to Pm (same shape) at the visible columns; every other column is +0.
// One threadgroup per row.
template <typename T>
[[kernel]] void kv_softmax_dots(device const typename T::bits* Dm [[buffer(0)]],
                                device typename T::bits*       Pm [[buffer(1)]],
                                constant RxKvParams&           P  [[buffer(2)]],
                                uint r    [[threadgroup_position_in_grid]],
                                uint t    [[thread_position_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[RX_TG / RX_SIMD];
    const uint i = r % P.tq;
    const RxKvVis v = rx_kv_visible(P.offset + i, P);
    device const typename T::bits* drow = Dm + ulong(r) * P.nu;
    device typename T::bits* prow = Pm + ulong(r) * P.nu;
    const uint nw = v.n - v.s_vis;
    // visible columns: [0, s_vis) and [c0, c0 + nw)
    const uint c0 = nw > 0 ? rx_kv_row(v.w0, P) : 0u;
    for (uint u = t; u < P.nu; u += RX_TG) {
        const bool vis = u < v.s_vis || (u >= c0 && u < c0 + nw);
        float s = 0.0f;
        if (vis) s = rx_kv_round<T>(rx_kv_round<T>(T::load(drow[u]) * P.scale) + 0.0f);
        prow[u] = T::store(s);
    }
    threadgroup_barrier(mem_flags::mem_device);
    float m = -INFINITY;
    for (uint l = t; l < v.s_vis; l += RX_TG) m = rx_max(m, rx_flush(T::load(prow[l])));
    for (uint k = t; k < nw; k += RX_TG) m = rx_max(m, rx_flush(T::load(prow[c0 + k])));
    m = rx_tg_max(m, partial, lane, sg);
    float s = 0.0f;
    for (uint l = t; l < v.s_vis; l += RX_TG) s = s + rx_exp(T::load(prow[l]) - m);
    for (uint k = (t + RX_TG - v.w0 % RX_TG) % RX_TG; k < nw; k += RX_TG) s = s + rx_exp(T::load(prow[c0 + k]) - m);
    s = rx_tg_sum(s, partial, lane, sg);
    threadgroup_barrier(mem_flags::mem_device);
    for (uint l = t; l < v.s_vis; l += RX_TG) prow[l] = T::store(rx_exp(T::load(prow[l]) - m) / s);
    for (uint k = t; k < nw; k += RX_TG) prow[c0 + k] = T::store(rx_exp(T::load(prow[c0 + k]) - m) / s);
}

// kv_pv_fix: O = Om (a matmul P x V over all nu columns), except where Om is +-0 or NaN: there
// the chain over the visible columns only (the definition) is recomputed. The matmul's extra
// steps fma(+0, v, acc) for invisible columns are identities except that they turn an
// accumulator of -0 into +0 (v with a clear sign bit), and 0 x inf gives NaN: so a chain
// differs from the definition only when its result is a zero or a NaN. Grid (d, rows).
template <typename T>
[[kernel]] void kv_pv_fix(device const typename T::bits* Om [[buffer(0)]],
                          device const typename T::bits* Pm [[buffer(1)]],
                          device const typename T::bits* V  [[buffer(2)]],
                          device typename T::bits*       O  [[buffer(3)]],
                          constant RxKvParams&           P  [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint dd = gid.x, r = gid.y;
    if (dd >= P.d) return;
    const ulong at = ulong(r) * P.d + dd;
    const float o = T::load(Om[at]);
    if (o != 0.0f && !isnan(o)) {
        O[at] = Om[at];
        return;
    }
    const uint i = r % P.tq, hk = r / (P.tq * (P.h / P.hkv));
    const RxKvVis v = rx_kv_visible(P.offset + i, P);
    device const typename T::bits* prow = Pm + ulong(r) * P.nu;
    device const typename T::bits* vh = V + ulong(hk) * P.nu * P.d + dd;
    const uint nw = v.n - v.s_vis;
    const uint c0 = nw > 0 ? rx_kv_row(v.w0, P) : 0u;
    float acc = 0.0f;
    for (uint l = 0; l < v.s_vis; ++l) acc = fma(T::load(prow[l]), T::load(vh[ulong(l) * P.d]), acc);
    for (uint k = 0; k < nw; ++k) acc = fma(T::load(prow[c0 + k]), T::load(vh[ulong(c0 + k) * P.d]), acc);
    O[at] = T::store(acc);
}

// acc <- chain over n keys: fma(p[l0 + u], value dd of storage row row0 + u, acc), in order
#define RX_KV_U 32 // as RX_PV_U in attention.metal
template <typename T, typename S>
static inline float rx_kv_chain(device const typename T::bits* p, device const typename S::elem* vh, uint l0, uint row0, uint n,
                                float acc, uint dd, constant RxKvParams& P) {
    const typename S::Col col(dd, P);
    uint u0 = 0;
    for (; u0 + RX_KV_U <= n; u0 += RX_KV_U) {
        float pv[RX_KV_U], vv[RX_KV_U];
        for (uint u = 0; u < RX_KV_U; ++u) {
            pv[u] = T::load(p[l0 + u0 + u]);
            vv[u] = col.at(vh + ulong(row0 + u0 + u) * P.row_len);
        }
        for (uint u = 0; u < RX_KV_U; ++u) acc = fma(pv[u], vv[u], acc);
    }
    for (; u0 < n; ++u0) acc = fma(T::load(p[l0 + u0]), col.at(vh + ulong(row0 + u0) * P.row_len), acc);
    return acc;
}

// Stage 3: O[row, dd] = chain over the visible keys in logical order, read as contiguous
// storage runs: the sinks (rows 0..s_vis-1), then the window from row(w0), wrapping once from
// row S + R - 1 to row S. Grid (d, rows).
template <typename T, typename S>
[[kernel]] void kv_pv(device const typename T::bits* Sc [[buffer(0)]],
                      device const typename S::elem* V  [[buffer(1)]],
                      device typename T::bits*       O  [[buffer(2)]],
                      constant RxKvParams&           P  [[buffer(3)]],
                      uint3 gid [[thread_position_in_grid]]) {
    const uint dd = gid.x, r = P.r0 + gid.y;
    const uint il = r % P.c, hh = (r / P.c) % P.h, bb = r / (P.c * P.h);
    if (dd >= P.d || bb >= P.b) return;
    const uint i = P.i0 + il;
    const ulong qrow = (ulong(bb) * P.h + hh) * P.tq + i;
    const RxKvVis v = rx_kv_visible(P.offset + i, P);
    const uint hk = hh / (P.h / P.hkv);
    device const typename T::bits* p = Sc + ulong(gid.y) * P.tk;
    device const typename S::elem* vh = V + (ulong(bb) * P.hkv + hk) * ulong(P.kv_hs);
    float acc = rx_kv_chain<T, S>(p, vh, 0, 0, v.s_vis, 0.0f, dd, P);
    const uint nw = v.n - v.s_vis;
    if (nw > 0) {
        const uint row0 = rx_kv_row(v.w0, P);
        const uint n1 = P.ring == 0 ? nw : min(nw, P.sinks + P.ring - row0);
        acc = rx_kv_chain<T, S>(p, vh, v.s_vis, row0, n1, acc, dd, P);
        acc = rx_kv_chain<T, S>(p, vh, v.s_vis + n1, P.sinks, nw - n1, acc, dd, P);
    }
    O[qrow * P.d + dd] = T::store(acc);
}

#define RX_KV_DT(TN, T)                                                                         \
    RX_INSTANTIATE("kv_quantize8_" #TN, kv_quantize, T, 8)                                      \
    RX_INSTANTIATE("kv_quantize4_" #TN, kv_quantize, T, 4)                                      \
    RX_INSTANTIATE("kv_dequantize8_" #TN, kv_dequantize, T, 8)                                  \
    RX_INSTANTIATE("kv_dequantize4_" #TN, kv_dequantize, T, 4)                                  \
    RX_INSTANTIATE("kv_softmax_" #TN, kv_softmax, T)                                            \
    RX_INSTANTIATE("kv_softmax_dots_" #TN, kv_softmax_dots, T)                                  \
    RX_INSTANTIATE("kv_pv_fix_" #TN, kv_pv_fix, T)                                            \
    RX_INSTANTIATE("kv_scores_" #TN, kv_scores, T, RxKvDense<T>)                                \
    RX_INSTANTIATE("kv_scores_q8_" #TN, kv_scores, T, RxKvQuant<T, 8>)                          \
    RX_INSTANTIATE("kv_scores_q4_" #TN, kv_scores, T, RxKvQuant<T, 4>)                          \
    RX_INSTANTIATE("kv_pv_" #TN, kv_pv, T, RxKvDense<T>)                                        \
    RX_INSTANTIATE("kv_pv_q8_" #TN, kv_pv, T, RxKvQuant<T, 8>)                                  \
    RX_INSTANTIATE("kv_pv_q4_" #TN, kv_pv, T, RxKvQuant<T, 4>)

RX_KV_DT(f32, RxF32)
RX_KV_DT(f16, RxF16)
RX_KV_DT(bf16, RxBF16)
// a 16-bit store under f32 activations (single-row schedule; the multi-row one widens a gather)
RX_INSTANTIATE("kv_scores_kvf16_f32", kv_scores, RxF32, RxKvDense<RxF32, RxF16>)
RX_INSTANTIATE("kv_scores_kvbf16_f32", kv_scores, RxF32, RxKvDense<RxF32, RxBF16>)
RX_INSTANTIATE("kv_pv_kvf16_f32", kv_pv, RxF32, RxKvDense<RxF32, RxF16>)
RX_INSTANTIATE("kv_pv_kvbf16_f32", kv_pv, RxF32, RxKvDense<RxF32, RxBF16>)

kernel void kv_params_size(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) y[0] = sizeof(RxKvParams);
}
