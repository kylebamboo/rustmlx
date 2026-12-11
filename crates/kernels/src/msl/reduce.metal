// Deterministic row reductions. Twin of crates/reference/src/reduce.rs.
// Fixed shape: 256 threads/threadgroup, 32-lane simdgroups, xor butterflies. No atomics.
// Accumulation is always f32 (inputs widened exactly); the result is stored as T.

constant constexpr uint RX_TG = 256;
constant constexpr uint RX_SIMD = 32;

static inline float rx_butterfly_sum(float v) {
    v = v + simd_shuffle_xor(v, 16);
    v = v + simd_shuffle_xor(v, 8);
    v = v + simd_shuffle_xor(v, 4);
    v = v + simd_shuffle_xor(v, 2);
    v = v + simd_shuffle_xor(v, 1);
    return v;
}

// Row-sum tree shared by every kernel that needs one (sum, mean, norms, softmax).
// Every thread of the threadgroup must call it; all threads receive the result.
static inline float rx_tg_sum(float acc, threadgroup float* partial, uint lane, uint sg) {
    float v = rx_butterfly_sum(acc);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = lane < (RX_TG / RX_SIMD) ? partial[lane] : 0.0f;
    w = rx_butterfly_sum(w);
    threadgroup_barrier(mem_flags::mem_threadgroup); // partial may be reused by the caller
    return w;
}

// Row reductions are bodies with an epilogue visitor (RxStoreEpi in matmul.metal is
// declared later, so a local one lives here): thread 0 hands each row's stored result to it.
template <typename T>
struct RxRowStoreEpi {
    device typename T::bits* y;
    void operator()(ulong i, typename T::bits v) const thread { y[i] = v; }
    template <typename At>
    void operator()(ulong i, typename T::bits v, thread const At&) const thread { y[i] = v; }
};

#define RX_ROW_ARGS uint row, uint t, uint lane, uint sg, threadgroup float* partial
#define RX_ROW_ATTRS                                    \
    uint row  [[threadgroup_position_in_grid]],         \
    uint t    [[thread_position_in_threadgroup]],       \
    uint lane [[thread_index_in_simdgroup]],            \
    uint sg   [[simdgroup_index_in_threadgroup]]

// A row body's input read from a buffer: element gi of the row-major input (already offset).
// A generated kernel's source computes x from an elementwise prologue instead; `first` marks
// the pass in which that prologue writes its materialised members (each element once).
template <typename T>
struct RxRowSrc {
    device const typename T::bits* x;
    typename T::bits operator()(ulong gi, bool) const thread { return x[gi]; }
};

// One threadgroup per row. x is [rows, n] row-major (src(row * n + i)); y is [rows].
template <typename T, typename Src, typename Epi>
inline void rx_sum_rows_src_body(thread const Src& src, uint n, RX_ROW_ARGS, thread const Epi& epi) {
    const ulong base = ulong(row) * ulong(n);
    float acc = 0.0f;
    for (uint i = t; i < n; i += RX_TG) {
        acc = acc + T::load(src(base + i, true));
    }
    float w = rx_tg_sum(acc, partial, lane, sg);
    if (t == 0) epi(row, T::store(w));
}

// x starting at element x_off.
template <typename T, typename Epi>
inline void rx_sum_rows_body(device const typename T::bits* x, uint n, uint x_off, RX_ROW_ARGS, thread const Epi& epi) {
    RxRowSrc<T> src{x + x_off};
    rx_sum_rows_src_body<T>(src, n, row, t, lane, sg, partial, epi);
}

template <typename T>
[[kernel]] void sum_rows(device const typename T::bits* x [[buffer(0)]],
                         device typename T::bits*       y [[buffer(1)]],
                         constant uint&                 n [[buffer(2)]],
                         constant uint&             x_off [[buffer(3)]],
                         RX_ROW_ATTRS) {
    threadgroup float partial[RX_TG / RX_SIMD];
    RxRowStoreEpi<T> epi{y};
    rx_sum_rows_body<T>(x, n, x_off, row, t, lane, sg, partial, epi);
}

RX_INSTANTIATE("sum_rows_f32", sum_rows, RxF32)
RX_INSTANTIATE("sum_rows_f16", sum_rows, RxF16)
RX_INSTANTIATE("sum_rows_bf16", sum_rows, RxBF16)

// ---- selections (max / argmax): twin of reference::reduce::{max_combine, argmax_combine} ----

// Explicit FTZ by bits, so comparisons never depend on whether the hardware flushes
// subnormal operands of a compare.
static inline float rx_flush(float x) {
    uint b = as_type<uint>(x);
    return (b & 0x7f800000u) == 0u ? as_type<float>(b & 0x80000000u) : x;
}

static inline float rx_max(float a, float b) {
    if (isnan(a) || isnan(b)) return as_type<float>(CANONICAL_NAN_F32);
    if (a > b) return a;
    if (b > a) return b;
    return (as_type<uint>(a) & 0x80000000u) ? b : a; // tie (incl. +0/-0): non-negative
}

static inline float rx_butterfly_max(float v) {
    v = rx_max(v, simd_shuffle_xor(v, 16));
    v = rx_max(v, simd_shuffle_xor(v, 8));
    v = rx_max(v, simd_shuffle_xor(v, 4));
    v = rx_max(v, simd_shuffle_xor(v, 2));
    v = rx_max(v, simd_shuffle_xor(v, 1));
    return v;
}

static inline float rx_tg_max(float acc, threadgroup float* partial, uint lane, uint sg) {
    float v = rx_butterfly_max(acc);
    if (lane == 0) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = lane < (RX_TG / RX_SIMD) ? partial[lane] : -INFINITY;
    w = rx_butterfly_max(w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return w;
}

// (v, i) <- argmax_combine((v, i), (v2, i2))
static inline void rx_argmax_combine(thread float& v, thread uint& i, float v2, uint i2) {
    bool an = isnan(v), bn = isnan(v2);
    bool b_lower = i2 < i;
    bool take_b;
    if (an && bn) take_b = b_lower;
    else if (an) take_b = false;
    else if (bn) take_b = true;
    else if (v > v2) take_b = false;
    else if (v2 > v) take_b = true;
    else take_b = b_lower;
    if (take_b) { v = v2; i = i2; }
}

static inline void rx_butterfly_argmax(thread float& v, thread uint& i) {
    for (ushort off = 16; off > 0; off >>= 1) {
        float v2 = simd_shuffle_xor(v, off);
        uint i2 = simd_shuffle_xor(i, off);
        rx_argmax_combine(v, i, v2, i2);
    }
}

template <typename T, typename Epi>
inline void rx_max_rows_body(device const typename T::bits* x, uint n, uint x_off, RX_ROW_ARGS, thread const Epi& epi) {
    device const typename T::bits* xr = x + x_off + ulong(row) * ulong(n);
    float acc = -INFINITY;
    for (uint i = t; i < n; i += RX_TG) acc = rx_max(acc, rx_flush(T::load(xr[i])));
    float w = rx_tg_max(acc, partial, lane, sg);
    if (t == 0) epi(row, T::store(w));
}

template <typename T>
[[kernel]] void max_rows(device const typename T::bits* x [[buffer(0)]],
                         device typename T::bits*       y [[buffer(1)]],
                         constant uint&                 n [[buffer(2)]],
                         constant uint&             x_off [[buffer(3)]],
                         RX_ROW_ATTRS) {
    threadgroup float partial[RX_TG / RX_SIMD];
    RxRowStoreEpi<T> epi{y};
    rx_max_rows_body<T>(x, n, x_off, row, t, lane, sg, partial, epi);
}

// Threadgroup argmax over each thread's (v, i): the fixed tree (butterfly, partials, butterfly).
// Every thread must call it; all threads receive the selected (v, i).
static inline void rx_tg_argmax(thread float& v, thread uint& i, threadgroup float* pv, threadgroup uint* pi, uint lane, uint sg) {
    rx_butterfly_argmax(v, i);
    if (lane == 0) { pv[sg] = v; pi[sg] = i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = lane < (RX_TG / RX_SIMD) ? pv[lane] : -INFINITY;
    i = lane < (RX_TG / RX_SIMD) ? pi[lane] : 0xffffffffu;
    rx_butterfly_argmax(v, i);
}

template <typename T>
[[kernel]] void argmax_rows(device const typename T::bits* x [[buffer(0)]],
                            device uint*                   y [[buffer(1)]],
                            constant uint&                 n [[buffer(2)]],
                            constant uint&             x_off [[buffer(3)]],
                            uint row  [[threadgroup_position_in_grid]],
                            uint t    [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float pv[RX_TG / RX_SIMD];
    threadgroup uint pi[RX_TG / RX_SIMD];
    device const typename T::bits* xr = x + x_off + ulong(row) * ulong(n);
    float v = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint i = t; i < n; i += RX_TG) rx_argmax_combine(v, idx, rx_flush(T::load(xr[i])), i);
    rx_tg_argmax(v, idx, pv, pi, lane, sg);
    if (t == 0) y[row] = idx;
}

// Multi-threadgroup argmax for long rows (decode's pick over the vocabulary). The combine is
// a selection under a strict total order on (flushed value, index), so it is commutative and
// associative and any grouping selects the same element as the one-threadgroup tree.
// Stage 1: threadgroup g = row * nb + b selects over elements [b * block, min(n, (b + 1) * block))
// of its row and writes its (value bits, index) to cand[g]. Stage 2 (argmax_merge): one
// threadgroup per row selects over its nb candidates with the same combine.
template <typename T>
[[kernel]] void argmax_blocks(device const typename T::bits* x [[buffer(0)]],
                              device uint2*               cand [[buffer(1)]],
                              constant uint&                 n [[buffer(2)]],
                              constant uint&             x_off [[buffer(3)]],
                              constant uint&             block [[buffer(4)]],
                              constant uint&                nb [[buffer(5)]],
                              uint g    [[threadgroup_position_in_grid]],
                              uint t    [[thread_position_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float pv[RX_TG / RX_SIMD];
    threadgroup uint pi[RX_TG / RX_SIMD];
    uint row = g / nb;
    device const typename T::bits* xr = x + x_off + ulong(row) * ulong(n);
    uint lo = (g - row * nb) * block;
    uint hi = lo + min(block, n - lo); // lo < n: no overflow
    float v = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint i = lo + t; i < hi; i += RX_TG) rx_argmax_combine(v, idx, rx_flush(T::load(xr[i])), i);
    rx_tg_argmax(v, idx, pv, pi, lane, sg);
    if (t == 0) cand[g] = uint2(as_type<uint>(v), idx);
}

[[kernel]] void argmax_merge(device const uint2* cand [[buffer(0)]],
                             device uint*        y    [[buffer(1)]],
                             constant uint&      nb   [[buffer(2)]],
                             uint row  [[threadgroup_position_in_grid]],
                             uint t    [[thread_position_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float pv[RX_TG / RX_SIMD];
    threadgroup uint pi[RX_TG / RX_SIMD];
    device const uint2* cr = cand + ulong(row) * ulong(nb);
    float v = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint j = t; j < nb; j += RX_TG) rx_argmax_combine(v, idx, as_type<float>(cr[j].x), cr[j].y);
    rx_tg_argmax(v, idx, pv, pi, lane, sg);
    if (t == 0) y[row] = idx;
}

// mean = tree sum / nf (nf = n as f32, converted on the host with RNE); one rounding each.
template <typename T, typename Epi>
inline void rx_mean_rows_body(device const typename T::bits* x, uint n, uint x_off, float nf, RX_ROW_ARGS, thread const Epi& epi) {
    device const typename T::bits* xr = x + x_off + ulong(row) * ulong(n);
    float acc = 0.0f;
    for (uint i = t; i < n; i += RX_TG) acc = acc + T::load(xr[i]);
    float w = rx_tg_sum(acc, partial, lane, sg);
    if (t == 0) epi(row, T::store(w / nf));
}

template <typename T>
[[kernel]] void mean_rows(device const typename T::bits* x [[buffer(0)]],
                          device typename T::bits*       y [[buffer(1)]],
                          constant uint&                 n [[buffer(2)]],
                          constant uint&             x_off [[buffer(3)]],
                          constant float&               nf [[buffer(4)]],
                          RX_ROW_ATTRS) {
    threadgroup float partial[RX_TG / RX_SIMD];
    RxRowStoreEpi<T> epi{y};
    rx_mean_rows_body<T>(x, n, x_off, nf, row, t, lane, sg, partial, epi);
}

#define RX_INST_REDUCE(TN, T)                                   \
    RX_INSTANTIATE("max_rows_" #TN, max_rows, T)                \
    RX_INSTANTIATE("argmax_rows_" #TN, argmax_rows, T)          \
    RX_INSTANTIATE("argmax_blocks_" #TN, argmax_blocks, T)      \
    RX_INSTANTIATE("mean_rows_" #TN, mean_rows, T)

RX_INST_REDUCE(f32, RxF32)
RX_INST_REDUCE(f16, RxF16)
RX_INST_REDUCE(bf16, RxBF16)
