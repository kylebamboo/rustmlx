// General strided elementwise kernels. Twin of crates/reference/src/elementwise.rs.
// Output is always contiguous; inputs carry arbitrary (incl. zero = broadcast) strides.
// Index decomposition is integer-exact; per element: load (exact) -> one f32 primitive
// with GPU semantics -> store (RNE + canonical NaN).

#define RX_MAX_DIMS 8

// Must match `kernels::Layout1::to_bytes`.
struct RxLayout1 {
    long a_strides[RX_MAX_DIMS];
    uint shape[RX_MAX_DIMS];
    long a_off;
    uint ndim;
    uint n;
};

// Must match `kernels::Layout2::to_bytes`.
struct RxLayout2 {
    long a_strides[RX_MAX_DIMS];
    long b_strides[RX_MAX_DIMS];
    uint shape[RX_MAX_DIMS];
    long a_off;
    long b_off;
    uint ndim;
    uint n;
};

// Must match `kernels::Layout3::to_bytes`.
struct RxLayout3 {
    long a_strides[RX_MAX_DIMS];
    long b_strides[RX_MAX_DIMS];
    long c_strides[RX_MAX_DIMS];
    uint shape[RX_MAX_DIMS];
    long a_off;
    long b_off;
    long c_off;
    uint ndim;
    uint n;
};

static inline long rx_offset1(uint i, constant RxLayout1& L) {
    long ia = L.a_off;
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        uint c = i % L.shape[d]; i /= L.shape[d];
        ia += long(c) * L.a_strides[d];
    }
    return ia;
}

struct RxAdd { static float apply(float x, float z) { return x + z; } };
struct RxSub { static float apply(float x, float z) { return x - z; } };
struct RxMul { static float apply(float x, float z) { return x * z; } };
struct RxDiv { static float apply(float x, float z) { return x / z; } };
struct RxExp { static float apply(float x) { return rx_exp(x); } };
// Selections on bit-flushed operands (docs/FP_CONTRACT.md "Sign, selection and comparison ops").
static inline float rx_min(float a, float b) {
    if (isnan(a) || isnan(b)) return as_type<float>(CANONICAL_NAN_F32);
    if (a < b) return a;
    if (b < a) return b;
    return (as_type<uint>(b) & 0x80000000u) ? b : a; // tie (incl. +0/-0): negative
}
struct RxMaximum { static float apply(float x, float z) { return rx_max(rx_flush(x), rx_flush(z)); } };
struct RxMinimum { static float apply(float x, float z) { return rx_min(rx_flush(x), rx_flush(z)); } };
struct RxNeg  { static float apply(float x) { return as_type<float>(as_type<uint>(x) ^ 0x80000000u); } };
struct RxAbs  { static float apply(float x) { return as_type<float>(as_type<uint>(x) & 0x7fffffffu); } };
struct RxRelu { static float apply(float x) { return rx_max(rx_flush(x), 0.0f); } };
struct RxLog   { static float apply(float x) { return rx_log(x); } };
struct RxSqrt  { static float apply(float x) { return sqrt(x); } };  // measured CR (fpcheck)
struct RxRsqrt { static float apply(float x) { return rsqrt(x); } }; // measured CR (fpcheck)
struct RxEq { static bool apply(float a, float b) { return a == b; } };
struct RxNe { static bool apply(float a, float b) { return a != b; } };
struct RxLt { static bool apply(float a, float b) { return a < b; } };
struct RxLe { static bool apply(float a, float b) { return a <= b; } };
struct RxGt { static bool apply(float a, float b) { return a > b; } };
struct RxGe { static bool apply(float a, float b) { return a >= b; } };

// Comparison: flushed operands (bit manipulation), u32 0/1 output.
template <typename T, typename Op>
[[kernel]] void compare_strided(device const typename T::bits* a [[buffer(0)]],
                                device const typename T::bits* b [[buffer(1)]],
                                device uint*                   y [[buffer(2)]],
                                constant RxLayout2&            L [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
    if (i >= L.n) return;
    long ia = L.a_off, ib = L.b_off;
    uint idx = i;
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        uint c = idx % L.shape[d]; idx /= L.shape[d];
        ia += long(c) * L.a_strides[d];
        ib += long(c) * L.b_strides[d];
    }
    y[i] = Op::apply(rx_flush(T::load(a[ia])), rx_flush(T::load(b[ib]))) ? 1u : 0u;
}

// where(cond, a, b): bit move of a or b (cond u32, non-zero = true); B = element bits.
template <typename B>
[[kernel]] void where_strided(device const uint* c [[buffer(0)]],
                              device const B*    a [[buffer(1)]],
                              device const B*    b [[buffer(2)]],
                              device B*          y [[buffer(3)]],
                              constant RxLayout3& L [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= L.n) return;
    long ia = L.a_off, ib = L.b_off, ic = L.c_off;
    uint idx = i;
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        uint k = idx % L.shape[d]; idx /= L.shape[d];
        ia += long(k) * L.a_strides[d];
        ib += long(k) * L.b_strides[d];
        ic += long(k) * L.c_strides[d];
    }
    y[i] = c[ia] != 0u ? a[ib] : b[ic];
}
RX_INSTANTIATE("where_strided_b32", where_strided, uint)
RX_INSTANTIATE("where_strided_b16", where_strided, ushort)

template <typename T, typename Op>
[[kernel]] void binary_strided(device const typename T::bits* a [[buffer(0)]],
                               device const typename T::bits* b [[buffer(1)]],
                               device typename T::bits*       y [[buffer(2)]],
                               constant RxLayout2&            L [[buffer(3)]],
                               uint i [[thread_position_in_grid]]) {
    if (i >= L.n) return;
    long ia = L.a_off, ib = L.b_off;
    uint idx = i;
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        uint c = idx % L.shape[d]; idx /= L.shape[d];
        ia += long(c) * L.a_strides[d];
        ib += long(c) * L.b_strides[d];
    }
    y[i] = T::store(Op::apply(T::load(a[ia]), T::load(b[ib])));
}

template <typename T, typename Op>
[[kernel]] void unary_strided(device const typename T::bits* a [[buffer(0)]],
                              device typename T::bits*       y [[buffer(1)]],
                              constant RxLayout1&            L [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= L.n) return;
    y[i] = T::store(Op::apply(T::load(a[rx_offset1(i, L)])));
}

// dtype conversion: exact load, RNE store. No arithmetic, so no DAZ on the way.
template <typename TIn, typename TOut>
[[kernel]] void cast_strided(device const typename TIn::bits* a [[buffer(0)]],
                             device typename TOut::bits*      y [[buffer(1)]],
                             constant RxLayout1&              L [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= L.n) return;
    y[i] = TOut::store(TIn::load(a[rx_offset1(i, L)]));
}

// Materialise a strided view: raw bit move, by element width.
template <typename B>
[[kernel]] void copy_strided(device const B* a [[buffer(0)]],
                             device B*       y [[buffer(1)]],
                             constant RxLayout1& L [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= L.n) return;
    y[i] = a[rx_offset1(i, L)];
}

#define RX_INST_FLOAT_OPS(TN, T)                                    \
    RX_INSTANTIATE("add_strided_" #TN, binary_strided, T, RxAdd)    \
    RX_INSTANTIATE("sub_strided_" #TN, binary_strided, T, RxSub)    \
    RX_INSTANTIATE("mul_strided_" #TN, binary_strided, T, RxMul)    \
    RX_INSTANTIATE("div_strided_" #TN, binary_strided, T, RxDiv)    \
    RX_INSTANTIATE("exp_strided_" #TN, unary_strided, T, RxExp)    \
    RX_INSTANTIATE("maximum_strided_" #TN, binary_strided, T, RxMaximum) \
    RX_INSTANTIATE("minimum_strided_" #TN, binary_strided, T, RxMinimum) \
    RX_INSTANTIATE("neg_strided_" #TN, unary_strided, T, RxNeg)    \
    RX_INSTANTIATE("abs_strided_" #TN, unary_strided, T, RxAbs)    \
    RX_INSTANTIATE("relu_strided_" #TN, unary_strided, T, RxRelu)  \
    RX_INSTANTIATE("log_strided_" #TN, unary_strided, T, RxLog)    \
    RX_INSTANTIATE("sqrt_strided_" #TN, unary_strided, T, RxSqrt)  \
    RX_INSTANTIATE("rsqrt_strided_" #TN, unary_strided, T, RxRsqrt) \
    RX_INSTANTIATE("eq_strided_" #TN, compare_strided, T, RxEq)    \
    RX_INSTANTIATE("ne_strided_" #TN, compare_strided, T, RxNe)    \
    RX_INSTANTIATE("lt_strided_" #TN, compare_strided, T, RxLt)    \
    RX_INSTANTIATE("le_strided_" #TN, compare_strided, T, RxLe)    \
    RX_INSTANTIATE("gt_strided_" #TN, compare_strided, T, RxGt)    \
    RX_INSTANTIATE("ge_strided_" #TN, compare_strided, T, RxGe)

RX_INST_FLOAT_OPS(f32, RxF32)
RX_INST_FLOAT_OPS(f16, RxF16)
RX_INST_FLOAT_OPS(bf16, RxBF16)

RX_INSTANTIATE("cast_strided_f32_f16", cast_strided, RxF32, RxF16)
RX_INSTANTIATE("cast_strided_f32_bf16", cast_strided, RxF32, RxBF16)
RX_INSTANTIATE("cast_strided_f16_f32", cast_strided, RxF16, RxF32)
RX_INSTANTIATE("cast_strided_bf16_f32", cast_strided, RxBF16, RxF32)
RX_INSTANTIATE("cast_strided_f16_bf16", cast_strided, RxF16, RxBF16)
RX_INSTANTIATE("cast_strided_bf16_f16", cast_strided, RxBF16, RxF16)

RX_INSTANTIATE("copy_strided_b32", copy_strided, uint)
RX_INSTANTIATE("copy_strided_b16", copy_strided, ushort)

// Reports the MSL struct sizes so tests can check the Rust serialisation against the
// compiler, not against hand arithmetic.
#ifndef RX_GENERATED // library-only: generated (fused) kernels never call these
kernel void layout_sizes(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) { y[0] = uint(sizeof(RxLayout1)); y[1] = uint(sizeof(RxLayout2)); y[2] = uint(sizeof(RxLayout3)); }
}
#endif

// ---- indexing ----

// Strided-destination bit copy (concatenate): y[out(i)] = a[in(i)], where the a_* fields of
// the layout describe the source view and the b_* fields the destination view.
template <typename B>
[[kernel]] void copy_into(device const B* a [[buffer(0)]],
                          device B*       y [[buffer(1)]],
                          constant RxLayout2& L [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= L.n) return;
    long ia = L.a_off, iy = L.b_off;
    uint idx = i;
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        uint c = idx % L.shape[d]; idx /= L.shape[d];
        ia += long(c) * L.a_strides[d];
        iy += long(c) * L.b_strides[d];
    }
    y[iy] = a[ia];
}

RX_INSTANTIATE("copy_into_b32", copy_into, uint)
RX_INSTANTIATE("copy_into_b16", copy_into, ushort)

// Row gather (embedding lookup): y[r, :] = table[idx[r], :] for a row-major [V, D] table.
// Out-of-range indices produce a row of `oob` (the dtype's canonical NaN) instead of reading
// out of bounds. Twin of reference::index::take_rows.
template <typename B>
[[kernel]] void take_rows(device const B*    table [[buffer(0)]],
                          device const uint* idx   [[buffer(1)]],
                          device B*          y     [[buffer(2)]],
                          constant uint&     v     [[buffer(3)]],
                          constant uint&     d     [[buffer(4)]],
                          constant uint&     t_off [[buffer(5)]],
                          constant uint&     i_off [[buffer(6)]],
                          constant uint&     oob   [[buffer(7)]],
                          constant uint&     n     [[buffer(8)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint r = i / d, c = i % d;
    uint row = idx[i_off + r];
    y[i] = row < v ? table[t_off + ulong(row) * d + c] : B(oob);
}

RX_INSTANTIATE("take_rows_b32", take_rows, uint)
RX_INSTANTIATE("take_rows_b16", take_rows, ushort)

// Gather along the last axis: y[r] = x[r, idx[r]] (row-major [rows, v]); index >= v -> oob.
// Twin of reference::index::take_along_last.
template <typename B>
[[kernel]] void take_along_last(device const B*    x     [[buffer(0)]],
                                device const uint* idx   [[buffer(1)]],
                                device B*          y     [[buffer(2)]],
                                constant uint&     v     [[buffer(3)]],
                                constant uint&     x_off [[buffer(4)]],
                                constant uint&     i_off [[buffer(5)]],
                                constant uint&     oob   [[buffer(6)]],
                                constant uint&     n     [[buffer(7)]],
                                uint r [[thread_position_in_grid]]) {
    if (r >= n) return;
    uint j = idx[i_off + r];
    y[r] = j < v ? x[x_off + ulong(r) * v + j] : B(oob);
}
RX_INSTANTIATE("take_along_last_b32", take_along_last, uint)
RX_INSTANTIATE("take_along_last_b16", take_along_last, ushort)

// The VJP placement of take_along_last: y [rows, v] = 0 except y[r, idx[r]] = g[r].
template <typename B>
[[kernel]] void scatter_along_last(device const B*    g     [[buffer(0)]],
                                   device const uint* idx   [[buffer(1)]],
                                   device B*          y     [[buffer(2)]],
                                   constant uint&     v     [[buffer(3)]],
                                   constant uint&     g_off [[buffer(4)]],
                                   constant uint&     i_off [[buffer(5)]],
                                   constant uint&     n     [[buffer(6)]],
                                   uint t [[thread_position_in_grid]]) {
    if (t >= n) return;
    const uint r = t / v, c = t % v;
    y[t] = idx[i_off + r] == c ? g[g_off + r] : B(0);
}
RX_INSTANTIATE("scatter_along_last_b32", scatter_along_last, uint)
RX_INSTANTIATE("scatter_along_last_b16", scatter_along_last, ushort)

// Row scatter-add, deterministic without atomics (twin of reference::index::scatter_add_rows).
// Links: sort the 64-bit keys (row << 32 | index) with a bitonic network (a fixed
// compare-exchange pattern: deterministic, O(n log^2 n)); the index in the key makes ties
// impossible, so each row's entries end up in index order. Then next[i] / first[i] come
// from adjacent sorted entries.
#ifndef RX_GENERATED // library-only: generated (fused) kernels never call these
kernel void scatter_keys(device const uint* idx   [[buffer(0)]],
                         device ulong*      keys  [[buffer(1)]],
                         constant uint&     i_off [[buffer(2)]],
                         constant uint&     n     [[buffer(3)]],
                         constant uint&     npow2 [[buffer(4)]],
                         uint p [[thread_position_in_grid]]) {
    if (p >= npow2) return;
    keys[p] = p < n ? ((ulong(idx[i_off + p]) << 32) | ulong(p)) : ~ulong(0);
}

kernel void bitonic_step(device ulong*  keys [[buffer(0)]],
                         constant uint& j    [[buffer(1)]],
                         constant uint& k    [[buffer(2)]],
                         constant uint& npow2 [[buffer(3)]],
                         uint t [[thread_position_in_grid]]) {
    if (t >= npow2) return;
    const uint l = t ^ j;
    if (l <= t) return;
    const ulong a = keys[t], b = keys[l];
    const bool ascending = (t & k) == 0u;
    if (ascending ? (a > b) : (a < b)) {
        keys[t] = b;
        keys[l] = a;
    }
}

kernel void scatter_links(device const ulong* keys  [[buffer(0)]],
                          device uint*        next  [[buffer(1)]],
                          device uint*        first [[buffer(2)]],
                          constant uint&      n     [[buffer(3)]],
                          uint p [[thread_position_in_grid]]) {
    if (p >= n) return;
    const uint row = uint(keys[p] >> 32), i = uint(keys[p]);
    next[i] = (p + 1 < n && uint(keys[p + 1] >> 32) == row) ? uint(keys[p + 1]) : n;
    first[i] = (p == 0u || uint(keys[p - 1] >> 32) != row) ? 1u : 0u;
}
#endif

// Pass 2 (after `out` holds a bit copy of base): one thread per (first occurrence i, column
// c) walks row idx[i]'s contributions in index order: acc = base, acc += src[j] in f32 (one
// rounding each), one store. Indices >= v are skipped.
template <typename T>
[[kernel]] void scatter_add_rows(device const typename T::bits* src   [[buffer(0)]],
                                 device const uint*             idx   [[buffer(1)]],
                                 device const uint*             next  [[buffer(2)]],
                                 device const uint*             first [[buffer(3)]],
                                 device typename T::bits*       out   [[buffer(4)]],
                                 constant uint& v     [[buffer(5)]],
                                 constant uint& d     [[buffer(6)]],
                                 constant uint& n     [[buffer(7)]],
                                 constant uint& s_off [[buffer(8)]],
                                 constant uint& i_off [[buffer(9)]],
                                 uint t [[thread_position_in_grid]]) {
    if (ulong(t) >= ulong(n) * d) return;
    const uint i = t / d, c = t % d;
    const uint r = idx[i_off + i];
    if (first[i] == 0u || r >= v) return;
    const ulong o = ulong(r) * d + c;
    float acc = T::load(out[o]);
    for (uint j = i; j < n; j = next[j]) acc = acc + T::load(src[s_off + ulong(j) * d + c]);
    out[o] = T::store(acc);
}
RX_INSTANTIATE("scatter_add_rows_f32", scatter_add_rows, RxF32)
RX_INSTANTIATE("scatter_add_rows_f16", scatter_add_rows, RxF16)
RX_INSTANTIATE("scatter_add_rows_bf16", scatter_add_rows, RxBF16)

// Fused SwiGLU: exactly the graph astype(silu(astype(g, f32)) * astype(u, f32), T) with
// silu(x) = x / (1 + exp(x * -1)), op for op, each intermediate stored as f32 (canonical
// NaN). `neg_one` arrives at run time (-1.0) so the multiply cannot be rewritten as a sign
// flip (which would differ under DAZ). Twin of reference::elementwise::swiglu_f32. Generated
// fused kernels compute a SwiGLU member with the same function (`neg_one` from their layout).
static inline float rx_swiglu_f32(float g, float u, float neg_one) {
    const float gv = canon(g), uv = canon(u);
    const float neg = canon(gv * neg_one);
    const float e = rx_exp(neg);
    const float d = canon(1.0f + e);
    const float sv = canon(gv / d);
    return canon(sv * uv);
}

template <typename T>
[[kernel]] void swiglu(device const typename T::bits* g [[buffer(0)]],
                       device const typename T::bits* u [[buffer(1)]],
                       device typename T::bits*       y [[buffer(2)]],
                       constant uint&  g_off   [[buffer(3)]],
                       constant uint&  u_off   [[buffer(4)]],
                       constant uint&  n       [[buffer(5)]],
                       constant float& neg_one [[buffer(6)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    y[i] = T::store(rx_swiglu_f32(T::load(g[g_off + i]), T::load(u[u_off + i]), neg_one));
}

RX_INSTANTIATE("swiglu_f32", swiglu, RxF32)
RX_INSTANTIATE("swiglu_f16", swiglu, RxF16)
RX_INSTANTIATE("swiglu_bf16", swiglu, RxBF16)
