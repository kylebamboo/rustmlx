// General strided elementwise kernels. Twin of crates/reference/src/elementwise.rs.
// Output is always contiguous; inputs carry arbitrary (incl. zero = broadcast) strides.
// Index decomposition is integer-exact; the only FP op per element is the primitive itself.

#define RX_MAX_DIMS 8

// Must match `kernels::Layout1` (repr(C)).
struct RxLayout1 {
    long a_strides[RX_MAX_DIMS];
    uint shape[RX_MAX_DIMS];
    long a_off;
    uint ndim;
    uint n;
};

// Must match `kernels::Layout2` (repr(C)).
struct RxLayout2 {
    long a_strides[RX_MAX_DIMS];
    long b_strides[RX_MAX_DIMS];
    uint shape[RX_MAX_DIMS];
    long a_off;
    long b_off;
    uint ndim;
    uint n;
};

#define RX_UNARY(NAME, EXPR)                                                        \
kernel void NAME(device const float* a [[buffer(0)]],                              \
                 device float*       y [[buffer(1)]],                              \
                 constant RxLayout1& L [[buffer(2)]],                              \
                 uint i [[thread_position_in_grid]]) {                             \
    if (i >= L.n) return;                                                          \
    long ia = L.a_off;                                                             \
    uint idx = i;                                                                  \
    for (int d = int(L.ndim) - 1; d >= 0; --d) {                                   \
        uint c = idx % L.shape[d]; idx /= L.shape[d];                              \
        ia += long(c) * L.a_strides[d];                                            \
    }                                                                              \
    float x = a[ia];                                                               \
    y[i] = (EXPR);                                                                 \
}

#define RX_BINARY_STRIDED(NAME, EXPR)                                               \
kernel void NAME(device const float* a [[buffer(0)]],                              \
                 device const float* b [[buffer(1)]],                              \
                 device float*       y [[buffer(2)]],                              \
                 constant RxLayout2& L [[buffer(3)]],                              \
                 uint i [[thread_position_in_grid]]) {                             \
    if (i >= L.n) return;                                                          \
    long ia = L.a_off, ib = L.b_off;                                               \
    uint idx = i;                                                                  \
    for (int d = int(L.ndim) - 1; d >= 0; --d) {                                   \
        uint c = idx % L.shape[d]; idx /= L.shape[d];                              \
        ia += long(c) * L.a_strides[d];                                            \
        ib += long(c) * L.b_strides[d];                                            \
    }                                                                              \
    float x = a[ia]; float z = b[ib];                                              \
    y[i] = canon(EXPR);                                                            \
}

// copy: raw bit move (no arithmetic, so no DAZ): matches the CPU, which copies bits.
kernel void copy_strided_f32(device const uint* a [[buffer(0)]],
                             device uint*       y [[buffer(1)]],
                             constant RxLayout1& L [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= L.n) return;
    long ia = L.a_off;
    uint idx = i;
    for (int d = int(L.ndim) - 1; d >= 0; --d) {
        uint c = idx % L.shape[d]; idx /= L.shape[d];
        ia += long(c) * L.a_strides[d];
    }
    y[i] = a[ia];
}

RX_UNARY(exp_strided_f32, rx_exp(x))
RX_BINARY_STRIDED(add_strided_f32, x + z)
RX_BINARY_STRIDED(sub_strided_f32, x - z)
RX_BINARY_STRIDED(mul_strided_f32, x * z)
RX_BINARY_STRIDED(div_strided_f32, x / z)

// Reports the MSL struct sizes so tests can check the Rust serialisation against the
// compiler, not against hand arithmetic.
kernel void layout_sizes(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) { y[0] = uint(sizeof(RxLayout1)); y[1] = uint(sizeof(RxLayout2)); }
}
