// Hardware/compiler probes used by tests/fp_probe.rs to validate the FP contract
// assumptions on the running GPU + OS. Not part of the op library.

#define RX_BINARY(NAME, EXPR)                                              \
kernel void NAME(device const float* a [[buffer(0)]],                      \
                 device const float* b [[buffer(1)]],                      \
                 device float*       y [[buffer(2)]],                      \
                 constant uint&      n [[buffer(3)]],                      \
                 uint i [[thread_position_in_grid]]) {                     \
    if (i < n) { float x = a[i]; float z = b[i]; y[i] = (EXPR); }          \
}

RX_BINARY(probe_add, x + z)
RX_BINARY(probe_sub, x - z)
RX_BINARY(probe_mul, x * z)
RX_BINARY(probe_div, x / z)
RX_BINARY(probe_sqrt, sqrt(x))
// If contraction were on, the compiler may emit fma(x, z, x) here.
RX_BINARY(probe_mul_add_unfused, x * z + x)
// Hardware comparison of raw (unflushed) operands; kernels never rely on it.
RX_BINARY(probe_cmp_eq_raw, (x == z) ? 1.0f : 0.0f)
RX_BINARY(probe_fma, fma(x, z, x))

kernel void probe_f32_to_f16_hw(device const float* a [[buffer(0)]],
                                device ushort*      y [[buffer(1)]],
                                constant uint&      n [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = as_type<ushort>(half(a[i]));
}

kernel void probe_f32_to_bf16_hw(device const float* a [[buffer(0)]],
                                 device ushort*      y [[buffer(1)]],
                                 constant uint&      n [[buffer(2)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = as_type<ushort>(bfloat(a[i]));
}

RX_BINARY(probe_rsqrt, rsqrt(x))

// Exhaustive drivers: inputs generated from the thread index.
kernel void probe_sqrt_bits_from_index(device uint* y [[buffer(0)]], constant uint& base [[buffer(1)]],
                                       constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = as_type<uint>(sqrt(as_type<float>(base + i)));
}
kernel void probe_rsqrt_bits_from_index(device uint* y [[buffer(0)]], constant uint& base [[buffer(1)]],
                                        constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = as_type<uint>(rsqrt(as_type<float>(base + i)));
}
// index = (a_half << 16) | b_half ; y = bits(float(a) / float(b)) in f32
kernel void probe_div_f16pairs_from_index(device uint* y [[buffer(0)]], constant uint& base [[buffer(1)]],
                                          constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) {
        uint idx = base + i;
        float a = float(as_type<half>(ushort(idx >> 16)));
        float b = float(as_type<half>(ushort(idx & 0xffffu)));
        y[i] = as_type<uint>(a / b);
    }
}

// Three-input fma probe: y = fma(a, b, c). Used to pin tininess-before-rounding for fma.
kernel void probe_fma3(device const float* a [[buffer(0)]],
                       device const float* b [[buffer(1)]],
                       device const float* c [[buffer(2)]],
                       device float*       y [[buffer(3)]],
                       constant uint&      n [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = fma(a[i], b[i], c[i]);
}
