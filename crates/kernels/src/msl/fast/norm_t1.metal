// Tier T1 fused residual RMSNorm pair for single-token decode (`ExecMode::Fast`):
//   s = R(x + R(rms_norm(yo, w1)))      (post-sublayer norm and residual add)
//   h = R(rms_norm(s, w2))              (the next sublayer's pre-norm)
// R rounds to T after every step as the three separate ops would, so a row's values equal the unfused
// chain's up to the order of the two f32 sums of squares. One threadgroup of 1024 threads per row
// (the generic row kernel runs 256), a simd_sum plus one cross-simdgroup step per reduction, and
// a single dispatch for what was two norms and an add. Output `[2, rows, n]`: `s`, then `h`.

struct T1NormPairParams {
    uint rows;
    uint n;
    float eps1;
    float eps2;
};

constant constexpr uint T1_NORM_TG = 1024;

static inline float t1_norm_tg_sum(float v, threadgroup float* partial, uint lane, uint sg) {
    v = simd_sum(v);
    if (lane == 0u) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w = lane < (T1_NORM_TG / 32u) ? partial[lane] : 0.0f;
    w = simd_sum(w);
    threadgroup_barrier(mem_flags::mem_threadgroup); // `partial` is reused by the next reduction
    return w;
}

template <typename T, typename WT>
[[kernel, max_total_threads_per_threadgroup(T1_NORM_TG)]] void t1_attn_norm_add_norm(
    device const T*           YO [[buffer(0)]],
    device const WT*          W1 [[buffer(1)]],
    device const T*           X  [[buffer(2)]],
    device const WT*          W2 [[buffer(3)]],
    device T*                 OUT [[buffer(4)]],
    constant T1NormPairParams& p [[buffer(5)]],
    uint row  [[threadgroup_position_in_grid]],
    uint t    [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partial[T1_NORM_TG / 32u];
    const ulong base = ulong(row) * ulong(p.n);
    float acc = 0.0f;
    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        const float v = t1_to_f32(YO[base + i]);
        acc += v * v;
    }
    const float r1 = rsqrt(t1_norm_tg_sum(acc, partial, lane, sg) / float(p.n) + p.eps1);
    float acc2 = 0.0f;
    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        const float nv = t1_to_f32(t1_from_f32<T>((t1_to_f32(YO[base + i]) * r1) * t1_to_f32(W1[i])));
        const T s = t1_from_f32<T>(t1_to_f32(X[base + i]) + nv);
        OUT[base + i] = s;
        const float sv = t1_to_f32(s);
        acc2 += sv * sv;
    }
    const float r2 = rsqrt(t1_norm_tg_sum(acc2, partial, lane, sg) / float(p.n) + p.eps2);
    const ulong h_base = ulong(p.rows) * ulong(p.n) + base;
    for (uint i = t; i < p.n; i += T1_NORM_TG) {
        OUT[h_base + i] = t1_from_f32<T>((t1_to_f32(OUT[base + i]) * r2) * t1_to_f32(W2[i]));
    }
}

// weights of the activation dtype, or f32 weights on narrower activations (the norm then runs in f32 and
// rounds once, as `RmsNorm::forward` does)
#define RX_T1_NORM_INST(DTAG, DTYPE, WTAG, WTYPE)                                                  \
    template [[host_name("t1_attn_norm_add_norm_" #DTAG "_" #WTAG)]]                               \
    [[kernel]] void t1_attn_norm_add_norm<DTYPE, WTYPE>(                                           \
        device const DTYPE*, device const WTYPE*, device const DTYPE*, device const WTYPE*,        \
        device DTYPE*, constant T1NormPairParams&, uint, uint, uint, uint);

RX_T1_NORM_INST(f32, float, f32, float)
RX_T1_NORM_INST(f16, half, f16, half)
RX_T1_NORM_INST(bf16, bfloat, bf16, bfloat)
RX_T1_NORM_INST(f16, half, f32, float)
RX_T1_NORM_INST(bf16, bfloat, f32, float)
