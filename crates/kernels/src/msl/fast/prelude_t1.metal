// Tier T1 fast-path MSL prelude (`ExecMode::Fast`, default for production inference CLIs).
// Isolated under `crates/kernels/src/msl/fast/`; never included in T2 libraries or fused codegen.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#pragma METAL fp math_mode(fast)
#pragma METAL fp contract(on)

#define RX_INSTANTIATE(NAME, FUNC, ...) \
    template [[host_name(NAME)]] [[kernel]] decltype(FUNC<__VA_ARGS__>) FUNC<__VA_ARGS__>;

// Lightweight conversion helpers for T1 kernels (no T2 rounding guarantees).
template <typename T> inline float t1_to_f32(T x) { return float(x); }
template <> inline float t1_to_f32<half>(half x) { return float(x); }
template <> inline float t1_to_f32<bfloat>(bfloat x) { return float(x); }

template <typename T> inline T t1_from_f32(float x) { return T(x); }
template <> inline half t1_from_f32<half>(float x) { return half(x); }
template <> inline bfloat t1_from_f32<bfloat>(float x) { return bfloat(x); }
