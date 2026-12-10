// FP contract prelude: prepended to every kernel source. See docs/FP_CONTRACT.md.
// Do not edit without updating the contract and re-running the full bit-exact suite.
#include <metal_stdlib>
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint CANONICAL_NAN_F32 = 0x7fc00000u;

static inline float canon(float x) {
    return isnan(x) ? as_type<float>(CANONICAL_NAN_F32) : x;
}
