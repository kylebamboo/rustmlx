//! MXFP4 (ggml_type 39, OCP Microscaling FP4): 32 weights per 17-byte block, `e: u8` (E8M0
//! shared scale) then `qs[16]` (E2M1 nibbles, legacy order: element j < 16 is the low nibble of
//! `qs[j]`, element j + 16 its high nibble).
//!
//! The GGUF reference stores the E2M1 values doubled as integers (`kvalues_mxfp4`) and halves the
//! scale to compensate (`GGML_E8M0_TO_FP32_HALF(e)` = 2^(e - 128) for every byte, 2^-128 and
//! 2^-127 being f32 subnormals): w = R(kvalues_mxfp4[q] * 2^(e - 128)), exact (powers of two
//! times small integers) except at the f32 range limits (FTZ below 2^-126, inf above). e = 0xff
//! is 2^127 (the reference does not decode the OCP NaN). A subnormal scale would read as zero
//! under DAZ, so for e < 2 the product is taken in two exact steps, `mul(mul(kv, 2^-64),
//! 2^(e - 64))`, which keeps the GGUF reference's normal results (|kv| >= 4 at e = 0).

/// GGUF reference `kvalues_mxfp4`: E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign, times 2.
pub const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// GGUF reference `ggml_e8m0_to_fp32_half`: 2^(e - 128) as f32 bits (subnormal for e < 2).
#[inline]
pub const fn e8m0_to_f32_half_bits(e: u8) -> u32 {
    if e < 2 { 0x0020_0000u32 << e } else { (e as u32 - 1) << 23 }
}

/// The f32 value of `kv` (an entry of [`KVALUES_MXFP4`]) times 2^(e - 128) under the FP contract.
#[inline]
pub fn mxfp4_value(e: u8, kv: i8) -> f32 {
    use crate::ops::mul;
    if e < 2 {
        mul(mul(kv as f32, f32::from_bits(63 << 23)), f32::from_bits((e as u32 + 63) << 23))
    } else {
        mul(f32::from_bits(e8m0_to_f32_half_bits(e)), kv as f32)
    }
}
