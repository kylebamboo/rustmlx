//! Storage dtypes: the spec of `dtype.metal`.
//!
//! Contract ("widen, compute, round"): values are loaded exactly into f32, every op computes
//! in f32 with [`crate::ops`] semantics, and results are stored with round-to-nearest-even
//! and a canonical NaN. For + - * / sqrt this equals the correctly rounded f16/bf16 result
//! (f32 has p = 24 >= 2p + 2 bits for f16 (p = 11) and bf16 (p = 8), so double rounding is
//! innocuous), except where the f32 FTZ rule applies (bf16 values below 2^-126).

use crate::fp::{CANONICAL_NAN_F32, canon, f16_to_f32, f32_to_bf16, f32_to_f16};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    /// Indices (argmax output). Not a float type: float ops reject it.
    U32,
}

impl Dtype {
    /// Bytes per element.
    pub const fn size(self) -> usize {
        match self {
            Dtype::F32 | Dtype::U32 => 4,
            Dtype::F16 | Dtype::BF16 => 2,
        }
    }

    /// Short name used in kernel names (`add_strided_f16`, ...).
    pub const fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "f32",
            Dtype::F16 => "f16",
            Dtype::BF16 => "bf16",
            Dtype::U32 => "u32",
        }
    }

    /// f32, f16 or bf16.
    pub const fn is_float(self) -> bool {
        !matches!(self, Dtype::U32)
    }

    /// Exact widening of stored bits (low 16 bits for f16/bf16) to an f32 value.
    /// Raw bits are kept (subnormals included); NaN payloads are irrelevant because every
    /// store canonicalises.
    pub fn load(self, bits: u32) -> f32 {
        match self {
            Dtype::F32 => f32::from_bits(bits),
            Dtype::F16 => f16_to_f32(bits as u16),
            Dtype::BF16 => f32::from_bits((bits & 0xffff) << 16),
            Dtype::U32 => bits as f32, // display only: exact below 2^24
        }
    }

    /// Round an f32 value to this dtype's bits (RNE, canonical NaN).
    pub fn store(self, x: f32) -> u32 {
        match self {
            Dtype::F32 => canon(x).to_bits(),
            Dtype::F16 => f32_to_f16(x) as u32,
            Dtype::BF16 => f32_to_bf16(x) as u32,
            Dtype::U32 => x as u32, // saturating; never used by kernels
        }
    }

    /// The canonical NaN bit pattern (`None` for integer dtypes).
    pub const fn canonical_nan(self) -> Option<u32> {
        match self {
            Dtype::F32 => Some(CANONICAL_NAN_F32),
            Dtype::F16 => Some(crate::fp::CANONICAL_NAN_F16 as u32),
            Dtype::BF16 => Some(crate::fp::CANONICAL_NAN_BF16 as u32),
            Dtype::U32 => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_load_roundtrip_is_identity_on_non_nan_bits() {
        for dt in [Dtype::F16, Dtype::BF16] {
            for b in 0..=u16::MAX as u32 {
                let x = dt.load(b);
                let back = dt.store(x);
                if x.is_nan() {
                    assert_eq!(Some(back), dt.canonical_nan());
                } else {
                    assert_eq!(back, b, "{dt:?} {b:#06x}");
                }
            }
        }
    }
}
