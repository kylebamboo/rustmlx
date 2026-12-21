//! GGUF block quantisation (GGUF reference formats Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K,
//! Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS and MXFP4): the spec of
//! `gguf.metal`, `gguf_iq2.metal`, `gguf_iq2s.metal` and `gguf_iq3.metal`.
//!
//! See docs/FP_CONTRACT.md, "GGUF quantisation". Raw GGUF blocks are repacked exactly (bits
//! moved, no arithmetic) into aligned planes, and dequantised in f32 with `ops`:
//!
//!   Q8_0: w = R(mul(d, q))
//!   Q4_0: w = R(mul(q - 8, d));   Q5_0: w = R(mul(q - 16, d))
//!   Q4_1, Q5_1: w = R(add(mul(q, d), m))
//!   Q2_K: dl = mul(d, sc); ml = mul(dmin, mn); w = R(sub(mul(dl, q), ml))
//!   Q3_K: dl = mul(d, s - 32); w = R(mul(dl, q)), q in [-4, 3]
//!   Q4_K, Q5_K: d1 = mul(d, sc); m1 = mul(dmin, m); w = R(sub(mul(d1, q), m1))
//!   Q6_K: w = R(mul(mul(d, sc), q - 32))
//!   IQ2_XXS, IQ2_XS, IQ2_S: db = mul(mul(d, add(0.5, sc)), 0.25); w = R(mul(mul(db, g), sign))
//!   IQ3_XXS: db = mul(mul(d, add(0.5, aux32 >> 28)), 0.5); w = R(mul(mul(db, g8), sign))
//!   IQ3_S: db = mul(d, 1 + 2 * sc); w = R(mul(mul(db, g9), sign))
//!   IQ4_NL: w = R(mul(d, kv[q]));   IQ4_XS: dl = mul(d, ls - 32); w = R(mul(dl, kv[q]))
//!   TQ1_0, TQ2_0: w = R(mul(c - 1, d));   IQ1_S, IQ1_M: w = R(mul(mul(d, 2s + 1), add(g, +-1/8)))
//!   NVFP4: w = R(mul(kvalues_mxfp4[q], scale)), scale = ue4m3(d) * tensor scale as f32 (gguf/nvfp4.rs)
//!   Q1_0, Q2_0, PTQ1_0: as TQ2_0 (2-bit codes c, w = R(mul(c - 1, d)); Q1_0 codes are 0 and 2)
//!   MXFP4: w = R(mul(2^(e - 128), kvalues_mxfp4[q]))   (two exact steps for e < 2: gguf/mxfp4.rs)
//!
//! with d, dmin, m widened exactly from f16, the integers converted exactly, and R = one store
//! in the output dtype. Every product is exact in f32; the `sub` (Q2_K, Q4_K, Q5_K) and `add`
//! (Q4_1, Q5_1) are the only f32 roundings.

mod iq2;
mod iq2s;
mod iq1;
mod iq3;
mod lowbit;
mod mxfp4;
mod nvfp4;
mod pack;
mod repack;
#[cfg(test)]
mod tests;

use crate::dtype::Dtype;
use crate::fp::f16_to_f32;
use crate::ops::{add, mul, sub};
pub use iq2::{IQ2XS_GRID, IQ2XXS_GRID};
pub use iq2s::IQ2S_GRID;
pub use iq1::{IQ1S_GRID, iq1s_grid_u64};
pub use iq3::{IQ3S_GRID, IQ3XXS_GRID};
pub use mxfp4::{e8m0_to_f32_half_bits, mxfp4_value, KVALUES_MXFP4};
pub use nvfp4::{apply_nvfp4_scales, nvfp4_value, ue4m3_to_f32};
pub use repack::repack_into_slices;

/// A GGUF block-quantisation format.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum GgufFormat {
    /// 32 weights per 34-byte block: f16 `d`, 32 x int8 `qs`; w = d * q.
    Q8_0,
    /// 256 weights per 144-byte super-block: f16 `d`, f16 `dmin`, 12 bytes of 6-bit
    /// scales/mins for 8 sub-blocks of 32, 128 bytes of 4-bit quants; w = d*sc*q - dmin*m.
    Q4K,
    /// 256 weights per 210-byte super-block: `ql[128]` (low 4 bits), `qh[64]` (high 2 bits),
    /// 16 int8 scales (one per 16 weights), f16 `d`; w = d * sc * (q - 32), q 6-bit.
    Q6K,
    /// 256 weights per 176-byte super-block: Q4_K's `d`, `dmin`, `scales[12]`, then `qh[32]`
    /// (fifth bits), `qs[128]` (low nibbles, Q4_K order); w = d*sc*q - dmin*m, q 5-bit.
    Q5K,
    /// 256 weights per 110-byte super-block: `hmask[32]`, `qs[64]` (2-bit), `scales[12]` (16
    /// 6-bit scales), f16 `d`; w = d * (s - 32) * q, q = lo - (hmask bit ? 0 : 4).
    Q3K,
    /// 256 weights per 84-byte super-block: `scales[16]` (4-bit scale | 4-bit min << 4),
    /// `qs[64]` (2-bit), f16 `d`, f16 `dmin`; w = d*sc*q - dmin*mn.
    Q2K,
    /// 32 weights per 18-byte block: f16 `d`, `qs[16]` (nibbles); w = (q - 8) * d.
    Q4_0,
    /// 32 weights per 20-byte block: f16 `d`, f16 `m`, `qs[16]`; w = q * d + m.
    Q4_1,
    /// 32 weights per 22-byte block: f16 `d`, `qh[4]` (fifth bits), `qs[16]`; w = (q - 16) * d.
    Q5_0,
    /// 32 weights per 24-byte block: f16 `d`, f16 `m`, `qh[4]`, `qs[16]`; w = q * d + m.
    Q5_1,
    /// 32 weights per 18-byte block, as Q4_0; w = d * kvalues_iq4nl[q].
    IQ4NL,
    /// 256 weights per 136-byte super-block: f16 `d`, u16 `scales_h`, `scales_l[4]`,
    /// `qs[128]`; w = d * (ls - 32) * kvalues_iq4nl[q], ls 6-bit per 32 weights.
    IQ4XS,
    /// 256 weights per 98-byte super-block: f16 `d`, `qs[64]` (8-bit D4 grid indices),
    /// `scales_and_signs[32]` (8 x u32 `aux32`: 4-bit scale in bits 28..31 + four 7-bit
    /// parity-completed sign groups); w = (d * (0.5 + (aux32 >> 28)) * 0.5) * grid8 * sign.
    IQ3XXS,
    /// 256 weights per 110-byte super-block: f16 `d`, `qs[64]` (low 8 bits of 9-bit D4 grid
    /// indices), `qh[8]` (9th bits), `signs[32]` (256 sign bits), `scales[4]` (8 x 4-bit
    /// scales); w = (d * (1 + 2 * sc)) * grid9 * sign.
    IQ3S,
    /// 256 weights per 66-byte super-block: f16 `d`, `qs[64]` (8 x `(aux0, aux1)`: four 8-bit E8
    /// grid indices in `aux0`, 4-bit scale in `aux1 >> 28`, four 7-bit parity sign groups in
    /// `aux1[0..28)`); w = (d * (0.5 + sc) * 0.25) * grid8 * sign.
    IQ2XXS,
    /// 256 weights per 74-byte super-block: f16 `d`, `qs[64]` (32 x `u16` packing 9-bit E8 grid
    /// index + 7-bit parity signs), `scales[8]` (16 x 4-bit scales); w = (d * (0.5 + sc) * 0.25) * grid9 * sign.
    IQ2XS,
    /// 256 weights per 82-byte super-block: f16 `d`, `qs[32]` (low 8 bits of 10-bit E8 grid
    /// indices), `signs[32]` (256 explicit sign bits), `qh[8]` (high 2 bits per 8-group),
    /// `scales[8]` (16 x 4-bit scales); w = (d * (0.5 + sc) * 0.25) * grid10 * sign.
    IQ2S,
    /// 32 weights per 17-byte block: E8M0 `e`, `qs[16]` (E2M1 nibbles, Q4_0 order);
    /// w = 2^(e - 128) * kvalues_mxfp4[q] (see `gguf/mxfp4.rs`).
    MXFP4,
    /// 256 weights per 50-byte super-block: f16 `d`, `qs[32]`, `qh[8]` (u16: 3 high index bits per
    /// 8 weights, 3-bit scale at 12, delta sign at 15); w = (d * (2s + 1)) * (grid1[j] +- 1/8).
    IQ1S,
    /// 256 weights per 56-byte super-block: `qs[32]`, `qh[16]`, `scales[8]` (3-bit scales per 16
    /// weights, f16 `d` in the top nibbles); w = (d * (2s + 1)) * (grid1[j] +- 1/8).
    IQ1M,
    /// 256 weights per 54-byte super-block: `qs[48]` (5 base-3 digits per byte), `qh[4]` (4
    /// digits per byte), f16 `d`; w = (t - 1) * d.
    TQ1_0,
    /// 256 weights per 66-byte super-block: `qs[64]` (2-bit, Q2_K order), f16 `d`; w = (q - 1) * d.
    TQ2_0,
    /// 64 weights per 36-byte block: `d[4]` (a UE4M3 scale per 16 weights), `qs[32]` (E2M1 nibbles);
    /// planes carry the scales times the tensor scale as f32 (see `gguf/nvfp4.rs`); w = kv * scale.
    NVFP4,
    /// 128 weights per 18-byte block: f16 `d`, `qs[16]` (one sign bit per weight); w = +-d.
    Q1_0,
    /// 64 weights per 18-byte block: f16 `d`, `qs[16]` (2 bits); w = (q - 1) * d.
    Q2_0,
    /// 128 weights per 28-byte block: `qs[24]`, `qh[2]` (base-3 digits), f16 `d`; w = (t - 1) * d.
    PTQ1_0,
}

/// GGUF reference `kvalues_iq4nl`: the IQ4_NL / IQ4_XS non-linear 4-bit grid.
pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

impl GgufFormat {
    /// Every supported format.
    pub const ALL: [GgufFormat; 26] = [
        GgufFormat::Q8_0,
        GgufFormat::Q4K,
        GgufFormat::Q6K,
        GgufFormat::Q5K,
        GgufFormat::Q3K,
        GgufFormat::Q2K,
        GgufFormat::Q4_0,
        GgufFormat::Q4_1,
        GgufFormat::Q5_0,
        GgufFormat::Q5_1,
        GgufFormat::IQ4NL,
        GgufFormat::IQ4XS,
        GgufFormat::IQ3XXS,
        GgufFormat::IQ3S,
        GgufFormat::IQ2XXS,
        GgufFormat::IQ2XS,
        GgufFormat::IQ2S,
        GgufFormat::MXFP4,
        GgufFormat::IQ1S,
        GgufFormat::IQ1M,
        GgufFormat::TQ1_0,
        GgufFormat::TQ2_0,
        GgufFormat::NVFP4,
        GgufFormat::Q1_0,
        GgufFormat::Q2_0,
        GgufFormat::PTQ1_0,
    ];

    /// The format with GGUF `ggml_type` id `id`, if supported.
    pub fn from_ggml_type(id: u32) -> Option<GgufFormat> {
        GgufFormat::ALL.into_iter().find(|f| f.ggml_type() == id)
    }

    /// Weights per block.
    pub const fn block_elems(self) -> usize {
        match self {
            GgufFormat::Q8_0 | GgufFormat::Q4_0 | GgufFormat::Q4_1 | GgufFormat::Q5_0 | GgufFormat::Q5_1 | GgufFormat::IQ4NL | GgufFormat::MXFP4 => 32,
            GgufFormat::NVFP4 | GgufFormat::Q2_0 => 64,
            GgufFormat::Q1_0 | GgufFormat::PTQ1_0 => 128,
            GgufFormat::Q4K
            | GgufFormat::Q6K
            | GgufFormat::Q5K
            | GgufFormat::Q3K
            | GgufFormat::Q2K
            | GgufFormat::IQ4XS
            | GgufFormat::IQ3XXS
            | GgufFormat::IQ3S
            | GgufFormat::IQ2XXS
            | GgufFormat::IQ2XS
            | GgufFormat::IQ2S
            | GgufFormat::IQ1S
            | GgufFormat::IQ1M
            | GgufFormat::TQ1_0
            | GgufFormat::TQ2_0 => 256,
        }
    }

    /// Bytes per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            GgufFormat::Q8_0 => 34,
            GgufFormat::Q4K => 144,
            GgufFormat::Q6K => 210,
            GgufFormat::Q5K => 176,
            GgufFormat::Q3K | GgufFormat::IQ3S => 110,
            GgufFormat::Q2K => 84,
            GgufFormat::Q4_0 | GgufFormat::IQ4NL => 18,
            GgufFormat::Q4_1 => 20,
            GgufFormat::Q5_0 => 22,
            GgufFormat::Q5_1 => 24,
            GgufFormat::IQ4XS => 136,
            GgufFormat::IQ3XXS => 98,
            GgufFormat::IQ2XXS => 66,
            GgufFormat::IQ2XS => 74,
            GgufFormat::IQ2S => 82,
            GgufFormat::MXFP4 => 17,
            GgufFormat::IQ1S => 50,
            GgufFormat::IQ1M => 56,
            GgufFormat::TQ1_0 => 54,
            GgufFormat::TQ2_0 => 66,
            GgufFormat::NVFP4 => 36,
            GgufFormat::Q1_0 | GgufFormat::Q2_0 => 18,
            GgufFormat::PTQ1_0 => 28,
        }
    }

    /// Weights per packed `qs` u32 word (8-bit: 4; 4-bit low planes: 8; 2-bit / E8 & D4 grid planes: 16).
    pub const fn per_word(self) -> usize {
        match self {
            GgufFormat::Q8_0 => 4,
            GgufFormat::Q3K
            | GgufFormat::Q2K
            | GgufFormat::IQ3XXS
            | GgufFormat::IQ3S
            | GgufFormat::IQ2XXS
            | GgufFormat::IQ2XS
            | GgufFormat::IQ2S
            | GgufFormat::IQ1S
            | GgufFormat::IQ1M
            | GgufFormat::TQ1_0
            | GgufFormat::TQ2_0
            | GgufFormat::Q1_0
            | GgufFormat::Q2_0
            | GgufFormat::PTQ1_0 => 16,
            _ => 8,
        }
    }

    /// Metadata-plane elements per block (see [`repack`]).
    pub const fn meta_per_block(self) -> usize {
        match self {
            GgufFormat::Q8_0 | GgufFormat::Q4_0 | GgufFormat::IQ4NL | GgufFormat::Q4_1 | GgufFormat::MXFP4 => 1,
            GgufFormat::IQ1S | GgufFormat::IQ1M | GgufFormat::TQ1_0 | GgufFormat::TQ2_0 => 1,
            GgufFormat::Q1_0 | GgufFormat::Q2_0 | GgufFormat::PTQ1_0 => 1,
            GgufFormat::NVFP4 => 4,
            GgufFormat::Q5_0 | GgufFormat::Q5_1 | GgufFormat::IQ4XS | GgufFormat::IQ2XXS => 2,
            GgufFormat::IQ2XS => 3,
            GgufFormat::Q4K => 4,
            GgufFormat::Q2K | GgufFormat::IQ2S => 5,
            GgufFormat::IQ3XXS => 9,
            GgufFormat::Q5K | GgufFormat::Q3K | GgufFormat::IQ3S => 12,
            GgufFormat::Q6K => Q6K_META,
        }
    }

    /// Elements of the metadata plane per row of K weights (0 for an [`interleaved`](Self::interleaved)
    /// format, whose header words live in the `qs` array).
    pub const fn meta_per_row(self, k: usize) -> usize {
        if self.interleaved() { 0 } else { self.meta_per_block() * (k / self.block_elems()) }
    }

    /// Whether the weights are stored interleaved: one `u32` array per row instead of separate `qs` and
    /// `meta` planes (for Q4_K/Q5_K/Q6_K, per 256-element super-block the [`meta_per_block`](Self::meta_per_block)
    /// header words followed by the 32 `qs` words — Q4_K: 4 + 32 words = the file's 144 bytes verbatim, Q5_K:
    /// 12 + 32 = 44 words / 176 bytes repacked, Q6_K: 21 + 32 = 53 words / 212 bytes against the file's 210;
    /// for Q4_0, pair-interleaved [`Q40_PAIR_WORDS`] (9) words per two 32-element blocks — one word holding both
    /// f16 `d` then 4 quant words each — plus [`Q40_TAIL_WORDS`] (5) words for an odd trailing block). A kernel
    /// then streams one address range per output row. Such a weight has no `meta` plane; the `meta`
    /// binding of its kernels is the same array. Q4_K's words are the file's own little-endian bytes
    /// ([`verbatim`](Self::verbatim): a mapped file's tensor is the weight; the quants keep the file's nibble order,
    /// byte `32c + l` of the block's quants being element `64c + l` low, `64c + 32 + l` high); Q5_K, Q6_K and Q4_0
    /// are repacked into their rows.
    pub const fn interleaved(self) -> bool {
        matches!(self, GgufFormat::Q4K | GgufFormat::Q5K | GgufFormat::Q6K | GgufFormat::Q4_0)
    }

    /// Whether the stored words are the file's own bytes (little-endian `u32` words of the raw blocks, rows back to
    /// back), so a mapped file's tensor is the weight with no repack (Q4_K). Implies [`interleaved`](Self::interleaved).
    pub const fn verbatim(self) -> bool {
        matches!(self, GgufFormat::Q4K)
    }

    /// `u32` words of the `qs` array per row of K weights: the plane's `k / per_word`, or for an
    /// [`interleaved`](Self::interleaved) format the whole row (header + quants of each super-block).
    /// Q4_0 rows hold `Q40_PAIR_WORDS` (9) words per two 32-element blocks (a word of both f16 `d`, then the two
    /// blocks' 4 quant words each) and, for an odd block count, `Q40_TAIL_WORDS` (5) for the last one (its `d`, then 4 words).
    pub const fn qs_per_row(self, k: usize) -> usize {
        if matches!(self, GgufFormat::Q4_0) {
            let nb = k / 32;
            Q40_PAIR_WORDS * (nb / 2) + Q40_TAIL_WORDS * (nb % 2)
        } else if self.interleaved() { (self.meta_per_block() + self.block_elems() / self.per_word()) * (k / self.block_elems()) } else { k / self.per_word() }
    }

    /// Row length K of a `qs` array with `words` words per row (inverse of [`qs_per_row`](Self::qs_per_row)).
    /// `None` for an empty row, an interleaved width that is not a whole number of super-blocks (e.g. a
    /// planar `K / per_word` plane) and on overflow.
    pub const fn k_of_qs_row(self, words: usize) -> Option<usize> {
        if words == 0 {
            return None;
        }
        if matches!(self, GgufFormat::Q4_0) {
            let (pairs, rest) = (words / Q40_PAIR_WORDS, words % Q40_PAIR_WORDS);
            return match rest {
                0 => pairs.checked_mul(64),
                Q40_TAIL_WORDS => match pairs.checked_mul(64) {
                    Some(k) => k.checked_add(32),
                    None => None,
                },
                _ => None,
            };
        }
        if self.interleaved() {
            let block = self.meta_per_block() + self.block_elems() / self.per_word();
            if !words.is_multiple_of(block) {
                return None;
            }
            (words / block).checked_mul(self.block_elems())
        } else {
            words.checked_mul(self.per_word())
        }
    }

    /// Dtype of the metadata plane (unused for [`interleaved`](Self::interleaved) formats, where
    /// [`meta_per_row`](Self::meta_per_row) is 0): F16 `d` for Q8_0, IQ4_NL, IQ1_*, TQ*, Q1_0, Q2_0 and
    /// PTQ1_0 (and MXFP4's E8M0 byte, zero-extended raw 16-bit bits never read as f16); U32 words otherwise.
    pub const fn meta_dtype(self) -> Dtype {
        match self {
            GgufFormat::Q8_0 | GgufFormat::Q4_0 | GgufFormat::IQ4NL | GgufFormat::MXFP4 => Dtype::F16,
            GgufFormat::IQ1S | GgufFormat::IQ1M | GgufFormat::TQ1_0 | GgufFormat::TQ2_0 => Dtype::F16,
            GgufFormat::Q1_0 | GgufFormat::Q2_0 | GgufFormat::PTQ1_0 => Dtype::F16,
            _ => Dtype::U32,
        }
    }

    /// Short name used in kernel names.
    pub const fn name(self) -> &'static str {
        match self {
            GgufFormat::Q8_0 => "q8_0",
            GgufFormat::Q4K => "q4_k",
            GgufFormat::Q6K => "q6_k",
            GgufFormat::Q5K => "q5_k",
            GgufFormat::Q3K => "q3_k",
            GgufFormat::Q2K => "q2_k",
            GgufFormat::Q4_0 => "q4_0",
            GgufFormat::Q4_1 => "q4_1",
            GgufFormat::Q5_0 => "q5_0",
            GgufFormat::Q5_1 => "q5_1",
            GgufFormat::IQ4NL => "iq4_nl",
            GgufFormat::IQ4XS => "iq4_xs",
            GgufFormat::IQ3XXS => "iq3_xxs",
            GgufFormat::IQ3S => "iq3_s",
            GgufFormat::IQ2XXS => "iq2_xxs",
            GgufFormat::IQ2XS => "iq2_xs",
            GgufFormat::IQ2S => "iq2_s",
            GgufFormat::MXFP4 => "mxfp4",
            GgufFormat::IQ1S => "iq1_s",
            GgufFormat::IQ1M => "iq1_m",
            GgufFormat::TQ1_0 => "tq1_0",
            GgufFormat::TQ2_0 => "tq2_0",
            GgufFormat::NVFP4 => "nvfp4",
            GgufFormat::Q1_0 => "q1_0",
            GgufFormat::Q2_0 => "q2_0",
            GgufFormat::PTQ1_0 => "ptq1_0",
        }
    }

    /// GGUF `ggml_type` id (Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10,
    /// Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18,
    /// IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, TQ1_0 = 34,
    /// TQ2_0 = 35, MXFP4 = 39, NVFP4 = 40, Q1_0 = 41, Q2_0 = 42, PTQ1_0 = 143).
    pub const fn ggml_type(self) -> u32 {
        match self {
            GgufFormat::Q4_0 => 2,
            GgufFormat::Q4_1 => 3,
            GgufFormat::Q5_0 => 6,
            GgufFormat::Q5_1 => 7,
            GgufFormat::Q8_0 => 8,
            GgufFormat::Q2K => 10,
            GgufFormat::Q3K => 11,
            GgufFormat::Q4K => 12,
            GgufFormat::Q5K => 13,
            GgufFormat::Q6K => 14,
            GgufFormat::IQ2XXS => 16,
            GgufFormat::IQ2XS => 17,
            GgufFormat::IQ3XXS => 18,
            GgufFormat::IQ4NL => 20,
            GgufFormat::IQ3S => 21,
            GgufFormat::IQ2S => 22,
            GgufFormat::IQ4XS => 23,
            GgufFormat::MXFP4 => 39,
            GgufFormat::IQ1S => 19,
            GgufFormat::IQ1M => 29,
            GgufFormat::TQ1_0 => 34,
            GgufFormat::TQ2_0 => 35,
            GgufFormat::NVFP4 => 40,
            GgufFormat::Q1_0 => 41,
            GgufFormat::Q2_0 => 42,
            GgufFormat::PTQ1_0 => 143,
        }
    }

    /// Validate K and return the raw byte length of `n` rows.
    pub fn raw_len(self, n: usize, k: usize) -> Result<usize, String> {
        if k == 0 || !k.is_multiple_of(self.block_elems()) {
            return Err(format!("{}: K = {k} must be a positive multiple of {}", self.name(), self.block_elems()));
        }
        n.checked_mul(k / self.block_elems())
            .and_then(|b| b.checked_mul(self.block_bytes()))
            .ok_or_else(|| format!("{}: [{n}, {k}] overflows", self.name()))
    }
}

/// u32 words of a Q4_0 row per pair of 32-element blocks: one word holding both f16 `d` (block 2p low, 2p + 1 high),
/// then the 4 quant words of each block.
pub const Q40_PAIR_WORDS: usize = 9;
/// Words of the last block of a Q4_0 row with an odd block count (its `d`, then 4 quant words).
pub const Q40_TAIL_WORDS: usize = 5;

/// u32 words of Q6_K metadata per super-block: `d` (zero-extended), 4 words of int8 scales
/// (LE), 16 words of high 2-bit pairs (element k at bits 2(k mod 16) of word k/16).
pub const Q6K_META: usize = 21;

/// Aligned planes of one quantised matrix [n, k]: `qs` u32 words [n, qs_per_row(k)] (k / per_word,
/// or whole interleaved rows) and `meta` [n, meta_per_row(k)] (f16 bits zero-extended for an F16
/// meta plane; empty for an interleaved format).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Planes {
    pub qs: Vec<u32>,
    pub meta: Vec<u32>,
}

#[inline]
fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn le16(b: &[u8]) -> u32 {
    u16::from_le_bytes([b[0], b[1]]) as u32
}

/// `n` elements of `bits` bits each (`v(e)` < 2^bits), element e at bits `bits·(e mod
/// 32/bits)` of word `e·bits/32` (the MLX packing order), appended directly to `out`.
#[inline]
fn pack_into(out: &mut Vec<u32>, bits: usize, n: usize, v: impl Fn(usize) -> u8) {
    let words = n * bits / 32;
    let base = out.len();
    out.resize(base + words, 0);
    let w = &mut out[base..base + words];
    for e in 0..n {
        w[e * bits / 32] |= (v(e) as u32) << ((e * bits) % 32);
    }
}

/// Legacy 32-weight nibble order: element j < 16 is the low nibble of `qs[j]`, element
/// j + 16 its high nibble.
#[inline]
fn legacy_nibbles_into(out: &mut Vec<u32>, qs: &[u8]) {
    pack_into(out, 4, 32, |e| if e < 16 { qs[e] & 0xf } else { qs[e - 16] >> 4 });
}

/// Q4_K / Q5_K nibble order: byte `qs[32c + l]` holds element `64c + l` (low nibble) and
/// `64c + 32 + l` (high nibble).
#[inline]
fn k_nibbles_into(out: &mut Vec<u32>, qs: &[u8]) {
    pack_into(out, 4, 256, |e| (qs[32 * (e / 64) + e % 32] >> (4 * ((e % 64) / 32))) & 0xf);
}

/// Q2_K / Q3_K 2-bit order: element `128h + 32t + l` is `(qs[32h + l] >> 2t) & 3`.
#[inline]
fn k_crumbs_into(out: &mut Vec<u32>, qs: &[u8]) {
    pack_into(out, 2, 256, |e| (qs[32 * (e / 128) + e % 32] >> (2 * ((e % 128) / 32))) & 3);
}

/// Q3_K `hmask` / Q5_K `qh`: the single high bit of element e is bit e/32 of byte e mod 32.
#[inline]
fn k_high_bits_into(out: &mut Vec<u32>, h: &[u8]) {
    pack_into(out, 1, 256, |e| (h[e % 32] >> (e / 32)) & 1);
}

/// Repack raw GGUF blocks (`n` rows of `k` weights, rows back to back) into [`Planes`].
/// Exact: moves bits only. Errors on an invalid K or a length mismatch. Meta per block:
/// Q8_0, IQ4_NL: f16 `d`; Q4_0: no meta plane, pair-interleaved in `qs` ([`Q40_PAIR_WORDS`] = 9 words per
/// two 32-element blocks — both f16 `d` in word 0, then 4 quant words per block — plus [`Q40_TAIL_WORDS`] = 5
/// words for an odd last block); Q4_1: `d | m << 16`; Q5_0: `d`, `qh`; Q5_1: `d | m << 16`,
/// `qh`; Q2_K: `d | dmin << 16`, 4 scale words; Q3_K: `d`, 3 scale words, 8 high-bit words;
/// Q4_K: no meta plane, the file's bytes as little-endian words (per super-block the 16 header bytes as 4
/// words, then the 128 quant bytes as 32 words, 36 per block: see [`GgufFormat::interleaved`]); Q5_K: the 16
/// header bytes as 4 words, then 8 high-bit words (interleaved likewise: 12 header words, then the 32 quant
/// words, 44 per block); Q6_K: interleaved likewise, per super-block the
/// [`Q6K_META`] header words then the 32 quant words (53 per block); IQ4_XS: `d | scales_h << 16`, `scales_l`.
pub fn repack(fmt: GgufFormat, raw: &[u8], n: usize, k: usize) -> Result<Planes, String> {
    let len = fmt.raw_len(n, k)?;
    if raw.len() != len {
        return Err(format!("{}: {} bytes for [{n}, {k}], expected {len}", fmt.name(), raw.len()));
    }
    let mut qs = vec![0u32; n * fmt.qs_per_row(k)];
    let mut meta = vec![0u32; n * fmt.meta_per_row(k)];
    let _ = (legacy_nibbles_into, k_nibbles_into, k_crumbs_into, k_high_bits_into);
    repack_into_slices(fmt, raw, n, k, &mut qs, Some(&mut meta), None)?;
    Ok(Planes { qs, meta })
}

/// GGUF reference `get_scale_min_k4`: the 6-bit (scale, min) of sub-block `j` (0..8) from the
/// 12 packed scale bytes.
#[inline]
pub fn scale_min_k4(j: usize, s: &[u8; 12]) -> (u32, u32) {
    if j < 4 {
        ((s[j] & 63) as u32, (s[j + 4] & 63) as u32)
    } else {
        (((s[j + 4] & 0xf) | ((s[j - 4] >> 6) << 4)) as u32, ((s[j + 4] >> 4) | ((s[j] >> 6) << 4)) as u32)
    }
}

/// Byte `i` of the little-endian u32 words `w`.
#[inline]
fn byte(w: &[u32], i: usize) -> u32 {
    (w[i / 4] >> (8 * (i % 4))) & 0xff
}

/// Dequantised w[n, kk] of a [.., k_total] matrix in f32, before the output rounding R: the
/// weight value of `gguf_matmul` (docs/FP_CONTRACT.md "Quantised matmul family").
#[inline]
pub fn dequant_f32(fmt: GgufFormat, p: &Planes, k_total: usize, n: usize, kk: usize) -> f32 {
    let (word, m) = if fmt == GgufFormat::Q4_0 {
        // pair-interleaved row: block b = kk / 32 sits in pair b / 2 (9 words: both `d`, then 4 quant words per block)
        let (b, row) = (kk / 32, n * fmt.qs_per_row(k_total));
        let pair = row + Q40_PAIR_WORDS * (b / 2);
        (p.qs[pair + 1 + 4 * (b % 2) + (kk % 32) / 8], &p.qs[pair..pair + 1])
    } else if fmt.interleaved() {
        // header words then quants, per super-block
        let b = n * fmt.qs_per_row(k_total) + (fmt.meta_per_block() + fmt.block_elems() / fmt.per_word()) * (kk / fmt.block_elems());
        let q = b + fmt.meta_per_block();
        let w = if fmt.verbatim() {
            // the quants are the file's bytes: element `kb` is the low (`kb % 64 < 32`) or high nibble of byte
            // `32 * (kb / 64) + kb % 32` of the block's 128 quant bytes; the word is shifted so `nib` reads it
            let kb = kk % fmt.block_elems();
            let byte = 32 * (kb / 64) + kb % 32;
            p.qs[q + byte / 4] >> (8 * (byte % 4) + 4 * ((kb / 32) % 2))
        } else {
            p.qs[q + (kk % fmt.block_elems()) / fmt.per_word()]
        };
        (w, &p.qs[b..b + fmt.meta_per_block()])
    } else {
        let h = n * fmt.meta_per_row(k_total) + fmt.meta_per_block() * (kk / fmt.block_elems());
        (p.qs[n * (k_total / fmt.per_word()) + kk / fmt.per_word()], &p.meta[h..h + fmt.meta_per_block()])
    };
    let e = if fmt.verbatim() { 0 } else { (kk % fmt.per_word()) as u32 }; // a verbatim word is pre-shifted
    let kb = kk % fmt.block_elems(); // element within the block
    let half = |w: u32| f16_to_f32(w as u16); // exact widening of the low 16 bits
    // Nibble / crumb e of the word, computed only in the arms whose `per_word` keeps the shift
    // below 32 (Q2_K/Q3_K pack 16 crumbs per word: an eager `4 * e` would reach 60).
    let nib = || (word >> (4 * e)) & 0xf;
    let crumb = || (word >> (2 * e)) & 3;
    // the single high bit of a super-block element, from the 8 words at meta[base..]
    let hbit = |base: usize| (m[base + kb / 32] >> (kb % 32)) & 1;
    // every integer below is < 2^8 in magnitude, so each `as f32` is exact
    match fmt {
        GgufFormat::Q8_0 => mul(half(m[0]), ((word >> (8 * e)) as u8 as i8) as f32),
        GgufFormat::Q4K | GgufFormat::Q5K => {
            let mut s = [0u8; 12];
            for (i, b) in s.iter_mut().enumerate() {
                *b = byte(&m[1..4], i) as u8;
            }
            let (sc, mn) = scale_min_k4(kb / 32, &s);
            let q = if fmt == GgufFormat::Q5K { nib() | (hbit(4) << 4) } else { nib() };
            let d1 = mul(half(m[0]), sc as f32);
            let m1 = mul(half(m[0] >> 16), mn as f32);
            sub(mul(d1, q as f32), m1)
        }
        GgufFormat::Q6K => {
            let s = kb / 16;
            let sc = (byte(&m[1..5], s) as u8 as i8) as f32;
            let q = nib() | (((m[5 + s] >> (2 * (kb % 16))) & 3) << 4);
            mul(mul(half(m[0]), sc), (q as i32 - 32) as f32) // q - 32 exact in integers and in f32
        }
        GgufFormat::Q3K => {
            let i = kb / 16;
            let sb = |j: usize| byte(&m[1..4], j);
            let low4 = if i < 8 { sb(i) & 0xf } else { sb(i - 8) >> 4 };
            let high2 = (sb(8 + i % 4) >> (2 * (i / 4))) & 3;
            let s = (low4 | (high2 << 4)) as i32 - 32;
            let q = crumb() as i32 - if hbit(4) == 1 { 0 } else { 4 };
            mul(mul(half(m[0]), s as f32), q as f32)
        }
        GgufFormat::Q2K => {
            let sc = byte(&m[1..5], kb / 16);
            let dl = mul(half(m[0]), (sc & 0xf) as f32);
            let ml = mul(half(m[0] >> 16), (sc >> 4) as f32);
            sub(mul(dl, crumb() as f32), ml)
        }
        GgufFormat::Q4_0 => mul((nib() as i32 - 8) as f32, half(m[0] >> (16 * ((kk / 32) % 2)))), // both `d` of the pair in m[0]
        GgufFormat::Q5_0 => {
            let q = nib() | (((m[1] >> kb) & 1) << 4);
            mul((q as i32 - 16) as f32, half(m[0]))
        }
        GgufFormat::Q4_1 => add(mul(nib() as f32, half(m[0])), half(m[0] >> 16)),
        GgufFormat::Q5_1 => {
            let q = nib() | (((m[1] >> kb) & 1) << 4);
            add(mul(q as f32, half(m[0])), half(m[0] >> 16))
        }
        GgufFormat::IQ4NL => mul(half(m[0]), KVALUES_IQ4NL[nib() as usize] as f32),
        GgufFormat::MXFP4 => mxfp4_value(m[0] as u8, KVALUES_MXFP4[nib() as usize]),
        GgufFormat::TQ1_0 | GgufFormat::TQ2_0 | GgufFormat::Q1_0 | GgufFormat::Q2_0 | GgufFormat::PTQ1_0 => {
            mul((crumb() as i32 - 1) as f32, half(m[0]))
        }
        GgufFormat::NVFP4 => nvfp4_value(m[kb / 16], KVALUES_MXFP4[nib() as usize]),
        GgufFormat::IQ1S | GgufFormat::IQ1M => {
            let h = e / 8;
            let idx = ((word >> (11 * h)) & 0x7ff) as usize;
            let g = (((IQ1S_GRID[idx] >> (2 * (e % 8))) & 3) as i32 - 1) as f32;
            let delta = if (word >> (25 + h)) & 1 != 0 { -0.125 } else { 0.125 };
            let dl = mul(half(m[0]), (2 * ((word >> 22) & 7) + 1) as f32);
            mul(dl, add(g, delta))
        }
        GgufFormat::IQ4XS => {
            let b = kb / 32;
            let ls = ((m[1] >> (4 * b)) & 0xf) | (((m[0] >> (16 + 2 * b)) & 3) << 4);
            let dl = mul(half(m[0]), (ls as i32 - 32) as f32);
            mul(dl, KVALUES_IQ4NL[nib() as usize] as f32)
        }
        GgufFormat::IQ3XXS => {
            let aux32 = m[1 + kb / 32];
            let db = mul(mul(half(m[0]), add(0.5, (aux32 >> 28) as f32)), 0.5);
            let s7 = (aux32 >> (7 * ((kb % 32) / 8))) & 127;
            let signs8 = s7 | ((s7.count_ones() & 1) << 7);
            let neg = ((signs8 >> (kb % 8)) & 1) != 0;
            let idx = ((word >> (8 * (e / 4))) & 0xff) as usize;
            let g = (IQ3XXS_GRID[idx] >> (8 * (e % 4))) & 0xff;
            mul(mul(db, g as f32), if neg { -1.0 } else { 1.0 })
        }
        GgufFormat::IQ3S => {
            let sc = (m[1] >> (4 * (kb / 32))) & 0xf;
            let db = mul(half(m[0]), (1 + 2 * sc) as f32);
            let g64 = kb / 4;
            let hi = ((m[2 + g64 / 32] >> (g64 % 32)) & 1) << 8;
            let low8 = (word >> (8 * (e / 4))) & 0xff;
            let g = (IQ3S_GRID[(low8 | hi) as usize] >> (8 * (e % 4))) & 0xff;
            let neg = hbit(4) != 0;
            mul(mul(db, g as f32), if neg { -1.0 } else { 1.0 })
        }
        GgufFormat::IQ2XXS => {
            let sc = (m[1] >> (4 * (kb / 32))) & 0xf;
            let db = mul(mul(half(m[0]), add(0.5, sc as f32)), 0.25);
            let half8 = e / 8;
            let idx = ((word >> (8 * half8)) & 0xff) as usize;
            let s7 = (word >> (16 + 7 * half8)) & 127;
            let signs8 = s7 | ((s7.count_ones() & 1) << 7);
            let neg = ((signs8 >> (e % 8)) & 1) != 0;
            let g = (IQ2XXS_GRID[idx] >> (8 * (e % 8))) & 0xff;
            mul(mul(db, g as f32), if neg { -1.0 } else { 1.0 })
        }
        GgufFormat::IQ2XS => {
            let s16 = kb / 16;
            let sc = (m[1 + s16 / 8] >> (4 * (s16 % 8))) & 0xf;
            let db = mul(mul(half(m[0]), add(0.5, sc as f32)), 0.25);
            let q16 = (word >> (16 * (e / 8))) & 0xffff;
            let idx = (q16 & 511) as usize;
            let s7 = q16 >> 9;
            let signs8 = s7 | ((s7.count_ones() & 1) << 7);
            let neg = ((signs8 >> (e % 8)) & 1) != 0;
            let g = (IQ2XS_GRID[idx] >> (8 * (e % 8))) & 0xff;
            mul(mul(db, g as f32), if neg { -1.0 } else { 1.0 })
        }
        GgufFormat::IQ2S => {
            let s16 = kb / 16;
            let shift = 4 * (s16 % 8);
            let qh4 = (m[1 + s16 / 8] >> shift) & 0xf;
            let sc = (m[3 + s16 / 8] >> shift) & 0xf;
            let db = mul(mul(half(m[0]), add(0.5, sc as f32)), 0.25);
            let half8 = e / 8;
            let low8 = (word >> (8 * half8)) & 0xff;
            let hi2 = ((qh4 >> (2 * half8)) & 3) << 8;
            let signs8 = (word >> (16 + 8 * half8)) & 0xff;
            let neg = ((signs8 >> (e % 8)) & 1) != 0;
            let g = (IQ2S_GRID[(low8 | hi2) as usize] >> (8 * (e % 8))) & 0xff;
            mul(mul(db, g as f32), if neg { -1.0 } else { 1.0 })
        }
    }
}

/// The spec: w[n, kk] = R(dequant) in `dt`, returned as its (exact) f32 value.
#[inline]
pub fn dequant_at(fmt: GgufFormat, dt: Dtype, p: &Planes, k_total: usize, n: usize, kk: usize) -> f32 {
    dt.load(dt.store(dequant_f32(fmt, p, k_total, n, kk)))
}
