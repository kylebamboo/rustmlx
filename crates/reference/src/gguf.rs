//! GGUF block quantisation (llama.cpp formats Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K,
//! Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS): the spec of `gguf.metal` + `gguf_iq3.metal`.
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
//!   IQ3_XXS: db = mul(mul(d, add(0.5, aux32 >> 28)), 0.5); w = R(mul(mul(db, g8), sign))
//!   IQ3_S: db = mul(d, 1 + 2 * sc); w = R(mul(mul(db, g9), sign))
//!   IQ4_NL: w = R(mul(d, kv[q]));   IQ4_XS: dl = mul(d, ls - 32); w = R(mul(dl, kv[q]))
//!
//! with d, dmin, m widened exactly from f16, the integers converted exactly, and R = one store
//! in the output dtype. Every product is exact in f32; the `sub` (Q2_K, Q4_K, Q5_K) and `add`
//! (Q4_1, Q5_1) are the only f32 roundings.

mod iq3;

use crate::dtype::Dtype;
use crate::fp::f16_to_f32;
use crate::ops::{add, mul, sub};
pub use iq3::{IQ3S_GRID, IQ3XXS_GRID};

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
}

/// llama.cpp `kvalues_iq4nl`: the IQ4_NL / IQ4_XS non-linear 4-bit grid.
pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

impl GgufFormat {
    /// Every supported format.
    pub const ALL: [GgufFormat; 14] = [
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
    ];

    /// The format with GGUF `ggml_type` id `id`, if supported.
    pub fn from_ggml_type(id: u32) -> Option<GgufFormat> {
        GgufFormat::ALL.into_iter().find(|f| f.ggml_type() == id)
    }

    /// Weights per block.
    pub const fn block_elems(self) -> usize {
        match self {
            GgufFormat::Q8_0 | GgufFormat::Q4_0 | GgufFormat::Q4_1 | GgufFormat::Q5_0 | GgufFormat::Q5_1 | GgufFormat::IQ4NL => 32,
            GgufFormat::Q4K
            | GgufFormat::Q6K
            | GgufFormat::Q5K
            | GgufFormat::Q3K
            | GgufFormat::Q2K
            | GgufFormat::IQ4XS
            | GgufFormat::IQ3XXS
            | GgufFormat::IQ3S => 256,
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
        }
    }

    /// Weights per packed `qs` u32 word (8-bit: 4; 4-bit low planes: 8; 2-bit / 4-elem D4 grid planes: 16).
    pub const fn per_word(self) -> usize {
        match self {
            GgufFormat::Q8_0 => 4,
            GgufFormat::Q3K | GgufFormat::Q2K | GgufFormat::IQ3XXS | GgufFormat::IQ3S => 16,
            _ => 8,
        }
    }

    /// Metadata-plane elements per block (see [`repack`]).
    pub const fn meta_per_block(self) -> usize {
        match self {
            GgufFormat::Q8_0 | GgufFormat::Q4_0 | GgufFormat::IQ4NL | GgufFormat::Q4_1 => 1,
            GgufFormat::Q5_0 | GgufFormat::Q5_1 | GgufFormat::IQ4XS => 2,
            GgufFormat::Q4K => 4,
            GgufFormat::Q2K => 5,
            GgufFormat::IQ3XXS => 9,
            GgufFormat::Q5K | GgufFormat::Q3K | GgufFormat::IQ3S => 12,
            GgufFormat::Q6K => Q6K_META,
        }
    }

    /// Elements of the metadata plane per row of K weights.
    pub const fn meta_per_row(self, k: usize) -> usize {
        self.meta_per_block() * (k / self.block_elems())
    }

    /// Dtype of the metadata plane: F16 `d` for Q8_0, Q4_0 and IQ4_NL; U32 words otherwise.
    pub const fn meta_dtype(self) -> Dtype {
        match self {
            GgufFormat::Q8_0 | GgufFormat::Q4_0 | GgufFormat::IQ4NL => Dtype::F16,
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
        }
    }

    /// GGUF `ggml_type` id (Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q2_K = 10,
    /// Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ3_XXS = 18, IQ4_NL = 20, IQ3_S = 21,
    /// IQ4_XS = 23).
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
            GgufFormat::IQ3XXS => 18,
            GgufFormat::IQ4NL => 20,
            GgufFormat::IQ3S => 21,
            GgufFormat::IQ4XS => 23,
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

/// u32 words of Q6_K metadata per super-block: `d` (zero-extended), 4 words of int8 scales
/// (LE), 16 words of high 2-bit pairs (element k at bits 2(k mod 16) of word k/16).
pub const Q6K_META: usize = 21;

/// Aligned planes of one quantised matrix [n, k]: `qs` u32 words [n, k / per_word] and
/// `meta` [n, meta_per_row(k)] (f16 bits zero-extended for an F16 meta plane).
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

/// Repack raw GGUF blocks (`n` rows of `k` weights, rows back to back) directly into pre-allocated
/// destination slices (`qs_out` of length `n * k / fmt.per_word()`, and either `meta_u32` or
/// `meta_u16` of length `n * fmt.meta_per_row(k)`). Exact: moves bits only, zero heap allocations.
pub fn repack_into_slices(
    fmt: GgufFormat,
    raw: &[u8],
    n: usize,
    k: usize,
    qs_out: &mut [u32],
    mut meta_u32: Option<&mut [u32]>,
    mut meta_u16: Option<&mut [u16]>,
) -> Result<(), String> {
    let len = fmt.raw_len(n, k)?;
    if raw.len() != len {
        return Err(format!("{}: {} bytes for [{n}, {k}], expected {len}", fmt.name(), raw.len()));
    }
    let q_words = n * (k / fmt.per_word());
    let m_elems = n * fmt.meta_per_row(k);
    if qs_out.len() != q_words {
        return Err(format!("{}: qs slice len {} != {q_words}", fmt.name(), qs_out.len()));
    }
    if let Some(m) = meta_u32.as_deref()
        && m.len() != m_elems
    {
        return Err(format!("{}: meta u32 slice len {} != {m_elems}", fmt.name(), m.len()));
    }
    if let Some(m) = meta_u16.as_deref()
        && m.len() != m_elems
    {
        return Err(format!("{}: meta u16 slice len {} != {m_elems}", fmt.name(), m.len()));
    }
    let mut qi = 0usize;
    let mut mi = 0usize;
    let mut push_meta = |v: u32| {
        if let Some(m) = meta_u32.as_deref_mut() {
            m[mi] = v;
        }
        if let Some(m) = meta_u16.as_deref_mut() {
            m[mi] = v as u16;
        }
        mi += 1;
    };
    let pack_s = |dst: &mut [u32], bits: usize, count: usize, v: &dyn Fn(usize) -> u8| {
        dst.fill(0);
        for e in 0..count {
            dst[e * bits / 32] |= (v(e) as u32) << ((e * bits) % 32);
        }
    };
    for blk in raw.chunks_exact(fmt.block_bytes()) {
        match fmt {
            GgufFormat::Q8_0 => {
                push_meta(le16(blk));
                for w in 0..8 {
                    qs_out[qi + w] = le32(&blk[2 + 4 * w..]);
                }
                qi += 8;
            }
            GgufFormat::Q4K => {
                for w in 0..4 {
                    push_meta(le32(&blk[4 * w..]));
                }
                let q = &blk[16..];
                pack_s(&mut qs_out[qi..qi + 32], 4, 256, &|e| (q[32 * (e / 64) + e % 32] >> (4 * ((e % 64) / 32))) & 0xf);
                qi += 32;
            }
            GgufFormat::Q5K => {
                for w in 0..4 {
                    push_meta(le32(&blk[4 * w..]));
                }
                let mut hb = [0u32; 8];
                let h = &blk[16..48];
                pack_s(&mut hb, 1, 256, &|e| (h[e % 32] >> (e / 32)) & 1);
                for w in hb {
                    push_meta(w);
                }
                let q = &blk[48..];
                pack_s(&mut qs_out[qi..qi + 32], 4, 256, &|e| (q[32 * (e / 64) + e % 32] >> (4 * ((e % 64) / 32))) & 0xf);
                qi += 32;
            }
            GgufFormat::Q6K => {
                let (ql, qh, sc) = (&blk[..128], &blk[128..192], &blk[192..208]);
                let at = |e: usize| (e / 128, (e % 128) / 32, e % 32);
                pack_s(&mut qs_out[qi..qi + 32], 4, 256, &|e| {
                    let (h, t, l) = at(e);
                    (ql[64 * h + 32 * (t & 1) + l] >> (4 * (t / 2))) & 0xf
                });
                qi += 32;
                let mut hi = [0u32; 16];
                pack_s(&mut hi, 2, 256, &|e| {
                    let (h, t, l) = at(e);
                    (qh[32 * h + l] >> (2 * t)) & 3
                });
                push_meta(le16(&blk[208..]));
                for w in 0..4 {
                    push_meta(le32(&sc[4 * w..]));
                }
                for w in hi {
                    push_meta(w);
                }
            }
            GgufFormat::Q3K => {
                push_meta(le16(&blk[108..]));
                for w in 0..3 {
                    push_meta(le32(&blk[96 + 4 * w..]));
                }
                let mut hb = [0u32; 8];
                let h = &blk[..32];
                pack_s(&mut hb, 1, 256, &|e| (h[e % 32] >> (e / 32)) & 1);
                for w in hb {
                    push_meta(w);
                }
                let q = &blk[32..96];
                pack_s(&mut qs_out[qi..qi + 16], 2, 256, &|e| (q[32 * (e / 128) + e % 32] >> (2 * ((e % 128) / 32))) & 3);
                qi += 16;
            }
            GgufFormat::Q2K => {
                push_meta(le32(&blk[80..]));
                for w in 0..4 {
                    push_meta(le32(&blk[4 * w..]));
                }
                let q = &blk[16..80];
                pack_s(&mut qs_out[qi..qi + 16], 2, 256, &|e| (q[32 * (e / 128) + e % 32] >> (2 * ((e % 128) / 32))) & 3);
                qi += 16;
            }
            GgufFormat::Q4_0 | GgufFormat::IQ4NL => {
                push_meta(le16(blk));
                let q = &blk[2..];
                pack_s(&mut qs_out[qi..qi + 4], 4, 32, &|e| if e < 16 { q[e] & 0xf } else { q[e - 16] >> 4 });
                qi += 4;
            }
            GgufFormat::Q4_1 => {
                push_meta(le32(blk));
                let q = &blk[4..];
                pack_s(&mut qs_out[qi..qi + 4], 4, 32, &|e| if e < 16 { q[e] & 0xf } else { q[e - 16] >> 4 });
                qi += 4;
            }
            GgufFormat::Q5_0 => {
                push_meta(le16(blk));
                push_meta(le32(&blk[2..]));
                let q = &blk[6..];
                pack_s(&mut qs_out[qi..qi + 4], 4, 32, &|e| if e < 16 { q[e] & 0xf } else { q[e - 16] >> 4 });
                qi += 4;
            }
            GgufFormat::Q5_1 => {
                push_meta(le32(blk));
                push_meta(le32(&blk[4..]));
                let q = &blk[8..];
                pack_s(&mut qs_out[qi..qi + 4], 4, 32, &|e| if e < 16 { q[e] & 0xf } else { q[e - 16] >> 4 });
                qi += 4;
            }
            GgufFormat::IQ4XS => {
                push_meta(le32(blk));
                push_meta(le32(&blk[4..]));
                let q = &blk[8..];
                pack_s(&mut qs_out[qi..qi + 32], 4, 256, &|e| (q[16 * (e / 32) + e % 16] >> (4 * ((e % 32) / 16))) & 0xf);
                qi += 32;
            }
            GgufFormat::IQ3XXS => {
                push_meta(le16(blk));
                for w in 0..8 {
                    push_meta(le32(&blk[66 + 4 * w..]));
                }
                for w in 0..16 {
                    qs_out[qi + w] = le32(&blk[2 + 4 * w..]);
                }
                qi += 16;
            }
            GgufFormat::IQ3S => {
                push_meta(le16(blk));
                push_meta(le32(&blk[106..]));
                for w in 0..2 {
                    push_meta(le32(&blk[66 + 4 * w..]));
                }
                for w in 0..8 {
                    push_meta(le32(&blk[74 + 4 * w..]));
                }
                for w in 0..16 {
                    qs_out[qi + w] = le32(&blk[2 + 4 * w..]);
                }
                qi += 16;
            }
        }
    }
    Ok(())
}

/// Repack raw GGUF blocks (`n` rows of `k` weights, rows back to back) into [`Planes`].
/// Exact: moves bits only. Errors on an invalid K or a length mismatch. Meta per block:
/// Q8_0, Q4_0, IQ4_NL: f16 `d`; Q4_1: `d | m << 16`; Q5_0: `d`, `qh`; Q5_1: `d | m << 16`,
/// `qh`; Q2_K: `d | dmin << 16`, 4 scale words; Q3_K: `d`, 3 scale words, 8 high-bit words;
/// Q4_K: the 16 header bytes as 4 words; Q5_K: those, then 8 high-bit words; Q6_K: see
/// [`Q6K_META`]; IQ4_XS: `d | scales_h << 16`, `scales_l`.
pub fn repack(fmt: GgufFormat, raw: &[u8], n: usize, k: usize) -> Result<Planes, String> {
    let len = fmt.raw_len(n, k)?;
    if raw.len() != len {
        return Err(format!("{}: {} bytes for [{n}, {k}], expected {len}", fmt.name(), raw.len()));
    }
    let mut qs = vec![0u32; n * (k / fmt.per_word())];
    let mut meta = vec![0u32; n * fmt.meta_per_row(k)];
    let _ = (legacy_nibbles_into, k_nibbles_into, k_crumbs_into, k_high_bits_into);
    repack_into_slices(fmt, raw, n, k, &mut qs, Some(&mut meta), None)?;
    Ok(Planes { qs, meta })
}

/// llama.cpp `get_scale_min_k4`: the 6-bit (scale, min) of sub-block `j` (0..8) from the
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
    let word = p.qs[n * (k_total / fmt.per_word()) + kk / fmt.per_word()];
    let e = (kk % fmt.per_word()) as u32;
    let h = n * fmt.meta_per_row(k_total) + fmt.meta_per_block() * (kk / fmt.block_elems());
    let m = &p.meta[h..h + fmt.meta_per_block()];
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
        GgufFormat::Q4_0 => mul((nib() as i32 - 8) as f32, half(m[0])),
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
    }
}

/// The spec: w[n, kk] = R(dequant) in `dt`, returned as its (exact) f32 value.
#[inline]
pub fn dequant_at(fmt: GgufFormat, dt: Dtype, p: &Planes, k_total: usize, n: usize, kk: usize) -> f32 {
    dt.load(dt.store(dequant_f32(fmt, p, k_total, n, kk)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_known_block() {
        // d = 0.5 (0x3800), q = -128, -1, 0, 1, 127, then 2, 3, ...
        let mut raw = vec![0x00, 0x38];
        let q: Vec<i8> = [-128i8, -1, 0, 1, 127].into_iter().chain(2..29).collect();
        raw.extend(q.iter().map(|&v| v as u8));
        let p = repack(GgufFormat::Q8_0, &raw, 1, 32).unwrap();
        let w: Vec<f32> = (0..32).map(|k| dequant_at(GgufFormat::Q8_0, Dtype::F32, &p, 32, 0, k)).collect();
        assert_eq!(&w[..5], &[-64.0, -0.5, 0.0, 0.5, 63.5]);
        assert_eq!(w[31], 14.0);
        assert!(repack(GgufFormat::Q8_0, &raw[..33], 1, 32).is_err());
        assert!(repack(GgufFormat::Q8_0, &raw, 1, 16).is_err());
    }

    #[test]
    fn q4_k_known_block() {
        // d = 1, dmin = 0.25; sub-block j has sc = j + 1, m = 2j (j < 4 direct; j >= 4 split)
        let mut s = [0u8; 12];
        for j in 0..8u8 {
            let (sc, m) = (j + 1, 2 * j + 40); // m >= 16 exercises the high bits for j >= 4
            if j < 4 {
                s[j as usize] = sc;
                s[j as usize + 4] = m;
            } else {
                s[j as usize + 4] = (sc & 0xf) | ((m & 0xf) << 4);
                s[j as usize - 4] |= (sc >> 4) << 6;
                s[j as usize] |= (m >> 4) << 6;
            }
        }
        for j in 0..8 {
            assert_eq!(scale_min_k4(j, &s), (j as u32 + 1, 2 * j as u32 + 40), "j {j}");
        }
        let mut raw = vec![0x00, 0x3c, 0x00, 0x34];
        raw.extend(s);
        // element e has q = e % 16
        let mut qs = [0u8; 128];
        for c in 0..4 {
            for l in 0..32 {
                qs[32 * c + l] = ((64 * c + l) % 16) as u8 | ((((64 * c + 32 + l) % 16) as u8) << 4);
            }
        }
        raw.extend(qs);
        let p = repack(GgufFormat::Q4K, &raw, 1, 256).unwrap();
        for e in 0..256 {
            let j = e / 32;
            let want = (j as f32 + 1.0) * (e % 16) as f32 - 0.25 * (2.0 * j as f32 + 40.0); // exact here
            assert_eq!(dequant_at(GgufFormat::Q4K, Dtype::F32, &p, 256, 0, e), want, "e {e}");
        }
    }

    /// Raw Q6_K block whose element e has the 6-bit q(e) (llama.cpp's byte layout, built
    /// element by element), scales `sc`, f16 bits `d`.
    fn q6k_block(q: impl Fn(usize) -> u8, sc: [i8; 16], d: u16) -> Vec<u8> {
        let (mut ql, mut qh) = ([0u8; 128], [0u8; 64]);
        for e in 0..256 {
            let (h, t, l) = (e / 128, (e % 128) / 32, e % 32);
            let v = q(e);
            ql[64 * h + 32 * (t & 1) + l] |= (v & 0xf) << (4 * (t / 2));
            qh[32 * h + l] |= (v >> 4) << (2 * t);
        }
        let mut raw = ql.to_vec();
        raw.extend(qh);
        raw.extend(sc.map(|s| s as u8));
        raw.extend(d.to_le_bytes());
        raw
    }

    #[test]
    fn q6_k_known_block() {
        // d = 0.5; sub-block s has scale [-128, 127, -1, 1, 0, 5, 6, ..., 15][s]; element e has
        // q = e % 64 (so q - 32 covers -32..31 in every sub-block pair)
        let mut sc = [0i8; 16];
        for (s, v) in sc.iter_mut().enumerate() {
            *v = [-128, 127, -1, 1, 0][s.min(4)] + if s >= 5 { s as i8 } else { 0 };
        }
        let raw = q6k_block(|e| (e % 64) as u8, sc, 0x3800);
        assert_eq!(raw.len(), 210);
        let p = repack(GgufFormat::Q6K, &raw, 1, 256).unwrap();
        assert_eq!((p.qs.len(), p.meta.len()), (32, Q6K_META));
        for e in 0..256 {
            let want = 0.5 * sc[e / 16] as f32 * ((e % 64) as f32 - 32.0); // exact here
            assert_eq!(dequant_at(GgufFormat::Q6K, Dtype::F32, &p, 256, 0, e), want, "e {e}");
        }
        // hand-worked: e = 0 (q 0, sc -128): 0.5 * -128 * -32 = 2048; e = 31 (q 31, sc 127):
        // 0.5 * 127 * -1; e = 47 (q 47, sc -1): 0.5 * -1 * 15
        let w = |e| dequant_at(GgufFormat::Q6K, Dtype::F32, &p, 256, 0, e);
        assert_eq!((w(0), w(31), w(47)), (2048.0, -63.5, -7.5));
        // second row and the second 128-half of the block: q = 63 everywhere, d = -2
        let mut two = raw.clone();
        two.extend(q6k_block(|_| 63, [3; 16], 0xc000));
        let p = repack(GgufFormat::Q6K, &two, 2, 256).unwrap();
        for e in [0, 127, 128, 200, 255] {
            assert_eq!(dequant_at(GgufFormat::Q6K, Dtype::F32, &p, 256, 1, e), -2.0 * 3.0 * 31.0, "e {e}");
        }
        assert!(repack(GgufFormat::Q6K, &raw[..209], 1, 256).is_err());
        assert!(repack(GgufFormat::Q6K, &raw, 1, 128).is_err());
    }

    #[test]
    fn plane_sizes_and_ids() {
        // planes hold the GGUF bits exactly, except Q5_0, Q3_K, Q6_K, IQ3_XXS and IQ3_S's 2 bytes of word padding
        for f in GgufFormat::ALL {
            let k = f.block_elems();
            let p = repack(f, &vec![0xa5; f.block_bytes()], 1, k).unwrap();
            assert_eq!((p.qs.len(), p.meta.len()), (k / f.per_word(), f.meta_per_row(k)), "{f:?}");
            let pad = if matches!(f, GgufFormat::Q5_0 | GgufFormat::Q3K | GgufFormat::Q6K | GgufFormat::IQ3XXS | GgufFormat::IQ3S) { 2 } else { 0 };
            assert_eq!(4 * p.qs.len() + f.meta_dtype().size() * p.meta.len(), f.block_bytes() + pad, "{f:?}");
            assert_eq!(GgufFormat::from_ggml_type(f.ggml_type()), Some(f));
            assert!(k.is_multiple_of(f.per_word() * 2) && (f.block_elems() == 32 || f.per_word() <= 16), "{f:?}");
        }
        assert_eq!(GgufFormat::from_ggml_type(15), None, "Q8_K");
    }
}
