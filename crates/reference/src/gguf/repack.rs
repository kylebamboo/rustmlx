//! `repack_into_slices`: raw GGUF blocks -> aligned `qs` / `meta` planes (bits moved only); Q4_K, Q5_K, Q6_K and
//! Q4_0 rows are interleaved in `qs` with no `meta` plane (Q4_K/Q5_K/Q6_K: the header words then the quant words per
//! super-block, with Q4_K being the file's own bytes as words; Q4_0: pair-interleaved, 9 words per two 32-element
//! blocks, or 5 words for an odd trailing block).

use super::pack;
use super::{le16, le32, GgufFormat};

/// Repack raw GGUF blocks (`n` rows of `k` weights, rows back to back) directly into pre-allocated
/// destination slices (`qs_out` of length `n * fmt.qs_per_row(k)`, and either `meta_u32` or
/// `meta_u16` of length `n * fmt.meta_per_row(k)`, empty or `None` for an interleaved format). Exact: moves bits only, zero heap allocations.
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
    let q_words = n * fmt.qs_per_row(k);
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
    let mut qi_blocks = 0usize; // Q4_0: raw blocks consumed (its rows are addressed by block, not by a running word index)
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
    use pack::{pack8_lo_hi, pack16_2bit, pack16_q4, pack32_q4k, pack_s};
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
                // the file's own bytes: the 4 header words, then the 32 quant words as stored
                // (byte `32c + l` holds elements `64c + l` low and `64c + 32 + l` high), no meta plane
                for w in 0..36 {
                    qs_out[qi + w] = le32(&blk[4 * w..]);
                }
                qi += 36;
            }
            GgufFormat::Q5K => {
                // interleaved: the 4 header words, 8 words of fifth bits, then the 32 quant words (no meta plane)
                for w in 0..4 {
                    qs_out[qi + w] = le32(&blk[4 * w..]);
                }
                let mut hb = [0u32; 8];
                let h = &blk[16..48];
                pack_s(&mut hb, 1, 256, |e| (h[e % 32] >> (e / 32)) & 1);
                qs_out[qi + 4..qi + 12].copy_from_slice(&hb);
                let q = &blk[48..];
                for g in 0..4 {
                    pack32_q4k(&q[32 * g..32 * (g + 1)], &mut qs_out[qi + 12 + 8 * g..qi + 12 + 8 * (g + 1)]);
                }
                qi += 44;
            }
            GgufFormat::Q6K => {
                // interleaved: the 21 header words (`d`, 4 scale words, 16 words of high 2-bit pairs), then the
                // 32 quant words (no meta plane)
                let (ql, qh, sc) = (&blk[..128], &blk[128..192], &blk[192..208]);
                qs_out[qi] = le16(&blk[208..]);
                for w in 0..4 {
                    qs_out[qi + 1 + w] = le32(&sc[4 * w..]);
                }
                for h in 0..2 {
                    let qh_h = &qh[32 * h..32 * h + 32];
                    for t in 0..4 {
                        let sh = 2 * t as u32;
                        qs_out[qi + 5 + 8 * h + 2 * t] = pack16_2bit(&qh_h[0..16], sh);
                        qs_out[qi + 5 + 8 * h + 2 * t + 1] = pack16_2bit(&qh_h[16..32], sh);
                    }
                }
                for h in 0..2 {
                    let c0 = &ql[64 * h..64 * h + 32];
                    let c1 = &ql[64 * h + 32..64 * h + 64];
                    let base = qi + 21 + 16 * h;
                    for j in 0..4 {
                        let (l0, h0) = pack8_lo_hi(&c0[8 * j..8 * j + 8]);
                        let (l1, h1) = pack8_lo_hi(&c1[8 * j..8 * j + 8]);
                        qs_out[base + j] = l0;
                        qs_out[base + 4 + j] = l1;
                        qs_out[base + 8 + j] = h0;
                        qs_out[base + 12 + j] = h1;
                    }
                }
                qi += 53;
            }
            GgufFormat::Q3K => {
                push_meta(le16(&blk[108..]));
                for w in 0..3 {
                    push_meta(le32(&blk[96 + 4 * w..]));
                }
                let mut hb = [0u32; 8];
                let h = &blk[..32];
                pack_s(&mut hb, 1, 256, |e| (h[e % 32] >> (e / 32)) & 1);
                for w in hb {
                    push_meta(w);
                }
                let q = &blk[32..96];
                pack_s(&mut qs_out[qi..qi + 16], 2, 256, |e| (q[32 * (e / 128) + e % 32] >> (2 * ((e % 128) / 32))) & 3);
                qi += 16;
            }
            GgufFormat::Q2K => {
                push_meta(le32(&blk[80..]));
                for w in 0..4 {
                    push_meta(le32(&blk[4 * w..]));
                }
                let q = &blk[16..80];
                pack_s(&mut qs_out[qi..qi + 16], 2, 256, |e| (q[32 * (e / 128) + e % 32] >> (2 * ((e % 128) / 32))) & 3);
                qi += 16;
            }
            GgufFormat::Q4_0 => {
                // pair-interleaved row (docs/QUANT_LAYOUT.md): block `b` of a row sits in pair `b / 2`, whose first word
                // holds both f16 `d` (block `2p` low), then 4 quant words per block; no meta plane
                let nb = k / 32;
                let (row, b) = (qi_blocks / nb, qi_blocks % nb);
                let pair = row * fmt.qs_per_row(k) + super::Q40_PAIR_WORDS * (b / 2);
                let half = b % 2;
                qs_out[pair] = if half == 0 { le16(blk) } else { qs_out[pair] | le16(blk) << 16 };
                pack16_q4(&blk[2..], &mut qs_out[pair + 1 + 4 * half..pair + 5 + 4 * half]);
                qi_blocks += 1;
            }
            GgufFormat::IQ4NL => {
                push_meta(le16(blk));
                pack16_q4(&blk[2..], &mut qs_out[qi..qi + 4]);
                qi += 4;
            }
            GgufFormat::IQ1S | GgufFormat::IQ1M | GgufFormat::TQ1_0 | GgufFormat::TQ2_0 => {
                let w = &mut qs_out[qi..qi + 16];
                push_meta(match fmt {
                    GgufFormat::IQ1S => super::iq1::repack_iq1_s(blk, w),
                    GgufFormat::IQ1M => super::iq1::repack_iq1_m(blk, w),
                    GgufFormat::TQ1_0 => super::iq1::repack_tq1_0(blk, w),
                    _ => super::iq1::repack_tq2_0(blk, w),
                });
                qi += 16;
            }
            GgufFormat::Q1_0 | GgufFormat::Q2_0 | GgufFormat::PTQ1_0 => {
                let w = &mut qs_out[qi..qi + fmt.block_elems() / 16];
                push_meta(match fmt {
                    GgufFormat::Q1_0 => super::lowbit::repack_q1_0(blk, w),
                    GgufFormat::Q2_0 => super::lowbit::repack_q2_0(blk, w),
                    _ => super::lowbit::repack_ptq1_0(blk, w),
                });
                qi += fmt.block_elems() / 16;
            }
            GgufFormat::NVFP4 => {
                // the 4 scales leave as f32 (times the tensor scale, 1 here: see `apply_nvfp4_scales`)
                let mut m = [0u32; 4];
                super::nvfp4::repack_nvfp4(blk, &mut qs_out[qi..qi + 8], &mut m, 1.0);
                m.into_iter().for_each(&mut push_meta);
                qi += 8;
            }
            GgufFormat::MXFP4 => {
                push_meta(blk[0] as u32);
                pack16_q4(&blk[1..], &mut qs_out[qi..qi + 4]);
                qi += 4;
            }
            GgufFormat::Q4_1 => {
                push_meta(le32(blk));
                pack16_q4(&blk[4..], &mut qs_out[qi..qi + 4]);
                qi += 4;
            }
            GgufFormat::Q5_0 => {
                push_meta(le16(blk));
                push_meta(le32(&blk[2..]));
                pack16_q4(&blk[6..], &mut qs_out[qi..qi + 4]);
                qi += 4;
            }
            GgufFormat::Q5_1 => {
                push_meta(le32(blk));
                push_meta(le32(&blk[4..]));
                pack16_q4(&blk[8..], &mut qs_out[qi..qi + 4]);
                qi += 4;
            }
            GgufFormat::IQ4XS => {
                push_meta(le32(blk));
                push_meta(le32(&blk[4..]));
                let q = &blk[8..];
                for g in 0..8 {
                    pack16_q4(&q[16 * g..16 * (g + 1)], &mut qs_out[qi + 4 * g..qi + 4 * (g + 1)]);
                }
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
            GgufFormat::IQ2XXS => {
                push_meta(le16(blk));
                let mut sc_word = 0u32;
                for ib32 in 0..8 {
                    let aux0 = le32(&blk[2 + 8 * ib32..]);
                    let aux1 = le32(&blk[6 + 8 * ib32..]);
                    sc_word |= ((aux1 >> 28) & 0xf) << (4 * ib32);
                    for h16 in 0..2 {
                        qs_out[qi + 2 * ib32 + h16] = ((aux0 >> (16 * h16)) & 0xffff) | (((aux1 >> (14 * h16)) & 0x3fff) << 16);
                    }
                }
                push_meta(sc_word);
                qi += 16;
            }
            GgufFormat::IQ2XS => {
                push_meta(le16(blk));
                push_meta(le32(&blk[66..]));
                push_meta(le32(&blk[70..]));
                for w in 0..16 {
                    qs_out[qi + w] = le32(&blk[2 + 4 * w..]);
                }
                qi += 16;
            }
            GgufFormat::IQ2S => {
                push_meta(le16(blk));
                push_meta(le32(&blk[66..]));
                push_meta(le32(&blk[70..]));
                push_meta(le32(&blk[74..]));
                push_meta(le32(&blk[78..]));
                for w in 0..16 {
                    qs_out[qi + w] = le16(&blk[2 + 2 * w..]) | (le16(&blk[34 + 2 * w..]) << 16);
                }
                qi += 16;
            }
        }
    }
    Ok(())
}
