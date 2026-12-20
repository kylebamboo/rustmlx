use super::*;
use crate::decoder::decode;

// ---- block generators --------------------------------------------------------------------

/// Adversarial f16 scales: ±0, subnormals, extremes, ±inf, NaNs.
const SPECIAL_D: [u16; 12] = [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x7d01];

/// A random finite, moderate f16 (|x| in about [2^-14, 2^2]).
fn rand_half(r: &mut Rng) -> u16 {
    let e = 1 + r.next_u32() % 17;
    ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16
}

fn rand_bytes(r: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| r.next_u32() as u8).collect()
}

/// `blocks` raw blocks; `adv` mixes in adversarial scales and quant/scale extremes.
pub(crate) fn blocks(fmt: GgufFormat, r: &mut Rng, blocks: usize, adv: bool) -> Vec<u8> {
    let mut raw = vec![];
    for b in 0..blocks {
        let pick = |r: &mut Rng| if adv && r.next_u32().is_multiple_of(3) { SPECIAL_D[(r.next_u32() as usize) % SPECIAL_D.len()] } else { rand_half(r) };
        match fmt {
            GgufFormat::Q8_0 => {
                raw.extend(pick(r).to_le_bytes());
                let mut q = rand_bytes(r, 32);
                if adv {
                    match b % 4 {
                        0 => q.iter_mut().for_each(|v| *v = 0x80), // -128
                        1 => q.iter_mut().for_each(|v| *v = 0x7f), // 127
                        2 => q[..4].copy_from_slice(&[0x80, 0x7f, 0x00, 0xff]),
                        _ => {}
                    }
                }
                raw.extend(q);
            }
            GgufFormat::Q4K => {
                raw.extend(pick(r).to_le_bytes());
                raw.extend(pick(r).to_le_bytes());
                let mut s = rand_bytes(r, 12);
                let mut q = rand_bytes(r, 128);
                if adv {
                    match b % 5 {
                        0 => s.iter_mut().for_each(|v| *v = 0xff), // every sc = m = 63
                        1 => s.iter_mut().for_each(|v| *v = 0x00), // every sc = m = 0
                        2 => q.iter_mut().for_each(|v| *v = 0xff), // q = 15
                        3 => q.iter_mut().for_each(|v| *v = 0x00), // q = 0
                        _ => {}
                    }
                }
                raw.extend(s);
                raw.extend(q);
            }
            GgufFormat::Q6K => {
                let (mut ql, mut qh, mut sc) = (rand_bytes(r, 128), rand_bytes(r, 64), rand_bytes(r, 16));
                if adv {
                    match b % 6 {
                        0 => sc.iter_mut().for_each(|v| *v = 0x80), // every scale -128
                        1 => sc.iter_mut().for_each(|v| *v = 0x7f), // every scale 127
                        2 => (ql.fill(0xff), qh.fill(0xff)).1,      // q = 63
                        3 => (ql.fill(0x00), qh.fill(0x00)).1,      // q = 0
                        4 => {
                            // q = 63 / 0 alternating by element, scales -128 / 127 / 0 / -1
                            ql.fill(0x0f);
                            qh.fill(0x33);
                            sc.iter_mut().enumerate().for_each(|(i, v)| *v = [0x80, 0x7f, 0x00, 0xff][i % 4]);
                        }
                        _ => {}
                    }
                }
                raw.extend(ql);
                raw.extend(qh);
                raw.extend(sc);
                raw.extend(pick(r).to_le_bytes());
            }
            GgufFormat::MXFP4 => {
                // E8M0 e: moderate (2^-16 .. 2^15) unless adversarial (also 0, 1, 2, 254, 255)
                let mut blk = rand_bytes(r, 17);
                blk[0] = if adv && b % 2 == 0 { [0, 1, 2, 254, 255, blk[0]][b / 2 % 6] } else { 111 + (r.next_u32() % 32) as u8 };
                raw.extend(blk);
            }
            _ => {
                // random bytes; adversarial: every quant/scale/high-bit byte 0xff, 0x00, mixed
                // {0x00, 0xff, 0x0f, 0xf0, random}, then the f16 fields set by `pick`
                let mut blk = rand_bytes(r, fmt.block_bytes());
                if adv {
                    match b % 4 {
                        0 => blk.fill(0xff),
                        1 => blk.fill(0x00),
                        2 => blk.iter_mut().for_each(|v| *v = [0x00, 0xff, 0x0f, 0xf0, *v][(r.next_u32() % 5) as usize]),
                        _ => {}
                    }
                }
                for &o in f16_fields(fmt) {
                    blk[o..o + 2].copy_from_slice(&pick(r).to_le_bytes());
                }
                if fmt == GgufFormat::IQ1M {
                    // IQ1_M's f16 d lives in the top nibbles of its four scale u16s (bytes 49, 51, 53, 55)
                    let d = pick(r);
                    for i in 0..4 {
                        blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0f) | ((((d >> (4 * i)) & 0xf) as u8) << 4);
                    }
                }
                raw.extend(blk);
            }
        }
    }
    raw
}

/// Byte offsets of the f16 fields (d, dmin, m) of the formats generated generically.
fn f16_fields(fmt: GgufFormat) -> &'static [usize] {
    match fmt {
        GgufFormat::Q5K | GgufFormat::Q4_1 | GgufFormat::Q5_1 => &[0, 2],
        GgufFormat::Q2K => &[80, 82],
        GgufFormat::Q3K => &[108],
        GgufFormat::TQ1_0 => &[52],
        GgufFormat::TQ2_0 => &[64],
        GgufFormat::NVFP4 => &[],
        GgufFormat::PTQ1_0 => &[26],
        GgufFormat::IQ1M => &[],
        _ => &[0],
    }
}

pub(crate) fn formats() -> Vec<(GgufFormat, &'static [usize])> {
    // K: one block, below one 256-segment (32-blocks: 96, 224), several segments (1024, 768), and
    // a short last segment (800 = 3 x 256 + 32)
    GgufFormat::ALL.into_iter().map(|f| (f, if f.block_elems() == 32 { &[32, 96, 224, 800, 1024][..] } else { &[256, 768][..] })).collect()
}

/// Decode raw GGUF blocks once into f32 host values for `check_def_decoded`.
pub(crate) fn decode_f32(fmt: GgufFormat, raw: &[u8], k: usize) -> Vec<f32> {
    decode(fmt, raw, k, Dtype::F32).into_iter().map(f32::from_bits).collect()
}

/// fused == the unfused graph == the host oracle (both over the decoder's f32 weights).
pub(crate) fn check_def(fused: &[u32], x: &Array, fmt: GgufFormat, raw: &[u8], n: usize, dt: Dtype, tag: &str) {
    let k = *x.shape().last().unwrap();
    let wv = decode_f32(fmt, raw, k);
    check_def_decoded(fused, x, &wv, n, dt, tag);
}

pub(crate) fn check_def_decoded(fused: &[u32], x: &Array, wv: &[f32], n: usize, dt: Dtype, tag: &str) {
    let k = *x.shape().last().unwrap();
    let rows = x.size() / k;
    let wg = Array::from_slice(wv, &[n, k], Device::Gpu).unwrap();
    assert_eq!(fused, qmm::unfused(&x.on(Device::Gpu), &wg, dt).to_bits().unwrap(), "fused vs GPU unfused {tag}");
    if rows <= 5 && k <= 288 {
        let wc = Array::from_slice(wv, &[n, k], Device::Cpu).unwrap();
        assert_eq!(fused, qmm::unfused(&x.on(Device::Cpu), &wc, dt).to_bits().unwrap(), "fused vs CPU unfused {tag}");
    }
    assert_eq!(fused, qmm::oracle(&x.astype(Dtype::F32).to_vec().unwrap(), wv, k, dt), "fused vs oracle {tag}");
}
