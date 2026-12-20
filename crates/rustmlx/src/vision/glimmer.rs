//! `muse-glimmer-1.5` encoder (docs/VISION.md §4.3): two temporal patch kernels summed, learned
//! positions resized bilinearly (pixel centres), pre-LN ViT blocks with separate Q / K / V,
//! 2-axis interleaved RoPE on 1-based patch coordinates, attention inside 32 x 32 patch windows
//! except on every 4th and the last layer (full attention), `post_ln`, a 2x2 pixel shuffle
//! (channel-outer) and the three-layer GELU adapter into the language model's width.

use super::weights::{linear, tensor_f32};
use super::VisionConfig;
use crate::gguf::Gguf;
use crate::nn::Linear;
use crate::{Array, AttnMask, BinaryOp, Device, Dtype, Error, ExecMode, MatmulImpl, Result};

struct Layer {
    ln1: (Array, Array),
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    ln2: (Array, Array),
    up: Linear,
    down: Linear,
}

pub(super) struct GlimmerVit {
    /// `[n_embd, 3 * p * p]` F32, features ordered (channel, row, column)
    patch: [Array; 2],
    pos_table: Vec<f32>,
    pos_side: usize,
    pre_ln: (Array, Array),
    layers: Vec<Layer>,
    post_ln: (Array, Array),
    mm: [Linear; 3],
}

const ROPE_THETA: f64 = 10_000.0;
/// Every `GLOBAL_EVERY`-th layer (and the last) attends over the whole image.
const GLOBAL_EVERY: usize = 4;

/// The resized pixel size `(width, height)` of a `w x h` image: the grid of `patch_hw`-pixel
/// cells (floor / ceil of the aspect-preserving size, at most `max_tokens` cells) whose aspect ratio
/// is closest to the image's, ties to more cells (transformers' `get_aspect_ratio_preserving_size`).
pub(super) fn target_pixels(w: usize, h: usize, patch_hw: usize, max_tokens: usize) -> Option<(usize, usize)> {
    let mut nph = h as f64 / patch_hw as f64;
    let mut npw = w as f64 / patch_hw as f64;
    let ratio = if nph > 0.0 { npw / nph } else { 1.0 };
    if nph * npw > max_tokens as f64 {
        nph = (max_tokens as f64 / ratio).sqrt();
        npw = nph * ratio;
    }
    let target_ar = h as f64 / w as f64;
    let mut best: Option<(usize, usize, f64)> = None;
    for ph in [nph.floor() as usize, nph.ceil() as usize] {
        for pw in [npw.floor() as usize, npw.ceil() as usize] {
            if ph < 1 || pw < 1 || ph * pw > max_tokens {
                continue;
            }
            let d = (ph as f64 / pw as f64 - target_ar).abs();
            if best.is_none_or(|(bh, bw, bd)| d < bd || (d == bd && ph * pw > bh * bw)) {
                best = Some((ph, pw, d));
            }
        }
    }
    let (ph, pw) = best.map_or((nph.round().max(1.0) as usize, npw.round().max(1.0) as usize), |(a, b, _)| (a, b));
    // an extreme aspect ratio leaves no grid under the cap (a one-cell-high strip wider than it)
    (ph.saturating_mul(pw) <= max_tokens).then_some((pw * patch_hw, ph * patch_hw))
}

/// Windows of `win x win` patches in raster order of windows, then raster inside each: the
/// original raster index of every sequence position, and each window's token count.
fn window_order(gw: usize, gh: usize, win: usize) -> (Vec<usize>, Vec<usize>) {
    let mut perm = Vec::with_capacity(gw * gh);
    let mut lens = Vec::new();
    for wy in 0..gh.div_ceil(win) {
        for wx in 0..gw.div_ceil(win) {
            let before = perm.len();
            for hh in 0..win {
                for ww in 0..win {
                    let (gy, gx) = (wy * win + hh, wx * win + ww);
                    if gy < gh && gx < gw {
                        perm.push(gy * gw + gx);
                    }
                }
            }
            if perm.len() > before {
                lens.push(perm.len() - before);
            }
        }
    }
    (perm, lens)
}

/// The `[side, side]` table resized to `[gh, gw]` (raster order) by bilinear interpolation with
/// pixel centres (`x = (i + 0.5) / scale - 0.5`, edges clamped), in f32 as the reference does.
fn interp_pos(table: &[f32], side: usize, e: usize, gw: usize, gh: usize) -> Vec<f32> {
    let coord = |i: usize, out: usize| -> (usize, usize, f32) {
        let sf = out as f32 / side as f32;
        let x = (i as f32 + 0.5) / sf - 0.5;
        let x0 = x.floor() as i64;
        let (a, b) = (x0.clamp(0, side as i64 - 1) as usize, (x0 + 1).clamp(0, side as i64 - 1) as usize);
        (a, b, (x - a as f32).clamp(0.0, 1.0))
    };
    let mut out = vec![0f32; gw * gh * e];
    for i1 in 0..gh {
        let (y0, y1, dy) = coord(i1, gh);
        for i0 in 0..gw {
            let (x0, x1, dx) = coord(i0, gw);
            let o = (i1 * gw + i0) * e;
            let (ra, rb, rc, rd) = ((y0 * side + x0) * e, (y0 * side + x1) * e, (y1 * side + x0) * e, (y1 * side + x1) * e);
            for f in 0..e {
                let (a, b, cc, dd) = (table[ra + f], table[rb + f], table[rc + f], table[rd + f]);
                out[o + f] = a * (1.0 - dx) * (1.0 - dy) + b * dx * (1.0 - dy) + cc * (1.0 - dx) * dy + dd * dx * dy;
            }
        }
    }
    out
}

/// `0.5 * x * (1 + erf(x / sqrt 2))` with the rational `erf` approximation of Abramowitz and Stegun
/// 7.1.26 (absolute error 1.5e-7), on an F32 array.
fn gelu_erf(x: &Array) -> Result<Array> {
    let s = |v: f32| Array::scalar(v, x.device());
    let z = x.try_binary(&s(std::f32::consts::FRAC_1_SQRT_2)?, BinaryOp::Mul)?;
    let a = z.try_abs()?;
    let t = s(1.0)?.try_binary(&s(1.0)?.try_binary(&a.try_binary(&s(0.327_591_1)?, BinaryOp::Mul)?, BinaryOp::Add)?, BinaryOp::Div)?;
    let mut p = t.try_binary(&s(1.061_405_4)?, BinaryOp::Mul)?;
    for c in [-1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
        p = p.try_binary(&s(c)?, BinaryOp::Add)?.try_binary(&t, BinaryOp::Mul)?;
    }
    let decay = a.try_binary(&a, BinaryOp::Mul)?.try_neg()?.try_exp()?;
    let y = s(1.0)?.try_binary(&p.try_binary(&decay, BinaryOp::Mul)?, BinaryOp::Sub)?;
    let neg = z.try_compare(&s(0.0)?, crate::CompareOp::Lt)?;
    let erf = Array::try_where(&neg, &y.try_neg()?, &y)?;
    s(0.5)?.try_binary(x, BinaryOp::Mul)?.try_binary(&s(1.0)?.try_binary(&erf, BinaryOp::Add)?, BinaryOp::Mul)
}

impl GlimmerVit {
    pub(super) fn load(g: &Gguf, c: &VisionConfig) -> Result<GlimmerVit> {
        let p = c.patch_size;
        let patch_w = |name: &str| -> Result<Array> {
            let w = tensor_f32(g, name)?;
            if w.shape() != [c.n_embd, 3, p, p] {
                return Err(Error::Format(format!("mmproj: {name} has shape {:?}, expected [{}, 3, {p}, {p}]", w.shape(), c.n_embd)));
            }
            w.try_reshape(&[c.n_embd, 3 * p * p])
        };
        if c.n_layer == 0 {
            return Err(Error::Format("mmproj: muse-glimmer-1.5 needs at least one block (also refused by the config check)".into()));
        }
        let patch = [patch_w("v.patch_embd.weight")?, patch_w("v.patch_embd.weight.1")?];
        let pos = tensor_f32(g, "v.position_embd.weight")?;
        let n_pos = pos.shape().first().copied().unwrap_or(0);
        let side = (n_pos as f64).sqrt() as usize;
        if side * side != n_pos || side < 2 || pos.shape() != [n_pos, c.n_embd] {
            return Err(Error::Format(format!("mmproj: position table {:?} is not a square grid of {} features", pos.shape(), c.n_embd)));
        }
        let ln = |n: &str| -> Result<(Array, Array)> { Ok((tensor_f32(g, &format!("{n}.weight"))?, tensor_f32(g, &format!("{n}.bias"))?)) };
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            let b = format!("v.blk.{i}");
            let layer = Layer {
                ln1: ln(&format!("{b}.ln1"))?,
                q: linear(g, &format!("{b}.attn_q"), true)?,
                k: linear(g, &format!("{b}.attn_k"), true)?,
                v: linear(g, &format!("{b}.attn_v"), true)?,
                o: linear(g, &format!("{b}.attn_out"), true)?,
                ln2: ln(&format!("{b}.ln2"))?,
                up: linear(g, &format!("{b}.ffn_up"), true)?,
                down: linear(g, &format!("{b}.ffn_down"), true)?,
            };
            if layer.q.out_features() != c.n_embd || layer.up.out_features() != c.n_ff {
                return Err(Error::Format(format!("mmproj: layer {i} projections do not match n_embd / n_ff")));
            }
            layers.push(layer);
        }
        // the adapter weights are BF16 on disk; F32 copies keep every matmul on the F32 paths
        let mm = |i: usize| -> Result<Linear> {
            match linear(g, &format!("mm.{i}"), false)? {
                Linear::Dense { w, bias } if w.dtype() != Dtype::F32 => Ok(Linear::Dense { w: w.try_astype(Dtype::F32)?, bias }),
                other => Ok(other),
            }
        };
        let mm = [mm(0)?, mm(1)?, mm(2)?];
        if mm[0].in_features() != 4 * c.n_embd || mm[2].out_features() != c.projection_dim {
            return Err(Error::Format("mmproj: adapter shapes do not match n_embd / projection_dim".into()));
        }
        Ok(GlimmerVit { patch, pos_table: pos.to_vec()?, pos_side: side, pre_ln: ln("v.pre_ln")?, layers, post_ln: ln("v.post_ln")?, mm })
    }

    /// `planar`: normalised `[3, h, w]` f32. Returns F32 `[(w/28) * (h/28), projection_dim]`.
    pub(super) fn forward(&self, c: &VisionConfig, planar: &[f32], w: usize, h: usize, dev: Device, exec: ExecMode) -> Result<Array> {
        let p = c.patch_size;
        let (gw, gh) = (w / p, h / p);
        if gw % 2 != 0 || gh % 2 != 0 || planar.len() != 3 * w * h {
            return Err(Error::InvalidArgument(format!("the muse-glimmer encoder needs a {}-aligned image, got {w}x{h}", 2 * p)));
        }
        let n = gw * gh;
        let mm = match exec {
            ExecMode::Fast => MatmulImpl::Fast,
            _ => MatmulImpl::Exact,
        };
        let (order, win_lens) = window_order(gw, gh, self.pos_side);

        // patch rows in window order: features (channel, ky, kx)
        let k = 3 * p * p;
        let mut rows = vec![0f32; n * k];
        for (seq, &orig) in order.iter().enumerate() {
            let (py, px) = (orig / gw, orig % gw);
            let dst = &mut rows[seq * k..(seq + 1) * k];
            for ch in 0..3 {
                for ky in 0..p {
                    let src = ch * w * h + (py * p + ky) * w + px * p;
                    dst[ch * p * p + ky * p..ch * p * p + ky * p + p].copy_from_slice(&planar[src..src + p]);
                }
            }
        }
        let xp = Array::from_slice(&rows, &[n, k], dev)?;
        let conv = |wt: &Array| mm.matmul(&xp, &wt.try_t()?);
        let mut x = conv(&self.patch[0])?.try_binary(&conv(&self.patch[1])?, BinaryOp::Add)?;
        let pos = interp_pos(&self.pos_table, self.pos_side, c.n_embd, gw, gh);
        let mut pos_seq = vec![0f32; n * c.n_embd];
        for (seq, &orig) in order.iter().enumerate() {
            pos_seq[seq * c.n_embd..(seq + 1) * c.n_embd].copy_from_slice(&pos[orig * c.n_embd..(orig + 1) * c.n_embd]);
        }
        x = x.try_binary(&Array::from_slice(&pos_seq, &[n, c.n_embd], dev)?, BinaryOp::Add)?;
        x = x.try_layer_norm(&self.pre_ln.0, &self.pre_ln.1, c.eps)?;

        // 2-axis RoPE on interleaved pairs: the first half of each head by 1-based column, the second by row
        let d = c.head_dim();
        let half = d / 2;
        let quarter = half / 2;
        let inv = reference::rope::default_inv_freq(half, ROPE_THETA);
        if inv.len() != quarter {
            return Err(Error::Internal("vision rope frequency count".into()));
        }
        let inv2: Vec<f64> = inv.iter().chain(inv.iter()).copied().collect();
        let mut posv = Vec::with_capacity(n * half);
        for &orig in &order {
            posv.extend(std::iter::repeat_n((orig % gw + 1) as u32, quarter));
            posv.extend(std::iter::repeat_n((orig / gw + 1) as u32, half - quarter));
        }
        let (cos, sin) = crate::rope::position_tables(&posv, &inv2, dev)?;
        let scale = 1.0 / (d as f32).sqrt();
        let last = self.layers.len().saturating_sub(1);

        for (il, l) in self.layers.iter().enumerate() {
            let hn = x.try_layer_norm(&l.ln1.0, &l.ln1.1, c.eps)?;
            let head = |lin: &Linear| -> Result<Array> { lin.forward_with(&hn, mm)?.try_reshape(&[1, n, c.n_head, d])?.try_transpose(&[0, 2, 1, 3]) };
            let q = head(&l.q)?.try_rope(&cos, &sin, true)?;
            let kk = head(&l.k)?.try_rope(&cos, &sin, true)?;
            let v = head(&l.v)?;
            let global = il == last || (il + 1) % GLOBAL_EVERY == 0 || win_lens.len() == 1;
            let a = if global {
                Array::try_attention(&q, &kk, &v, scale, AttnMask::None)?
            } else {
                let mut parts = Vec::with_capacity(win_lens.len());
                let mut off = 0;
                for &len in &win_lens {
                    let s = |t: &Array| t.try_slice(2, off, off + len);
                    parts.push(Array::try_attention(&s(&q)?, &s(&kk)?, &s(&v)?, scale, AttnMask::None)?);
                    off += len;
                }
                let refs: Vec<&Array> = parts.iter().collect();
                Array::try_concatenate(&refs, 2)?
            };
            let a = a.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[n, c.n_embd])?;
            x = x.try_binary(&l.o.forward_with(&a, mm)?, BinaryOp::Add)?;
            let hn = x.try_layer_norm(&l.ln2.0, &l.ln2.1, c.eps)?;
            let act = gelu_erf(&l.up.forward_with(&hn, mm)?)?;
            x = x.try_binary(&l.down.forward_with(&act, mm)?, BinaryOp::Add)?;
        }
        let x = x.try_layer_norm(&self.post_ln.0, &self.post_ln.1, c.eps)?;

        // un-permute and shuffle 2x2 neighbours in one gather: output token (oy, ox) takes its four
        // patches (row-major inside the block), laid out channel-outer
        let mut seq_of = vec![0u32; n];
        for (seq, &orig) in order.iter().enumerate() {
            seq_of[orig] = seq as u32;
        }
        let mut gather = Vec::with_capacity(n);
        for oy in 0..gh / 2 {
            for ox in 0..gw / 2 {
                for (ry, rx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    gather.push(seq_of[(2 * oy + ry) * gw + 2 * ox + rx]);
                }
            }
        }
        let idx = Array::from_indices(&gather, &[n], dev)?;
        let shuffled = x.try_take_rows(&idx)?.try_reshape(&[n / 4, 4, c.n_embd])?.try_transpose(&[0, 2, 1])?.try_reshape(&[n / 4, 4 * c.n_embd])?;
        let y = gelu_erf(&self.mm[0].forward_with(&shuffled, mm)?)?;
        let y = gelu_erf(&self.mm[1].forward_with(&y, mm)?)?;
        let y = self.mm[2].forward_with(&y, mm)?;
        if y.dtype() != Dtype::F32 { y.try_astype(Dtype::F32) } else { Ok(y) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_follows_the_aspect_ratio_within_the_token_cap() {
        // 1000 x 500 at 28 px cells, 1024 tokens: 35.7 x 17.9 cells -> 36 x 18
        assert_eq!(target_pixels(1000, 500, 28, 1024), Some((36 * 28, 18 * 28)));
        // a tiny image keeps its (rounded-up) grid; a huge one is capped
        assert_eq!(target_pixels(28, 28, 28, 1024), Some((28, 28)));
        let (w, h) = target_pixels(8000, 6000, 28, 1024).unwrap_or((0, 0));
        assert!((w / 28) * (h / 28) <= 1024 && w % 28 == 0 && h % 28 == 0);
        assert_eq!(target_pixels(1, 1, 28, 1024), Some((28, 28)));
        // extreme strips: 714 cells wide fits, 2143 does not
        assert_eq!(target_pixels(20000, 28, 28, 1024), Some((714 * 28, 28)));
        assert_eq!(target_pixels(60000, 28, 28, 1024), None);
    }

    #[test]
    fn windows_tile_the_grid_in_raster_order() {
        let (perm, lens) = window_order(5, 3, 2);
        assert_eq!(lens, vec![4, 4, 2, 2, 2, 1]);
        assert_eq!(&perm[..4], &[0, 1, 5, 6]);
        let mut sorted = perm.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..15).collect::<Vec<_>>());
    }
}
