//! `gemma4v` encoder (docs/VISION.md §4.2): pixels mapped to `[-1, 1]`, a 16x16 patch conv
//! without bias, learned per-axis position rows, RMS-norm sandwich ViT blocks with per-head
//! q / k norms, a weightless v norm, 2-D NeoX RoPE (columns rotate the first half of each head,
//! rows the second, θ = 100) and unscaled attention, then the 3x3 average-pool embedder.

use super::weights::{has, linear, tensor_f32};
use super::VisionConfig;
use crate::gguf::Gguf;
use crate::nn::Linear;
use crate::{Array, AttnMask, BinaryOp, Device, Dtype, Error, ExecMode, MatmulImpl, Result};

struct Layer {
    ln1: Array,
    q: Linear,
    k: Linear,
    v: Linear,
    q_norm: Array,
    k_norm: Array,
    o: Linear,
    attn_post: Array,
    ln2: Array,
    gate: Linear,
    up: Linear,
    down: Linear,
    ffn_post: Array,
}

pub(super) struct GemmaVit {
    /// `[n_embd, 3 * p * p]` F32
    patch: Array,
    /// `[2, rows, n_embd]` position rows: index 0 by column, 1 by row
    pos: Array,
    layers: Vec<Layer>,
    std_bias: Option<Array>,
    std_scale: Option<Array>,
    proj: Linear,
    ones_e: Array,
    ones_d: Array,
}

const ROPE_THETA: f64 = 100.0;

impl GemmaVit {
    pub(super) fn load(g: &Gguf, c: &VisionConfig) -> Result<GemmaVit> {
        let (p, e, d) = (c.patch_size, c.n_embd, c.head_dim());
        let patch = tensor_f32(g, "v.patch_embd.weight")?;
        if patch.shape() != [e, 3, p, p] {
            return Err(Error::Format(format!("mmproj: v.patch_embd.weight has shape {:?}", patch.shape())));
        }
        let patch = patch.try_reshape(&[e, 3 * p * p])?;
        let pos = tensor_f32(g, "v.position_embd.weight")?;
        if pos.ndim() != 3 || pos.shape()[0] != 2 || pos.shape()[2] != e {
            return Err(Error::Format(format!("mmproj: gemma4v position table {:?} is not [2, rows, {e}]", pos.shape())));
        }
        if d % 4 != 0 {
            return Err(Error::Format("mmproj: gemma4v head dim must be a multiple of 4".into()));
        }
        if g.tensors().iter().any(|t| t.name.ends_with(".input_max") || t.name.ends_with(".output_max")) {
            return Err(Error::Unsupported("gemma4v clamped linears (input_max / output_max) are not supported".into()));
        }
        let w = |n: &str| tensor_f32(g, n);
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            let b = format!("v.blk.{i}");
            layers.push(Layer {
                ln1: w(&format!("{b}.ln1.weight"))?,
                q: linear(g, &format!("{b}.attn_q"), false)?,
                k: linear(g, &format!("{b}.attn_k"), false)?,
                v: linear(g, &format!("{b}.attn_v"), false)?,
                q_norm: w(&format!("{b}.attn_q_norm.weight"))?,
                k_norm: w(&format!("{b}.attn_k_norm.weight"))?,
                o: linear(g, &format!("{b}.attn_out"), false)?,
                attn_post: w(&format!("{b}.attn_post_norm.weight"))?,
                ln2: w(&format!("{b}.ln2.weight"))?,
                gate: linear(g, &format!("{b}.ffn_gate"), false)?,
                up: linear(g, &format!("{b}.ffn_up"), false)?,
                down: linear(g, &format!("{b}.ffn_down"), false)?,
                ffn_post: w(&format!("{b}.ffn_post_norm.weight"))?,
            });
        }
        let opt = |n: &str| if has(g, n) { tensor_f32(g, n).map(Some) } else { Ok(None) };
        let proj = linear(g, "mm.input_projection", false)?;
        if proj.in_features() != e || proj.out_features() != c.projection_dim {
            return Err(Error::Format("mmproj: input projection does not match n_embd / projection_dim".into()));
        }
        let dev = patch.device();
        let ones = |n: usize| Array::from_slice(&vec![1.0f32; n], &[n], dev);
        Ok(GemmaVit {
            patch,
            pos,
            layers,
            std_bias: opt("v.std_bias")?,
            std_scale: opt("v.std_scale")?,
            proj,
            ones_e: ones(e)?,
            ones_d: ones(d)?,
        })
    }

    /// `planar`: `[3, h, w]` of `u8 / 255`. Returns F32 `[(w/48) * (h/48), projection_dim]`.
    pub(super) fn forward(&self, c: &VisionConfig, planar: &[f32], w: usize, h: usize, dev: Device, exec: ExecMode) -> Result<Array> {
        let (p, e, nh, d, k) = (c.patch_size, c.n_embd, c.n_head, c.head_dim(), c.n_merge);
        let (gw, gh) = (w / p, h / p);
        if gw % k != 0 || gh % k != 0 || planar.len() != 3 * w * h {
            return Err(Error::InvalidArgument(format!("gemma4v encoder needs a {}-aligned image, got {w}x{h}", p * k)));
        }
        let rows_avail = self.pos.shape()[1];
        if gw > rows_avail || gh > rows_avail {
            return Err(Error::InvalidArgument(format!("gemma4v: a {gw}x{gh} patch grid exceeds the {rows_avail}-row position table")));
        }
        let n = gw * gh;
        let mm = match exec {
            ExecMode::Fast => MatmulImpl::Fast,
            _ => MatmulImpl::Exact,
        };
        // patches in raster order, features (channel, ky, kx), pixels mapped to 2x - 1
        let kk = 3 * p * p;
        let mut rows = vec![0f32; n * kk];
        for py in 0..gh {
            for px in 0..gw {
                let dst = &mut rows[(py * gw + px) * kk..(py * gw + px + 1) * kk];
                for ch in 0..3 {
                    for ky in 0..p {
                        let src = ch * w * h + (py * p + ky) * w + px * p;
                        for kx in 0..p {
                            dst[ch * p * p + ky * p + kx] = planar[src + kx] * 2.0 - 1.0;
                        }
                    }
                }
            }
        }
        let xp = Array::from_slice(&rows, &[n, kk], dev)?;
        let mut x = mm.matmul(&xp, &self.patch.try_t()?)?;
        let cols: Vec<u32> = (0..n).map(|i| (i % gw) as u32).collect();
        let rws: Vec<u32> = (0..n).map(|i| (i / gw) as u32).collect();
        let tab = |axis: usize, idx: &[u32]| -> Result<Array> {
            let t = self.pos.try_slice(0, axis, axis + 1)?.try_reshape(&[rows_avail, e])?;
            t.try_take_rows(&Array::from_indices(idx, &[n], dev)?)
        };
        x = x.try_binary(&tab(0, &cols)?, BinaryOp::Add)?.try_binary(&tab(1, &rws)?, BinaryOp::Add)?;

        // 2-D RoPE: the first d/2 dims by column, the last d/2 by row, NeoX pairs within each half
        let half = d / 2;
        let inv = reference::rope::default_inv_freq(half, ROPE_THETA);
        let table = |axis: &[u32]| -> Result<(Array, Array)> {
            let pos: Vec<u32> = axis.iter().flat_map(|&v| std::iter::repeat_n(v, inv.len())).collect();
            crate::rope::position_tables(&pos, &inv, dev)
        };
        let (cx, sx) = table(&cols)?;
        let (cy, sy) = table(&rws)?;
        let rope2d = |t: &Array| -> Result<Array> {
            let a = t.try_slice(-1, 0, half)?.try_rope(&cx, &sx, false)?;
            let b = t.try_slice(-1, half, d)?.try_rope(&cy, &sy, false)?;
            Array::try_concatenate(&[&a, &b], -1)
        };
        let heads = |y: &Array| y.try_reshape(&[1, n, nh, d])?.try_transpose(&[0, 2, 1, 3]);
        for l in &self.layers {
            let hn = x.try_rms_norm(&l.ln1, c.eps)?;
            let q = heads(&l.q.forward_with(&hn, mm)?)?.try_rms_norm(&l.q_norm, c.eps)?;
            let kx = heads(&l.k.forward_with(&hn, mm)?)?.try_rms_norm(&l.k_norm, c.eps)?;
            let v = heads(&l.v.forward_with(&hn, mm)?)?.try_rms_norm(&self.ones_d, c.eps)?;
            let a = Array::try_attention(&rope2d(&q)?, &rope2d(&kx)?, &v, 1.0, AttnMask::None)?;
            let a = a.try_transpose(&[0, 2, 1, 3])?.try_reshape(&[n, e])?;
            let ao = l.o.forward_with(&a, mm)?.try_rms_norm(&l.attn_post, c.eps)?;
            x = x.try_binary(&ao, BinaryOp::Add)?;
            let hn = x.try_rms_norm(&l.ln2, c.eps)?;
            let g = crate::gemma4::gelu_tanh_f32(&l.gate.forward_with(&hn, mm)?)?;
            let u = l.up.forward_with(&hn, mm)?;
            let f = l.down.forward_with(&g.try_binary(&u, BinaryOp::Mul)?, mm)?.try_rms_norm(&l.ffn_post, c.eps)?;
            x = x.try_binary(&f, BinaryOp::Add)?;
        }
        // k x k average pool over the patch grid, then sqrt(n_embd)
        let (ox, oy) = (gw / k, gh / k);
        let pooled = x
            .try_reshape(&[oy, k, ox, k, e])?
            .try_sum_axes(&[1, 3], false)?
            .try_binary(&Array::scalar(1.0 / (k * k) as f32, dev)?, BinaryOp::Mul)?
            .try_reshape(&[oy * ox, e])?;
        let mut y = pooled.try_binary(&Array::scalar((e as f32).sqrt(), dev)?, BinaryOp::Mul)?;
        if let (Some(b), Some(s)) = (&self.std_bias, &self.std_scale) {
            y = y.try_binary(b, BinaryOp::Sub)?.try_binary(s, BinaryOp::Mul)?;
        }
        let y = y.try_rms_norm(&self.ones_e, c.eps)?;
        let y = self.proj.forward_with(&y, mm)?;
        if y.dtype() != Dtype::F32 { y.try_astype(Dtype::F32) } else { Ok(y) }
    }
}
