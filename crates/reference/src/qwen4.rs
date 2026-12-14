//! Pure-Rust reference specification of the Qwen4 (`qwen4exp` / `qwen4_moe`) subsystems
//! (docs/FP_CONTRACT_QWEN4.md):
//! - multi-stream low-rank Hyper-Connections (`grouped_rms_norm`, `hc_mix_f32`, `hc_combine_f32`),
//! - Lightning-Indexer Sparse Attention (QSA) pooled-block scoring and deterministic `top_k` mask,
//! - N-gram hashed Per-Layer Embedding (PLE) row hashing and gated dilated causal conv injection.
//!
//! Every floating-point operation goes through [`crate::ops`] and the existing contracted
//! reference primitives so GPU == CPU bit-for-bit.

use crate::dtype::Dtype;
use crate::elementwise::{BinaryOp, CompareOp, UnaryOp, binary, compare, unary};
use crate::linalg::dot_chain;
use crate::moe::top_k_row;
use crate::norm::{rms_norm_row, softmax_row};
use crate::ops::{add, div, mul, rsqrt};
use crate::reduce::tree;

/// `x / (1 + exp(-x))` in f32 (twin of `rustmlx::linear::silu_f32`).
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    let d = binary(BinaryOp::Add, 1.0, unary(UnaryOp::Exp, unary(UnaryOp::Neg, x)));
    binary(BinaryOp::Div, x, d)
}

/// `1 / (1 + exp(-x))` in f32 (twin of `rustmlx::linear::sigmoid_f32`).
#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    let d = binary(BinaryOp::Add, 1.0, unary(UnaryOp::Exp, unary(UnaryOp::Neg, x)));
    binary(BinaryOp::Div, 1.0, d)
}

#[inline]
fn round_dt(dt: Dtype, v: f32) -> f32 {
    dt.load(dt.store(v))
}

/// Grouped per-stream RMSNorm over `[hc, d]` for one token (`x` in `dt`, `w_norm` `[hc * d]` in f32):
/// `R_dt(f32(R_dt(rms_norm(x[s], 1_d, eps))) * w_norm[s])`.
pub fn grouped_rms_norm_token(x: &[f32], w_norm: &[f32], hc: usize, d: usize, eps: f32, dt: Dtype) -> Vec<f32> {
    let ones = vec![1.0f32; d];
    let mut out = Vec::with_capacity(hc * d);
    for s in 0..hc {
        let u = rms_norm_row(&x[s * d..(s + 1) * d], &ones, eps);
        for j in 0..d {
            let ur = round_dt(dt, u[j]);
            out.push(round_dt(dt, mul(ur, w_norm[s * d + j])));
        }
    }
    out
}

/// Pre-layer Hyper-Connection mixer (`hc_mix`, docs/FP_CONTRACT_QWEN4.md §1) for one token
/// (`res_hc` `[hc * d]`, dense `w_down_inject` `[ (lr + inject_cols) * (hc * d) ]`, `w_up` `[ (hc * d) * lr ]`).
/// Returns `(mixed [d], Option<inject [hc]>)` rounded to `dt`.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_token(
    res_hc: &[f32],
    w_norm: &[f32],
    w_down: &[f32],
    w_up: &[f32],
    hc: usize,
    d: usize,
    lr: usize,
    has_inject: bool,
    eps: f32,
    dt: Dtype,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let hc_dim = hc * d;
    let xn = grouped_rms_norm_token(res_hc, w_norm, hc, d, eps, dt);
    let inv_hc = round_dt(dt, div(1.0, hc as f32));
    let rows = lr + if has_inject { hc } else { 0 };
    let mut proj = Vec::with_capacity(rows);
    for r in 0..rows {
        let dot = round_dt(dt, dot_chain(hc_dim, |c| xn[c], |c| w_down[r * hc_dim + c]));
        proj.push(round_dt(dt, mul(dot, inv_hc)));
    }
    let lo_act: Vec<f32> = proj[..lr].iter().map(|&v| round_dt(dt, silu_f32(v))).collect();
    let mut gated = Vec::with_capacity(hc_dim);
    for c in 0..hc_dim {
        let g = round_dt(dt, dot_chain(lr, |j| lo_act[j], |j| w_up[c * lr + j]));
        let sig = round_dt(dt, sigmoid_f32(g));
        gated.push(round_dt(dt, mul(xn[c], sig)));
    }
    // Sequential left fold over streams s = 0..hc
    let mut acc = gated[..d].to_vec();
    for s in 1..hc {
        for j in 0..d {
            acc[j] = round_dt(dt, add(acc[j], gated[s * d + j]));
        }
    }
    let mixed: Vec<f32> = acc.into_iter().map(|v| round_dt(dt, mul(v, inv_hc))).collect();
    let inject = has_inject.then(|| proj[lr..lr + hc].to_vec());
    (mixed, inject)
}

/// Post-layer Hyper-Connection combine (`hc_combine`, docs/FP_CONTRACT_QWEN4.md §1) for one token:
/// `res_hc' = res_hc + block_out * (R_dt(sigmoid_f32(inject)) * R_dt(2.0))`.
pub fn hc_combine_token(res_hc: &[f32], block_out: &[f32], inject: &[f32], hc: usize, d: usize, dt: Dtype) -> Vec<f32> {
    let two = round_dt(dt, 2.0);
    let mut out = Vec::with_capacity(hc * d);
    for s in 0..hc {
        let w = round_dt(dt, mul(round_dt(dt, sigmoid_f32(inject[s])), two));
        for j in 0..d {
            let scaled = round_dt(dt, mul(block_out[j], w));
            out.push(round_dt(dt, add(res_hc[s * d + j], scaled)));
        }
    }
    out
}

/// Deterministic 64-bit host N-gram row hash (`ple_ngram_rows`, docs/FP_CONTRACT_QWEN4.md §4.1).
/// `prev` holds up to `ngram_size - 1` predecessor tokens before `tokens` (oldest first) for a
/// single sequence (when `batch_size == 1`; for `batch_size > 1`, `prev` is empty and `tokens`
/// is `[batch_size, seq_len]`). Returns `[batch_size * seq_len * ple_n_heads]` row indices.
#[allow(clippy::too_many_arguments)]
pub fn ple_ngram_rows(
    prev: &[u32],
    tokens: &[u32],
    batch_size: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos_token_id: u32,
    multipliers: &[u64],
    head_offsets: &[u64],
    head_vocab_sizes: &[u64],
) -> Vec<usize> {
    let seq_len = tokens.len().checked_div(batch_size).unwrap_or(0);
    let n_heads = (ngram_size - 1) * heads_per_ngram;
    let mut out = vec![0usize; batch_size * seq_len * n_heads];
    let mut ctx = vec![0u64; ngram_size];
    for b in 0..batch_size {
        let seq = &tokens[b * seq_len..(b + 1) * seq_len];
        let hist = if batch_size == 1 { prev } else { &[] };
        for i in 0..seq_len {
            ctx[0] = u64::from(seq[i]);
            let mut cut = false;
            for (s, slot) in ctx.iter_mut().enumerate().take(ngram_size).skip(1) {
                let total_pos = hist.len() + i;
                if !cut && total_pos >= s {
                    let idx = total_pos - s;
                    let t = if idx < hist.len() { hist[idx] } else { seq[idx - hist.len()] };
                    if t == eos_token_id {
                        cut = true;
                    }
                    *slot = u64::from(if cut { eos_token_id } else { t });
                } else {
                    cut = true;
                    *slot = u64::from(eos_token_id);
                }
            }
            for n in 2..=ngram_size {
                let mut mixed = ctx[0].wrapping_mul(multipliers[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(multipliers[j]);
                }
                let base = (n - 2) * heads_per_ngram;
                for g in 0..heads_per_ngram {
                    let h = base + g;
                    let row = (mixed % head_vocab_sizes[h]).wrapping_add(head_offsets[h]);
                    out[(b * seq_len + i) * n_heads + h] = row as usize;
                }
            }
        }
    }
    out
}

/// PLE signed-sqrt gate for one `(token, stream)` pair (`key_s` `[d]`, `query_s` `[d]` in `dt`):
/// `s = tree_sum(key_s * query_s) * R_dt(rsqrt(d))`,
/// `mag = sqrt(max(abs(s), R_dt(1e-6)))`, `gate = R_dt(sigmoid_f32(sgn(s) * mag))`.
pub fn ple_gate_stream(key_s: &[f32], query_s: &[f32], dt: Dtype) -> f32 {
    let prods: Vec<f32> = key_s.iter().zip(query_s).map(|(&a, &b)| round_dt(dt, mul(a, b))).collect();
    let sum = round_dt(dt, tree(&prods, 0.0, add));
    let scale = round_dt(dt, rsqrt(key_s.len() as f32));
    let s = round_dt(dt, mul(sum, scale));
    let abs_s = unary(UnaryOp::Abs, s);
    let floor = round_dt(dt, 1e-6);
    let clamped = round_dt(dt, binary(BinaryOp::Maximum, abs_s, floor));
    let mag = round_dt(dt, unary(UnaryOp::Sqrt, clamped));
    let sgn = if compare(CompareOp::Gt, s, 0.0) {
        round_dt(dt, 1.0)
    } else if compare(CompareOp::Lt, s, 0.0) {
        round_dt(dt, -1.0)
    } else {
        round_dt(dt, 0.0)
    };
    let signed_mag = round_dt(dt, mul(sgn, mag));
    round_dt(dt, sigmoid_f32(signed_mag))
}

/// QSA rectified pool scores (`[t_q, n_pool]` in f32) and additive `[t_q, t_k]` selection mask
/// (`0.0` kept, `-inf` masked) for one sequence (docs/FP_CONTRACT_QWEN4.md §3).
/// `q_idx` is `[n_idx_h, t_q, idx_dim]` (post-norm, post-RoPE, f32), `k_pool` is `[n_pool, idx_dim]`
/// (post-mean, post-norm, post-RoPE at `b * kpool`, f32).
#[allow(clippy::too_many_arguments)]
pub fn qsa_scores_and_mask(
    q_idx: &[f32],
    k_pool: &[f32],
    n_idx_h: usize,
    t_q: usize,
    t_k: usize,
    idx_dim: usize,
    offset: usize,
    kpool: usize,
    top_k_budget: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n_pool = t_k / kpool;
    if n_pool == 0 {
        let mut mask = vec![f32::NEG_INFINITY; t_q * t_k];
        for i in 0..t_q {
            let p = offset + i;
            for j in 0..=p.min(t_k.saturating_sub(1)) {
                mask[i * t_k + j] = 0.0;
            }
        }
        return (vec![], mask);
    }
    let scale = rsqrt(idx_dim as f32);
    let mut scores = vec![f32::NEG_INFINITY; t_q * n_pool];
    for i in 0..t_q {
        let p = offset + i;
        let nv = (p + 1) / kpool;
        for b in 0..nv.min(n_pool) {
            let mut acc = 0.0f32;
            for h in 0..n_idx_h {
                let q_off = (h * t_q + i) * idx_dim;
                let k_off = b * idx_dim;
                let qk = dot_chain(idx_dim, |c| q_idx[q_off + c], |c| k_pool[k_off + c]);
                let hs = mul(unary(UnaryOp::Relu, qk), scale);
                acc = add(acc, hs);
            }
            scores[i * n_pool + b] = acc;
        }
    }
    let k_sel = n_pool.min(top_k_budget / kpool);
    let mut mask = vec![f32::NEG_INFINITY; t_q * t_k];
    for i in 0..t_q {
        let p = offset + i;
        let nv = ((p + 1) / kpool).min(n_pool);
        let picked = top_k_row(&scores[i * n_pool..(i + 1) * n_pool], k_sel);
        for &b in &picked {
            let bu = b as usize;
            if bu < nv {
                for m in 0..kpool {
                    mask[i * t_k + bu * kpool + m] = 0.0;
                }
            }
        }
        for j in (nv * kpool)..=p.min(t_k.saturating_sub(1)) {
            mask[i * t_k + j] = 0.0;
        }
    }
    (scores, mask)
}

/// Compacted strictly ascending selected key list `J(p)` (`p = offset + i`) for each query row
/// `i in 0..t_q` (docs/FP_CONTRACT_QWEN4.md §3.4).
#[allow(clippy::too_many_arguments)]
pub fn qsa_selected_keys(
    q_idx: &[f32],
    k_pool: &[f32],
    n_idx_h: usize,
    t_q: usize,
    t_k: usize,
    idx_dim: usize,
    offset: usize,
    kpool: usize,
    top_k_budget: usize,
) -> Vec<Vec<usize>> {
    let n_pool = t_k / kpool;
    let b_top = top_k_budget / kpool;
    if n_pool <= b_top {
        return (0..t_q)
            .map(|i| (0..=(offset + i).min(t_k.saturating_sub(1))).collect())
            .collect();
    }
    let scale = rsqrt(idx_dim as f32);
    let mut out = Vec::with_capacity(t_q);
    for i in 0..t_q {
        let p = offset + i;
        let nv = ((p + 1) / kpool).min(n_pool);
        let kb = nv.min(b_top);
        let mut vis_scores = Vec::with_capacity(nv);
        for b in 0..nv {
            let mut acc = 0.0f32;
            for h in 0..n_idx_h {
                let q_off = (h * t_q + i) * idx_dim;
                let k_off = b * idx_dim;
                let qk = dot_chain(idx_dim, |c| q_idx[q_off + c], |c| k_pool[k_off + c]);
                let hs = mul(unary(UnaryOp::Relu, qk), scale);
                acc = add(acc, hs);
            }
            vis_scores.push(acc);
        }
        let picked = top_k_row(&vis_scores, kb);
        let tail_end = p.min(t_k.saturating_sub(1));
        let mut keys = Vec::with_capacity(kb * kpool + (tail_end + 1).saturating_sub(nv * kpool));
        for &b in &picked {
            let base = (b as usize) * kpool;
            for m in 0..kpool {
                keys.push(base + m);
            }
        }
        for j in (nv * kpool)..=tail_end {
            keys.push(j);
        }
        out.push(keys);
    }
    out
}

/// Gathered sparse GQA attention for one `(query, head)` row `q_row` (`[d]`) over ascending
/// selected key indices `selected` into `k_kv`, `v_kv` (`[t_k, d]`, already widened to `f32`;
/// docs/FP_CONTRACT_QWEN4.md §3.5). Returns `f32` values rounded once to `dt`.
pub fn qsa_sparse_attention_row(
    q_row: &[f32],
    k_kv: &[f32],
    v_kv: &[f32],
    selected: &[usize],
    d: usize,
    scale_t: f32,
    dt: Dtype,
) -> Vec<f32> {
    let m = selected.len();
    let scores: Vec<f32> = selected
        .iter()
        .map(|&j| {
            let dot = round_dt(dt, dot_chain(d, |dd| q_row[dd], |dd| k_kv[j * d + dd]));
            round_dt(dt, mul(dot, scale_t))
        })
        .collect();
    let probs: Vec<f32> = softmax_row(&scores).into_iter().map(|p| round_dt(dt, p)).collect();
    (0..d)
        .map(|dd| {
            let v = dot_chain(m, |idx| probs[idx], |idx| v_kv[selected[idx] * d + dd]);
            round_dt(dt, v)
        })
        .collect()
}
