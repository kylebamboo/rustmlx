//! KV cache modes: the spec of `kvcache.metal` (docs/FP_CONTRACT.md "KV cache modes").
//!
//! - [`Layout`]: which cached positions a query sees (full, or a sliding window with sinks) and
//!   where each position is stored (identity, or sinks plus a ring).
//! - [`quantize_row`] / [`dequantize_row`]: the packed (token, KV head) row of the quantised
//!   cache, exactly `quant::quantize`'s per-group formula.
//! - [`attention_row`]: one query row over its visible keys in logical (ascending position)
//!   order, with the softmax tree slot of each key equal to its position.

use crate::dtype::Dtype;
use crate::fp::{CANONICAL_NAN_F32, flush};
use crate::linalg::dot_chain;
use crate::math::exp_f32;
use crate::ops::{add, div, fma, mul, rint, sub};
use crate::reduce::{TG, max_combine, tree};

/// Visibility and storage map of a KV cache. `window == 0` means unlimited (the full model);
/// `ring == 0` means position j is stored at row j.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Layout {
    pub sinks: u32,
    pub window: u32,
    pub ring: u32,
}

/// The visible keys of one query position: `[0, s_vis) ∪ [w0, w0 + n - s_vis)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Visible {
    pub s_vis: usize,
    pub w0: usize,
    /// Total visible keys (sinks + window).
    pub n: usize,
}

impl Visible {
    /// Position of the l-th visible key in logical order.
    pub fn pos(&self, l: usize) -> usize {
        if l < self.s_vis { l } else { self.w0 + (l - self.s_vis) }
    }
}

impl Layout {
    pub const FULL: Layout = Layout { sinks: 0, window: 0, ring: 0 };

    /// `V(p) = {j <= p : j < S} ∪ {j <= p : p - j < W}` (W = 0: unlimited).
    pub fn visible(&self, p: usize) -> Visible {
        let s = self.sinks as usize;
        let s_vis = s.min(p + 1);
        let mut w0 = s;
        if self.window != 0 && p + 1 > self.window as usize {
            w0 = w0.max(p + 1 - self.window as usize);
        }
        let nw = if p >= w0 { p - w0 + 1 } else { 0 };
        Visible { s_vis, w0, n: s_vis + nw }
    }

    /// Whether key position j is visible to query position p (the set definition).
    pub fn is_visible(&self, p: usize, j: usize) -> bool {
        j <= p && (j < self.sinks as usize || self.window == 0 || p - j < self.window as usize)
    }

    /// Storage row of position j.
    pub fn row(&self, j: usize) -> usize {
        let s = self.sinks as usize;
        if self.ring == 0 || j < s { j } else { s + (j - s) % self.ring as usize }
    }
}

/// Quantisation of one cached row: `bits` in {4, 8}, `group` dividing D.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Quant {
    pub bits: u32,
    pub group: u32,
}

impl Quant {
    /// 8-bit, groups of 64 (MLX's default for quantised KV caches): the supported mode.
    pub const Q8: Quant = Quant { bits: 8, group: 64 };
    /// 4-bit, groups of 64: an experiment, not a supported mode.
    pub const Q4: Quant = Quant { bits: 4, group: 64 };

    pub fn check(&self, d: usize) -> Result<(), String> {
        if !matches!(self.bits, 4 | 8) {
            return Err(format!("KV quantisation bits must be 4 or 8, got {}", self.bits));
        }
        if !matches!(self.group, 32 | 64) || !d.is_multiple_of(self.group as usize) {
            return Err(format!("KV quantisation group must be 32 or 64 and divide head_dim {d}, got {}", self.group));
        }
        Ok(())
    }
    /// u32 words of value data in a row of D values.
    pub fn value_words(&self, d: usize) -> usize {
        d * self.bits as usize / 32
    }
    /// u32 words of one packed row (values, then per-group parameters).
    pub fn row_words(&self, d: usize, dt: Dtype) -> usize {
        self.value_words(d) + d / self.group as usize * param_words(dt)
    }
}

/// u32 words of one group's (scale, bias): one for 16-bit dtypes (scale low, bias high), two for f32.
pub fn param_words(dt: Dtype) -> usize {
    if dt.size() == 4 { 2 } else { 1 }
}

/// min/max as selections in the order -0 < +0 (values already flushed, finite).
fn lo_hi(vals: &[f32]) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in vals {
        if v < lo || (v == lo && v.is_sign_negative()) {
            lo = v;
        }
        if v > hi || (v == hi && v.is_sign_positive()) {
            hi = v;
        }
    }
    (lo, hi)
}

/// Quantise one row of D values (f32 values of the dtype `dt`) into its packed u32 words
/// (FP_CONTRACT "KV cache modes", quantised cache). Never fails: a non-finite group is
/// poisoned (NaN parameters, q = 0).
pub fn quantize_row(x: &[f32], q: Quant, dt: Dtype) -> Vec<u32> {
    let d = x.len();
    let (bits, group) = (q.bits, q.group as usize);
    let levels = ((1u32 << bits) - 1) as f32;
    let per = 32 / bits as usize;
    let vw = q.value_words(d);
    let pw = param_words(dt);
    let mut out = vec![0u32; q.row_words(d, dt)];
    let nan = dt.canonical_nan().unwrap_or(CANONICAL_NAN_F32);
    for (g, g0) in (0..d).step_by(group).enumerate() {
        let vals: Vec<f32> = x[g0..g0 + group].iter().map(|&v| flush(v)).collect();
        let finite = vals.iter().all(|v| v.is_finite());
        let (s_bits, b_bits, s, b) = if finite {
            let (lo, hi) = lo_hi(&vals);
            let range = sub(hi, lo);
            let scale = if range > 0.0 { div(range, levels) } else { 1.0 };
            let (sb, bb) = (dt.store(scale), dt.store(lo));
            let (s, b) = (dt.load(sb), dt.load(bb));
            if range.is_finite() && s.is_finite() && b.is_finite() { (sb, bb, s, b) } else { (nan, nan, f32::NAN, f32::NAN) }
        } else {
            (nan, nan, f32::NAN, f32::NAN)
        };
        if s.is_finite() {
            for (j, &v) in vals.iter().enumerate() {
                let r = rint(div(sub(v, b), s));
                // clamp; a NaN quotient (0/0 when the scale flushed to 0) gives 0
                let qv = if r.is_nan() || r <= 0.0 { 0 } else if r >= levels { levels as u32 } else { r as u32 };
                let k = g0 + j;
                out[k / per] |= qv << ((k % per) as u32 * bits);
            }
        }
        if pw == 2 {
            out[vw + 2 * g] = s_bits;
            out[vw + 2 * g + 1] = b_bits;
        } else {
            out[vw + g] = s_bits | (b_bits << 16);
        }
    }
    out
}

/// (scale, bias) of group g of a packed row, as dtype values.
fn params(row: &[u32], q: Quant, d: usize, dt: Dtype, g: usize) -> (f32, f32) {
    let vw = q.value_words(d);
    if param_words(dt) == 2 { (dt.load(row[vw + 2 * g]), dt.load(row[vw + 2 * g + 1])) } else { (dt.load(row[vw + g] & 0xffff), dt.load(row[vw + g] >> 16)) }
}

/// Dequantised value k of a packed row: `R(fma(s, q, b))`.
pub fn dequant_at(row: &[u32], q: Quant, d: usize, dt: Dtype, k: usize) -> f32 {
    let per = 32 / q.bits as usize;
    let qv = (row[k / per] >> ((k % per) as u32 * q.bits)) & ((1u32 << q.bits) - 1);
    let (s, b) = params(row, q, d, dt, k / q.group as usize);
    dt.load(dt.store(fma(s, qv as f32, b)))
}

/// The D dequantised values of a packed row.
pub fn dequantize_row(row: &[u32], q: Quant, d: usize, dt: Dtype) -> Vec<f32> {
    (0..d).map(|k| dequant_at(row, q, d, dt, k)).collect()
}

/// Per-call constants of a KV attention row.
#[derive(Copy, Clone, Debug)]
pub struct Spec {
    pub d: usize,
    /// Already rounded to the dtype: R(scale).
    pub scale_t: f32,
    pub layout: Layout,
    pub dt: Dtype,
}

/// One query row at position `p`: `k(j)` / `v(j)` give the (dequantised, loaded) key and value
/// rows of position j. Returns f32 outputs to be stored with `spec.dt.store`.
pub fn attention_row<'a>(spec: &Spec, q: &[f32], k: impl Fn(usize) -> &'a [f32], v: impl Fn(usize) -> &'a [f32], p: usize) -> Vec<f32> {
    let Spec { d, dt, .. } = *spec;
    let dot = |j: usize| {
        let kj = k(j);
        dt.load(dt.store(dot_chain(d, |dd| q[dd], |dd| kj[dd])))
    };
    attention_row_from_dots(spec, dot, v, p)
}

/// Flash attention of one query row at position `p` over the cache (docs/FP_CONTRACT_FLASH_KV.md):
/// `flash_attention`'s definition with blocks and segments over key positions `0 ..= p` and key
/// j visible iff it is in V(p); `k(j)` / `v(j)` are read for visible positions only (for a
/// quantised cache, the dequantised rows). Returns f32 outputs to be stored with `spec.dt.store`.
/// Only the segments holding a visible key are run (the sink segments, then the window's):
/// the others are skipped by the definition's step 3, so the bits are the same.
pub fn flash_row<'a>(spec: &Spec, q: &[f32], k: impl Fn(usize) -> &'a [f32], v: impl Fn(usize) -> &'a [f32], p: usize) -> Vec<f32> {
    use crate::flash_attention::SEGMENT;
    let lay = spec.layout;
    let vis = lay.visible(p);
    let nsk = vis.s_vis.div_ceil(SEGMENT);
    let win = if vis.n > vis.s_vis { (vis.w0 / SEGMENT).max(nsk)..p / SEGMENT + 1 } else { 0..0 };
    crate::flash_attention::flash_row_segments(spec.dt, spec.scale_t, true, p + 1, (0..nsk).chain(win), q, k, v, |j| lay.is_visible(p, j))
}

/// [`attention_row`] given each visible key's rounded dot product `R(dot_chain_d(q, k_j))`
/// (e.g. from a matmul, which computes exactly that chain): the rest of the definition.
pub fn attention_row_from_dots<'a>(spec: &Spec, dot: impl Fn(usize) -> f32, v: impl Fn(usize) -> &'a [f32], p: usize) -> Vec<f32> {
    let pr = probabilities_from_dots(spec.dt, spec.scale_t, spec.layout, dot, p);
    (0..spec.d).map(|dd| dot_chain(pr.len(), |l| pr[l].1, |l| v(pr[l].0)[dd])).collect()
}

/// (position, probability) of each visible key of query position `p`, in logical order, from
/// the keys' rounded dot products: the scores R(R(dot * scale) + 0), max, the position-slot
/// tree sum, and R(exp(s - m) / sum).
pub fn probabilities_from_dots(dt: Dtype, scale_t: f32, layout: Layout, dot: impl Fn(usize) -> f32, p: usize) -> Vec<(usize, f32)> {
    let r = |x: f32| dt.load(dt.store(x));
    let vis = layout.visible(p);
    let pos: Vec<usize> = (0..vis.n).map(|l| vis.pos(l)).collect();
    let s: Vec<f32> = pos.iter().map(|&j| r(add(r(mul(dot(j), scale_t)), 0.0))).collect();
    let m = s.iter().fold(f32::NEG_INFINITY, |a, &x| max_combine(a, flush(x)));
    let e: Vec<f32> = s.iter().map(|&x| exp_f32(sub(x, m))).collect();
    let sum = tree(&slotted(&pos, &e), 0.0, add);
    pos.into_iter().zip(e).map(|(j, x)| (j, r(div(x, sum)))).collect()
}

/// `e` placed at tree slots congruent to their positions mod TG, in position order, with +0 in
/// between: a vector whose fixed-tree sum equals the tree over positions `0 ..= p` with +0 at
/// every invisible position (each +0 addition to a non-negative partial is exact). Gaps of
/// whole TG blocks are dropped, which keeps every slot's residue and order.
pub fn slotted(pos: &[usize], e: &[f32]) -> Vec<f32> {
    let mut out: Vec<f32> = vec![];
    let mut shift = 0usize; // multiple of TG subtracted from positions
    for (&j, &x) in pos.iter().zip(e) {
        // first slot index >= out.len() congruent to j mod TG (drop whole empty blocks)
        if j - shift >= out.len() + TG {
            shift += (j - shift - out.len()) / TG * TG;
        }
        let slot = j - shift;
        out.resize(slot, 0.0);
        out.push(x);
    }
    out
}

/// A 16-bit KV store under f32 activations (docs/FP_CONTRACT_KV_DTYPE.md): the stored bits of
/// one f32 key or value element written to a cache of storage dtype `store`, exactly the
/// contract's conversion (`Dtype::store`: round to nearest even, canonical NaN; bf16 by bit
/// manipulation, keeping subnormal inputs). A read widens them exactly (`store.load`).
pub fn store_kv(x: f32, store: Dtype) -> u32 {
    store.store(x)
}

/// The value attention computes with for an f32 element `x` written to a `store` cache: the
/// exactly widened rounded copy `load(store(x))`.
pub fn stored_kv_value(x: f32, store: Dtype) -> f32 {
    store.load(store_kv(x, store))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// The 16-bit KV store's write is the contract's RNE conversion: ties to even, overflow to
    /// inf, canonical NaN, bf16 subnormals kept, f16 subnormal results; widening is exact.
    #[test]
    fn store_kv_rounds_to_nearest_even() {
        // bf16 keeps 8 significand bits: 1 + ulp/2 is a tie (to 1), 1 + 3 ulp/2 rounds to even
        let (one, ulp) = (1.0f32, 2f32.powi(-7));
        assert_eq!(stored_kv_value(one + ulp / 2.0, Dtype::BF16), one);
        assert_eq!(stored_kv_value(one + 3.0 * ulp / 2.0, Dtype::BF16), one + 2.0 * ulp);
        assert_eq!(stored_kv_value(one + ulp / 2.0 + 2f32.powi(-20), Dtype::BF16), one + ulp); // above the tie
        // truncation is not the rule: 1 + 0.75 ulp rounds up
        assert_eq!(stored_kv_value(one + 0.75 * ulp, Dtype::BF16), one + ulp);
        assert_eq!(store_kv(f32::from_bits(0x0000_8001), Dtype::BF16), 0x0001); // a subnormal kept
        assert_eq!(store_kv(f32::MAX, Dtype::BF16), 0x7f80); // overflow: inf
        assert_eq!(store_kv(f32::from_bits(0x7fa0_0001), Dtype::BF16), 0x7fc0); // canonical NaN
        assert_eq!(store_kv(-0.0, Dtype::BF16), 0x8000);
        // f16: 11 bits; 65520 overflows, 2^-25 ties to +0, 3·2^-25 to the subnormal 2^-23
        assert_eq!(stored_kv_value(1.0 + 2f32.powi(-11), Dtype::F16), 1.0);
        assert_eq!(stored_kv_value(1.0 + 3.0 * 2f32.powi(-11), Dtype::F16), 1.0 + 2f32.powi(-9));
        assert_eq!(store_kv(65520.0, Dtype::F16), 0x7c00);
        assert_eq!(store_kv(2f32.powi(-25), Dtype::F16), 0);
        assert_eq!(stored_kv_value(3.0 * 2f32.powi(-25), Dtype::F16), 2f32.powi(-23));
        assert_eq!(store_kv(f32::NAN, Dtype::F16), 0x7e00);
        // widening is exact: every non-NaN bf16 / f16 value survives store(load(.))
        for b in 0..=0xffffu32 {
            for dt in [Dtype::BF16, Dtype::F16] {
                let x = dt.load(b);
                if !x.is_nan() {
                    assert_eq!(store_kv(x, dt), b, "{dt:?} {b:#x}");
                }
            }
        }
    }

    #[test]
    fn visible_set_matches_its_definition() {
        for (s, w) in [(0u32, 0u32), (0, 1), (0, 5), (3, 1), (3, 4), (4, 300), (1, 256), (7, 0)] {
            if w == 0 && s > 0 {
                continue;
            }
            let lay = Layout { sinks: s, window: w, ring: 0 };
            for p in 0..700 {
                let v = lay.visible(p);
                let listed: Vec<usize> = (0..v.n).map(|l| v.pos(l)).collect();
                let want: Vec<usize> = (0..=p).filter(|&j| lay.is_visible(p, j)).collect();
                assert_eq!(listed, want, "S {s} W {w} p {p}");
                if w > 0 {
                    assert!(v.n <= (s + w) as usize);
                }
                if w == 0 || p < (s + w) as usize {
                    assert_eq!(v.n, p + 1, "S {s} W {w} p {p}: everything visible");
                }
            }
        }
    }

    #[test]
    fn slotted_tree_equals_the_full_masked_tree() {
        let mut r = Rng::new(9);
        for (s, w) in [(0u32, 7u32), (4, 300), (3, 513), (300, 40), (0, 0)] {
            let lay = Layout { sinks: s, window: w, ring: 0 };
            for p in [0usize, 5, 255, 256, 299, 300, 511, 1023, 1500, 4097] {
                let v = lay.visible(p);
                let pos: Vec<usize> = (0..v.n).map(|l| v.pos(l)).collect();
                let e: Vec<f32> = pos.iter().map(|_| r.uniform(0.0, 1.0)).collect();
                let mut full = vec![0.0f32; p + 1];
                for (&j, &x) in pos.iter().zip(&e) {
                    full[j] = x;
                }
                let a = tree(&slotted(&pos, &e), 0.0, add);
                let b = tree(&full, 0.0, add);
                assert_eq!(a.to_bits(), b.to_bits(), "S {s} W {w} p {p}");
            }
        }
    }

    /// `flash_row` runs only the sink and window segments: the same bits as the definition over
    /// every segment of positions `0 ..= p`.
    #[test]
    fn flash_row_skips_only_invisible_segments() {
        let mut r = Rng::new(4);
        let d = 8;
        let keys: Vec<Vec<f32>> = (0..1200).map(|_| (0..d).map(|_| r.uniform(-2.0, 2.0)).collect()).collect();
        let vals: Vec<Vec<f32>> = (0..1200).map(|_| (0..d).map(|_| r.uniform(-2.0, 2.0)).collect()).collect();
        let q: Vec<f32> = (0..d).map(|_| r.uniform(-2.0, 2.0)).collect();
        for (s, w) in [(0u32, 0u32), (0, 37), (5, 37), (133, 129), (128, 128), (300, 40), (1, 1)] {
            let layout = Layout { sinks: s, window: w, ring: 0 };
            let spec = Spec { d, scale_t: 0.3, layout, dt: Dtype::BF16 };
            for p in [0usize, 4, 127, 128, 300, 433, 1000, 1199] {
                let all = crate::flash_attention::flash_row_by(spec.dt, spec.scale_t, true, p + 1, &q, |j| &keys[j], |j| &vals[j], |j| layout.is_visible(p, j));
                let got = flash_row(&spec, &q, |j| &keys[j], |j| &vals[j], p);
                assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), all.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "S {s} W {w} p {p}");
            }
        }
    }

    /// The KV row quantiser is `quant::quantize`, bit for bit (same per-group formula).
    #[test]
    fn quantize_row_is_quant_quantize() {
        let mut r = Rng::new(17);
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            for bits in [4u32, 8] {
                for group in [32u32, 64] {
                    let (n, d) = (24, 128);
                    let mut w: Vec<f32> = (0..n * d).map(|_| dt.load(dt.store(r.uniform(-3.0, 3.0)))).collect();
                    // constant groups, signed zeros, subnormals
                    w[..64].fill(0.25);
                    w[128..192].fill(-0.0);
                    w[200] = 0.0;
                    w[201] = -0.0;
                    w[300] = f32::from_bits(1);
                    w[301] = -f32::from_bits(5);
                    for (i, x) in w[4 * 128..4 * 128 + 64].iter_mut().enumerate() {
                        *x = if i % 2 == 0 { 0.0 } else { -0.0 };
                    }
                    let (p, sc, bi) = crate::quant::quantize(&w, n, d, group as usize, bits, dt).unwrap();
                    let q = Quant { bits, group };
                    let (vw, gpr) = (q.value_words(d), d / group as usize);
                    for row in 0..n {
                        let got = quantize_row(&w[row * d..(row + 1) * d], q, dt);
                        assert_eq!(&got[..vw], &p[row * vw..(row + 1) * vw], "{dt:?} {bits} {group} row {row}");
                        for g in 0..gpr {
                            let (s, b) = params(&got, q, d, dt, g);
                            assert_eq!(dt.store(s), sc[row * gpr + g]);
                            assert_eq!(dt.store(b), bi[row * gpr + g]);
                        }
                        let spec = crate::quant::QuantSpec { k: d, group: group as usize, bits, dt };
                        for k in 0..d {
                            assert_eq!(dequant_at(&got, q, d, dt, k).to_bits(), crate::quant::dequant_at(&spec, &p, &sc, &bi, row, k).to_bits());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn non_finite_groups_are_poisoned() {
        let q = Quant { bits: 8, group: 32 };
        for dt in [Dtype::F32, Dtype::BF16] {
            let mut x = vec![0.5f32; 64];
            x[3] = f32::INFINITY;
            let row = quantize_row(&x, q, dt);
            assert!(dequantize_row(&row, q, 64, dt)[..32].iter().all(|v| v.is_nan()));
            assert!(dequantize_row(&row, q, 64, dt)[32..].iter().all(|&v| v == 0.5));
        }
        // the range overflows f32
        let mut x = vec![0.0f32; 32];
        x[0] = f32::MAX;
        x[1] = -f32::MAX;
        assert!(dequantize_row(&quantize_row(&x, q, Dtype::F32), q, 32, Dtype::F32).iter().all(|v| v.is_nan()));
    }
}
