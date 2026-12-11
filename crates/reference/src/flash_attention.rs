//! Opt-in flash attention: the spec of `flash_attention.metal` (docs/FP_CONTRACT.md, "Flash
//! attention (opt-in)"). A different numerical definition from [`crate::attention`]: an online
//! softmax over fixed key blocks of [`BLOCK`] keys, grouped into segments of [`SEGMENT`] keys whose
//! partials are merged in ascending order. Per query row:
//!   s_j = R(R(dot_chain_d(q, k_j)) * scale_t) (+ R(. + 0) when masked) for a visible key, else -inf
//!   segment (m, l, o) from (-inf, +0, +0); per block, ascending:
//!     m_b = max_j s_j; skip the block if m_b = -inf
//!     m' = max(m, m_b); a = exp(m - m'); p_j = exp(s_j - m')
//!     l = fma(l, a, butterfly_sum(p)); o_d = chain over visible j of fma(p_j, v_jd, o_d * a); m = m'
//!   combine (M, L, O) from (-inf, +0, +0); per segment, ascending, skipping m = -inf:
//!     M' = max(M, m); a = exp(M - M'); c = exp(m - M'); L = fma(L, a, l * c); O_d = fma(O_d, a, o_d * c)
//!   y_d = O_d / L (stored once by the caller)

use crate::attention::AttnSpec;
use crate::fp::flush;
use crate::linalg::dot_chain;
use crate::math::exp_f32;
use crate::ops::{add, div, fma, mul, sub};
use crate::reduce::max_combine;

/// Keys per block (one simdgroup lane per key).
pub const BLOCK: usize = 32;
/// Keys per segment: the unit whose partials are merged (a multiple of [`BLOCK`]).
pub const SEGMENT: usize = 128;

/// The 32-lane xor butterfly (offsets 16, 8, 4, 2, 1) of `rx_simd_*`; lane 0's value.
fn butterfly(mut v: [f32; BLOCK], combine: impl Fn(f32, f32) -> f32) -> f32 {
    for off in [16, 8, 4, 2, 1] {
        let prev = v;
        for (l, x) in v.iter_mut().enumerate() {
            *x = combine(prev[l], prev[l ^ off]);
        }
    }
    v[0]
}

/// A partial (m, l, o) of the online softmax.
#[derive(Clone, Debug)]
pub struct Partial {
    pub m: f32,
    pub l: f32,
    pub o: Vec<f32>,
}

impl Partial {
    pub fn empty(d: usize) -> Partial {
        Partial { m: f32::NEG_INFINITY, l: 0.0, o: vec![0.0; d] }
    }
}

/// Scores of query row `i` against all keys: the visible-key rounding sequence of default
/// attention, flushed; masked keys are -inf (excluded, never computed).
pub fn scores(spec: &AttnSpec, q: &[f32], k: &[f32], i: usize) -> Vec<f32> {
    let AttnSpec { tk, d, scale_t, mask, dt } = *spec;
    let r = |x: f32| dt.load(dt.store(x));
    (0..tk)
        .map(|j| match mask.visible(i, j) {
            Some(false) => f32::NEG_INFINITY,
            vis => {
                let s = r(mul(r(dot_chain(d, |dd| q[dd], |dd| k[j * d + dd])), scale_t));
                flush(if vis.is_some() { r(add(s, 0.0)) } else { s })
            }
        })
        .collect()
}

/// The partial of segment `seg` (keys `seg * SEGMENT ..`), from the row's scores and `v` [tk, d].
/// `visible(j)`: key j is visible to the row (its chain steps of step 2.8 run only for those).
pub fn segment_partial(s: &[f32], v: &[f32], d: usize, seg: usize, visible: impl Fn(usize) -> bool) -> Partial {
    let tk = s.len();
    let mut st = Partial::empty(d);
    let first = seg * (SEGMENT / BLOCK);
    for blk in first..first + SEGMENT / BLOCK {
        let j0 = blk * BLOCK;
        if j0 >= tk {
            break;
        }
        let j1 = (j0 + BLOCK).min(tk);
        let lane = |t: usize, pad: f32, f: &dyn Fn(f32) -> f32| if j0 + t < tk { f(s[j0 + t]) } else { pad };
        let mb = butterfly(std::array::from_fn(|t| lane(t, f32::NEG_INFINITY, &|x| x)), max_combine);
        if mb == f32::NEG_INFINITY {
            continue;
        }
        let m_new = max_combine(st.m, mb);
        let alpha = exp_f32(sub(st.m, m_new));
        let p: [f32; BLOCK] = std::array::from_fn(|t| lane(t, 0.0, &|x| exp_f32(sub(x, m_new))));
        st.l = fma(st.l, alpha, butterfly(p, add));
        for (dd, o) in st.o.iter_mut().enumerate() {
            let mut c = mul(*o, alpha);
            for j in (j0..j1).filter(|&j| visible(j)) {
                c = fma(p[j - j0], v[j * d + dd], c);
            }
            *o = c;
        }
        st.m = m_new;
    }
    st
}

/// Step 3 of the definition: merge partial `p` into the running state `st` (segments in
/// ascending order). A partial with m = -inf contributes nothing.
pub fn merge(st: &mut Partial, p: &Partial) {
    if p.m == f32::NEG_INFINITY {
        return;
    }
    let m_new = max_combine(st.m, p.m);
    let a = exp_f32(sub(st.m, m_new));
    let c = exp_f32(sub(p.m, m_new));
    st.l = fma(st.l, a, mul(p.l, c));
    for (o, &x) in st.o.iter_mut().zip(&p.o) {
        *o = fma(*o, a, mul(x, c));
    }
    st.m = m_new;
}

/// Query row `i`. `k`, `v` are row-major [tk, d] (already loaded). Returns f32 outputs to be
/// stored with `spec.dt.store`.
pub fn flash_attention_row(spec: &AttnSpec, q: &[f32], k: &[f32], v: &[f32], i: usize) -> Vec<f32> {
    let s = scores(spec, q, k, i);
    let mut st = Partial::empty(spec.d);
    for seg in 0..spec.tk.div_ceil(SEGMENT) {
        merge(&mut st, &segment_partial(&s, v, spec.d, seg, |j| spec.mask.visible(i, j) != Some(false)));
    }
    st.o.iter().map(|&o| div(o, st.l)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{Mask, attention_row};
    use crate::dtype::Dtype;

    fn spec(tk: usize, d: usize, mask: Mask) -> AttnSpec {
        AttnSpec { tk, d, scale_t: 0.5, mask, dt: Dtype::F32 }
    }

    #[test]
    fn close_to_exact_attention_and_nan_when_fully_masked() {
        let (tk, d) = (300, 8);
        let q: Vec<f32> = (0..d).map(|x| (x as f32 * 0.37).sin()).collect();
        let k: Vec<f32> = (0..tk * d).map(|x| (x as f32 * 0.11).cos()).collect();
        let v: Vec<f32> = (0..tk * d).map(|x| (x as f32 * 0.07).sin()).collect();
        let sp = spec(tk, d, Mask::None);
        let (a, b) = (flash_attention_row(&sp, &q, &k, &v, 0), attention_row(&sp, &q, &k, &v, 0));
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() <= 1e-5 * y.abs().max(1e-3), "{x} vs {y}");
        }
        // window 1 at offset 0, query 0 sees key 0 only: one key, output = v_0 (up to rounding of 1 * v / 1)
        let one = flash_attention_row(&spec(tk, d, Mask::Causal { offset: 0, window: 1 }), &q, &k, &v, 0);
        assert_eq!(one, v[..d].to_vec());
        // Tk = 0: no contributing block, 0 / 0
        assert!(flash_attention_row(&spec(0, d, Mask::None), &q, &k, &v, 0).iter().all(|x| x.is_nan()));
    }
}
