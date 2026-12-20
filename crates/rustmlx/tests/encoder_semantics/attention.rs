//! `AttnMask::BidirectionalWindow` through the opt-in flash attentions: every schedule must
//! either refuse the mask on both devices or give bit-identical results (Tier T2). The
//! flash kernels only implement the causal window, so the mask is refused there.

use crate::host::det_f32;
use rustmlx::{Array, AttnMask, Device, Dtype, Result};

type Attn = fn(&Array, &Array, &Array, f32, AttnMask) -> Result<Array>;

#[test]
fn flash_attentions_refuse_or_match_bidirectional_window() {
    let cases: [(&str, Attn); 2] = [("flash", Array::try_flash_attention), ("fast flash", Array::try_fast_flash_attention)];
    for (name, f) in cases {
        for &dt in &[Dtype::F32, Dtype::F16, Dtype::BF16] {
            // decode (Tq <= 4) and prefill schedules, D in the T1 set
            for &(tq, tk, d) in &[(2usize, 600usize, 64usize), (24, 24, 64), (40, 40, 128)] {
                let (b, h, hkv) = (1, 4, 2);
                let mask = AttnMask::BidirectionalWindow { half_window: 3 };
                let run = |dev: Device| {
                    let mk = |n: usize, seed: u64, s: &[usize]| Array::from_slice(&det_f32(n, seed, 0.5), s, dev).unwrap().try_astype(dt).unwrap();
                    let q = mk(b * h * tq * d, 1, &[b, h, tq, d]);
                    let k = mk(b * hkv * tk * d, 2, &[b, hkv, tk, d]);
                    let v = mk(b * hkv * tk * d, 3, &[b, hkv, tk, d]);
                    f(&q, &k, &v, 1.0 / (d as f32).sqrt(), mask).and_then(|o| o.to_bits())
                };
                let ctx = format!("{name} {dt:?} tq={tq} tk={tk} d={d}");
                match (run(Device::Gpu), run(Device::Cpu)) {
                    (Err(_), Err(_)) => {}
                    (Ok(g), Ok(c)) => assert_eq!(g, c, "{ctx}: GPU != CPU"),
                    (g, c) => panic!("{ctx}: GPU ok = {}, CPU ok = {}", g.is_ok(), c.is_ok()),
                }
            }
        }
    }
}
