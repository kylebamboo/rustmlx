//! Unit tests of `moe`: the kernel-selection rules.

use super::*;
use crate::Device;
use reference::gguf::GgufFormat;

fn prim(a: &Array) -> Option<Prim> {
    a.pending().map(|(p, _)| p)
}

/// The kernel-selection rules: routing is always the two fused nodes; gate + up of GGUF
/// experts is one fused node exactly for decode rows (T * slots <= GATHER_QMV_MAX_ROWS)
/// with one format, else swiglu over two gathered matmuls (bits: tests/moe_ops.rs,
/// tests/gguf_moe/ops.rs).
#[test]
fn selection_rules() -> Result<()> {
    let (idx, w) = route(&Array::from_slice(&[0.0; 32], &[4, 8], Device::Cpu)?, 2, true, Dtype::F32)?;
    assert_eq!((prim(&idx), prim(&w)), (Some(Prim::RouteTopK { k: 2 }), Some(Prim::RouteWeights { norm: true })));
    let (e, n, k) = (2, 4, 32);
    let q8 = |f: GgufFormat| GgufWeight::from_blocks(&vec![0u8; e * n * f.block_bytes()], f, &[e, n, k], Device::Cpu);
    let (a, b) = (q8(GgufFormat::Q8_0)?, q8(GgufFormat::Q4_0)?);
    for (t, s, same, fused) in [(1, 8, true, true), (4, 8, true, true), (33, 1, true, false), (5, 8, true, false), (1, 8, false, false)] {
        let x = Array::from_slice(&vec![0.0; t * s * k], &[t, s, k], Device::Cpu)?;
        let ix = Array::from_indices(&vec![0; t * s], &[t, s], Device::Cpu)?;
        let y = x.try_gather_gguf_swiglu(&ix, &a, if same { &a } else { &b })?;
        assert_eq!(prim(&y), Some(if fused { Prim::GatherGgufSwiGlu(GgufFormat::Q8_0) } else { Prim::SwiGlu }), "T {t} s {s}");
    }
    Ok(())
}
