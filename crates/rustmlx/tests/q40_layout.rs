#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Q4_0 storage layout pin (the K-quant twins are `q4k_layout.rs` and `quant_layout.rs`): the results of every
//! consumer of a Q4_0 weight (dequantise, the exact-tier matmuls on GPU and CPU, the transposed product, row
//! slicing, row gathers, fused row stacks and the gathered expert matmul) hash to the values recorded on the
//! planar layout before the weights moved to the pair-interleaved row (docs/QUANT_LAYOUT.md). The layout changes
//! addresses only, so every hash is unchanged. K covers odd and even block counts (3, 2, 7, 32 blocks per row).
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::nn::Linear;
use rustmlx::{Array, Device, GgufFormat, GgufWeight};

fn fnv(h: &mut u64, bits: &[u32]) {
    for &b in bits {
        for byte in b.to_le_bytes() {
            *h ^= u64::from(byte);
            *h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
}

/// Random Q4_0 blocks (18 bytes) with a moderate finite f16 `d` (the first two bytes).
fn blocks(fmt: GgufFormat, r: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * fmt.block_bytes());
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| r.next_u32() as u8).collect();
        let e = 1 + r.next_u32() % 17;
        let h = ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16;
        b[0..2].copy_from_slice(&h.to_le_bytes());
        raw.extend(b);
    }
    raw
}

fn run(d: Device, fmt: GgufFormat, seed: u64) -> Vec<(String, u64)> {
    let mut out = vec![];
    let mut r = Rng::new(seed);
    for (n, k) in [(37usize, 96usize), (40, 64), (9, 224), (12, 1024)] {
        let raw = blocks(fmt, &mut r, n * k / 32);
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], d).unwrap();
        let xv: Vec<f32> = (0..70 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let gv: Vec<f32> = (0..5 * n).map(|_| r.uniform(-1.0, 1.0)).collect();
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            fnv(&mut h, &w.try_dequantize(dt).unwrap().to_bits().unwrap());
            let sl = w.try_slice_rows(3, n - 2).unwrap();
            fnv(&mut h, &sl.try_dequantize(dt).unwrap().to_bits().unwrap());
            let idx = Array::from_indices(&[n as u32 - 1, 0, 5, 5, 2], &[5], d).unwrap();
            let tk = w.try_take_rows(&idx).unwrap();
            fnv(&mut h, &tk.try_dequantize(dt).unwrap().to_bits().unwrap());
            for m in [1usize, 2, 5, 33, 70] {
                let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
                for wt in [&w, &sl, &tk] {
                    fnv(&mut h, &x.try_gguf_matmul(wt).unwrap().to_bits().unwrap());
                }
            }
            let x = Array::from_slice(&xv[..3 * k], &[3, k], d).unwrap().astype(dt);
            let fused = Linear::fuse(&[&Linear::Gguf { w: w.clone(), bias: None }, &Linear::Gguf { w: tk.clone(), bias: None }]).unwrap().unwrap();
            fnv(&mut h, &fused.forward(&x).unwrap().to_bits().unwrap());
            // the transposed product through the autodiff of the matmul: dx = g @ W
            let g = Array::from_slice(&gv[..5 * n], &[5, n], d).unwrap().astype(dt);
            let wc = w.clone();
            let xs = Array::from_slice(&xv[..5 * k], &[5, k], d).unwrap().astype(dt);
            let (_, dx) = rustmlx::grad::vjp(move |p| Ok(vec![p[0].try_gguf_matmul(&wc)?]), &[xs], &[g]).unwrap();
            fnv(&mut h, &dx[0].to_bits().unwrap());
            out.push((format!("{d:?} n{n} k{k} {dt:?}"), h));
        }
        // gathered experts: [E, N, K] over 3 experts
        let e = 3usize;
        let raw3 = blocks(fmt, &mut r, e * n * k / 32);
        let w3 = GgufWeight::from_blocks(&raw3, fmt, &[e, n, k], d).unwrap();
        let x3 = Array::from_slice(&xv[..4 * 2 * k], &[4, 2, k], d).unwrap();
        let ix = Array::from_indices(&[0u32, 2, 1, 1, 2, 0, 0, 1], &[4, 2], d).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fnv(&mut h, &x3.try_gather_gguf_matmul(&ix, &w3).unwrap().to_bits().unwrap());
        out.push((format!("{d:?} gather n{n} k{k}"), h));
    }
    out
}

const GOLDEN_Q40: &[(&str, u64)] = &[
    ("Gpu n37 k96 F32", 0xc12588d626d48670),
    ("Gpu n37 k96 BF16", 0x9a3a0f5822117473),
    ("Gpu n37 k96 F16", 0x0be924ecede925ea),
    ("Gpu gather n37 k96", 0x309f13deffed63ce),
    ("Gpu n40 k64 F32", 0x0b4866c63e410fda),
    ("Gpu n40 k64 BF16", 0xf6bb20a1983e440f),
    ("Gpu n40 k64 F16", 0xd80d7f25f54a2aa4),
    ("Gpu gather n40 k64", 0x963d46e14aa1df5a),
    ("Gpu n9 k224 F32", 0x4e719b1fd011183e),
    ("Gpu n9 k224 BF16", 0xe2b9e20be499b4a2),
    ("Gpu n9 k224 F16", 0xbc0cfd90cf4eeaa1),
    ("Gpu gather n9 k224", 0x9ddf9e8876be4f38),
    ("Gpu n12 k1024 F32", 0xfc9271b58ba13ad4),
    ("Gpu n12 k1024 BF16", 0x4d16f23de065e33b),
    ("Gpu n12 k1024 F16", 0x91025b843db6e6b0),
    ("Gpu gather n12 k1024", 0x83f089ef5bac3c8a),
    ("Cpu n37 k96 F32", 0xc12588d626d48670),
    ("Cpu n37 k96 BF16", 0x9a3a0f5822117473),
    ("Cpu n37 k96 F16", 0x0be924ecede925ea),
    ("Cpu gather n37 k96", 0x309f13deffed63ce),
    ("Cpu n40 k64 F32", 0x0b4866c63e410fda),
    ("Cpu n40 k64 BF16", 0xf6bb20a1983e440f),
    ("Cpu n40 k64 F16", 0xd80d7f25f54a2aa4),
    ("Cpu gather n40 k64", 0x963d46e14aa1df5a),
    ("Cpu n9 k224 F32", 0x4e719b1fd011183e),
    ("Cpu n9 k224 BF16", 0xe2b9e20be499b4a2),
    ("Cpu n9 k224 F16", 0xbc0cfd90cf4eeaa1),
    ("Cpu gather n9 k224", 0x9ddf9e8876be4f38),
    ("Cpu n12 k1024 F32", 0xfc9271b58ba13ad4),
    ("Cpu n12 k1024 BF16", 0x4d16f23de065e33b),
    ("Cpu n12 k1024 F16", 0x91025b843db6e6b0),
    ("Cpu gather n12 k1024", 0x83f089ef5bac3c8a),
];

#[test]
fn q4_0_consumers_hash_as_before_the_layout_change() {
    let fmt = GgufFormat::Q4_0;
    let mut got = run(Device::Gpu, fmt, 0x4040);
    got.extend(run(Device::Cpu, fmt, 0x4040));
    if std::env::var_os("QL_RECORD").is_some() {
        for (n, h) in &got {
            println!("    (\"{n}\", {h:#018x}),");
        }
    }
    assert_eq!(got.len(), GOLDEN_Q40.len());
    for ((name, h), (gn, gh)) in got.iter().zip(GOLDEN_Q40) {
        assert_eq!(name, gn);
        assert_eq!(h, gh, "{name}: {fmt:?} consumer output changed");
    }
}
