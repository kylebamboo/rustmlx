#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Q4_K storage layout pin: the results of every consumer of a Q4_K weight (dequantise, the
//! exact-tier matmuls on GPU and CPU, the transposed product, row slicing, row gathers, fused
//! row stacks and the gathered expert matmul) hash to the values recorded before the weights
//! moved from separate QS and header planes to one interleaved array per row (docs/PERFORMANCE.md
//! "Q4_K interleaved layout"). The layout changes addresses only, so every hash is unchanged.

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

/// Random Q4_K blocks with moderate finite f16 `d` / `dmin`.
fn blocks(r: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * 144);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..144).map(|_| r.next_u32() as u8).collect();
        for o in [0usize, 2] {
            let e = 1 + r.next_u32() % 17;
            let h = ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16;
            b[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

fn run(d: Device) -> Vec<(String, u64)> {
    let mut out = vec![];
    let mut r = Rng::new(0x4b4c);
    for (n, k) in [(37usize, 256usize), (40, 768), (9, 1536)] {
        let raw = blocks(&mut r, n * k / 256);
        let w = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[n, k], d).unwrap();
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
        let raw3 = blocks(&mut r, e * n * k / 256);
        let w3 = GgufWeight::from_blocks(&raw3, GgufFormat::Q4K, &[e, n, k], d).unwrap();
        let x3 = Array::from_slice(&xv[..4 * 2 * k], &[4, 2, k], d).unwrap();
        let ix = Array::from_indices(&[0u32, 2, 1, 1, 2, 0, 0, 1], &[4, 2], d).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fnv(&mut h, &x3.try_gather_gguf_matmul(&ix, &w3).unwrap().to_bits().unwrap());
        out.push((format!("{d:?} gather n{n} k{k}"), h));
    }
    out
}

const GOLDEN: &[(&str, u64)] = &[
    ("Gpu n37 k256 F32", 0x1a5c39549cb5dd21),
    ("Gpu n37 k256 BF16", 0xf04c387585512561),
    ("Gpu n37 k256 F16", 0xb2b0638b4febbaaa),
    ("Gpu gather n37 k256", 0x6f30276e2a2ff1a3),
    ("Gpu n40 k768 F32", 0x29bf2ce7402e27cf),
    ("Gpu n40 k768 BF16", 0x672e22392f8bff70),
    ("Gpu n40 k768 F16", 0xaad769d5ba7241d2),
    ("Gpu gather n40 k768", 0x2e3616dd8c1fb7a2),
    ("Gpu n9 k1536 F32", 0x56e32ba3d3471604),
    ("Gpu n9 k1536 BF16", 0x87c607976e078ee5),
    ("Gpu n9 k1536 F16", 0x542fe1127577ae59),
    ("Gpu gather n9 k1536", 0x457022cb2fe3b5d6),
    ("Cpu n37 k256 F32", 0x1a5c39549cb5dd21),
    ("Cpu n37 k256 BF16", 0xf04c387585512561),
    ("Cpu n37 k256 F16", 0xb2b0638b4febbaaa),
    ("Cpu gather n37 k256", 0x6f30276e2a2ff1a3),
    ("Cpu n40 k768 F32", 0x29bf2ce7402e27cf),
    ("Cpu n40 k768 BF16", 0x672e22392f8bff70),
    ("Cpu n40 k768 F16", 0xaad769d5ba7241d2),
    ("Cpu gather n40 k768", 0x2e3616dd8c1fb7a2),
    ("Cpu n9 k1536 F32", 0x56e32ba3d3471604),
    ("Cpu n9 k1536 BF16", 0x87c607976e078ee5),
    ("Cpu n9 k1536 F16", 0x542fe1127577ae59),
    ("Cpu gather n9 k1536", 0x457022cb2fe3b5d6),
];

#[test]
fn q4k_consumers_hash_as_before_the_layout_change() {
    let mut got = run(Device::Gpu);
    got.extend(run(Device::Cpu));
    assert_eq!(got.len(), GOLDEN.len());
    for ((name, h), (gn, gh)) in got.iter().zip(GOLDEN) {
        assert_eq!(name, gn);
        assert_eq!(h, gh, "{name}: Q4_K consumer output changed");
    }
}

/// An interleaved weight has no meta plane: after every constructor (load, row slice, row gather, device move,
/// clone) `planes()` returns one array twice (same shape and offset), so the two kernel bindings cannot diverge.
#[test]
fn interleaved_weight_binds_one_array_as_qs_and_meta() {
    let mut r = Rng::new(0x71);
    let (n, k) = (12usize, 512usize);
    let w = GgufWeight::from_blocks(&blocks(&mut r, n * k / 256), GgufFormat::Q4K, &[n, k], Device::Gpu).unwrap();
    assert_eq!(w.planes().0.shape(), &[n, GgufFormat::Q4K.qs_per_row(k)]);
    let idx = Array::from_indices(&[3, 3, 0], &[3], Device::Gpu).unwrap();
    let parts = [w.clone(), w.try_slice_rows(2, 9).unwrap(), w.try_slice_rows(2, 9).unwrap().try_slice_rows(1, 4).unwrap(), w.try_take_rows(&idx).unwrap(), w.on(Device::Cpu), w.on(Device::Cpu).on(Device::Gpu)];
    for (i, p) in parts.iter().enumerate() {
        let (qs, meta) = p.planes();
        assert_eq!((qs.shape(), qs.offset(), qs.dtype()), (meta.shape(), meta.offset(), meta.dtype()), "part {i}");
        assert_eq!(qs.to_bits().unwrap(), meta.to_bits().unwrap(), "part {i}");
        assert_eq!(p.distinct_planes().len(), 1);
    }
    // a planar format keeps two planes
    let q6 = GgufWeight::from_blocks(&[0u8; 34], GgufFormat::Q8_0, &[1, 32], Device::Gpu).unwrap();
    assert_eq!(q6.distinct_planes().len(), 2);
}
