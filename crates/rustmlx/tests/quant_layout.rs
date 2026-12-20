#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Q6_K and Q5_K storage layout pin (the Q4_K twin is `q4k_layout.rs`): the results of every consumer of a
//! Q6_K weight (dequantise, the exact-tier matmuls on GPU and CPU, the transposed product, row slicing,
//! row gathers, fused row stacks and the gathered expert matmul) hash to the values recorded before
//! the weights moved from separate QS and header planes to one interleaved array per row
//! (docs/QUANT_LAYOUT.md). The layout changes addresses only, so every hash is unchanged.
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

/// Random blocks of `fmt` with a moderate finite f16 `d` (Q6_K: the last two bytes of the 210; Q5_K: `d` and `dmin`).
fn blocks(fmt: GgufFormat, r: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let bytes = fmt.block_bytes();
    let mut raw = Vec::with_capacity(n_blocks * bytes);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..bytes).map(|_| r.next_u32() as u8).collect();
        let offs: &[usize] = if fmt == GgufFormat::Q6K { &[208] } else { &[0, 2] };
        for &o in offs {
            let e = 1 + r.next_u32() % 17;
            let h = ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16;
            b[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

fn run(d: Device, fmt: GgufFormat, seed: u64) -> Vec<(String, u64)> {
    let mut out = vec![];
    let mut r = Rng::new(seed);
    for (n, k) in [(37usize, 256usize), (40, 768), (9, 1536)] {
        let raw = blocks(fmt, &mut r, n * k / 256);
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
        let raw3 = blocks(fmt, &mut r, e * n * k / 256);
        let w3 = GgufWeight::from_blocks(&raw3, fmt, &[e, n, k], d).unwrap();
        let x3 = Array::from_slice(&xv[..4 * 2 * k], &[4, 2, k], d).unwrap();
        let ix = Array::from_indices(&[0u32, 2, 1, 1, 2, 0, 0, 1], &[4, 2], d).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fnv(&mut h, &x3.try_gather_gguf_matmul(&ix, &w3).unwrap().to_bits().unwrap());
        out.push((format!("{d:?} gather n{n} k{k}"), h));
    }
    out
}

const GOLDEN_Q5K: &[(&str, u64)] = &[
    ("Gpu n37 k256 F32", 0x7b9648ed9f272c1f),
    ("Gpu n37 k256 BF16", 0xa1d66a44af314427),
    ("Gpu n37 k256 F16", 0xe24bbe8a0dd792c7),
    ("Gpu gather n37 k256", 0xa83199a71fa79c4e),
    ("Gpu n40 k768 F32", 0x15380fecbdb731e0),
    ("Gpu n40 k768 BF16", 0xa684b49052f42965),
    ("Gpu n40 k768 F16", 0x1261fbebbf9aa13f),
    ("Gpu gather n40 k768", 0x09f42f05f54dbca0),
    ("Gpu n9 k1536 F32", 0x0c2ab7c23595af94),
    ("Gpu n9 k1536 BF16", 0x581e2dee1cb72e96),
    ("Gpu n9 k1536 F16", 0x609d94685fc524eb),
    ("Gpu gather n9 k1536", 0xdff3f2983b2c1e23),
    ("Cpu n37 k256 F32", 0x7b9648ed9f272c1f),
    ("Cpu n37 k256 BF16", 0xa1d66a44af314427),
    ("Cpu n37 k256 F16", 0xe24bbe8a0dd792c7),
    ("Cpu gather n37 k256", 0xa83199a71fa79c4e),
    ("Cpu n40 k768 F32", 0x15380fecbdb731e0),
    ("Cpu n40 k768 BF16", 0xa684b49052f42965),
    ("Cpu n40 k768 F16", 0x1261fbebbf9aa13f),
    ("Cpu gather n40 k768", 0x09f42f05f54dbca0),
    ("Cpu n9 k1536 F32", 0x0c2ab7c23595af94),
    ("Cpu n9 k1536 BF16", 0x581e2dee1cb72e96),
    ("Cpu n9 k1536 F16", 0x609d94685fc524eb),
    ("Cpu gather n9 k1536", 0xdff3f2983b2c1e23),
];

const GOLDEN_Q6K: &[(&str, u64)] = &[
    ("Gpu n37 k256 F32", 0x87b7ad434d6db63f),
    ("Gpu n37 k256 BF16", 0x77438bb4012573f6),
    ("Gpu n37 k256 F16", 0x712e64f419d1a7b0),
    ("Gpu gather n37 k256", 0xcc9e6922de84c7fc),
    ("Gpu n40 k768 F32", 0x8aae0bb8111caed4),
    ("Gpu n40 k768 BF16", 0xdb7ebbd0bde1d686),
    ("Gpu n40 k768 F16", 0xde021f96c5d42af7),
    ("Gpu gather n40 k768", 0x2065778745c4fd9a),
    ("Gpu n9 k1536 F32", 0xfe78e1ca5278970d),
    ("Gpu n9 k1536 BF16", 0x491d6aef570dde0d),
    ("Gpu n9 k1536 F16", 0x82ac37a6831dea3e),
    ("Gpu gather n9 k1536", 0x727f14421c9cd304),
    ("Cpu n37 k256 F32", 0x87b7ad434d6db63f),
    ("Cpu n37 k256 BF16", 0x77438bb4012573f6),
    ("Cpu n37 k256 F16", 0x712e64f419d1a7b0),
    ("Cpu gather n37 k256", 0xcc9e6922de84c7fc),
    ("Cpu n40 k768 F32", 0x8aae0bb8111caed4),
    ("Cpu n40 k768 BF16", 0xdb7ebbd0bde1d686),
    ("Cpu n40 k768 F16", 0xde021f96c5d42af7),
    ("Cpu gather n40 k768", 0x2065778745c4fd9a),
    ("Cpu n9 k1536 F32", 0xfe78e1ca5278970d),
    ("Cpu n9 k1536 BF16", 0x491d6aef570dde0d),
    ("Cpu n9 k1536 F16", 0x82ac37a6831dea3e),
    ("Cpu gather n9 k1536", 0x727f14421c9cd304),
];

fn check(fmt: GgufFormat, seed: u64, golden: &[(&str, u64)]) {
    let mut got = run(Device::Gpu, fmt, seed);
    got.extend(run(Device::Cpu, fmt, seed));
    if std::env::var_os("QL_RECORD").is_some() {
        for (n, h) in &got {
            println!("    (\"{n}\", {h:#018x}),");
        }
    }
    assert_eq!(got.len(), golden.len());
    for ((name, h), (gn, gh)) in got.iter().zip(golden) {
        assert_eq!(name, gn);
        assert_eq!(h, gh, "{name}: {fmt:?} consumer output changed");
    }
}

#[test]
fn q6k_consumers_hash_as_before_the_layout_change() {
    check(GgufFormat::Q6K, 0x6b6c, GOLDEN_Q6K);
}

#[test]
fn q5k_consumers_hash_as_before_the_layout_change() {
    check(GgufFormat::Q5K, 0x5b5c, GOLDEN_Q5K);
}
