use super::*;
use crate::decoder::decode;

// ---- real GGUF files (ignored; paths from env vars) -----------------------------------------
//
// RUSTMLX_GGUF       a GGUF file with Q8_0 tensors (e.g. Qwen3-Embedding-0.6B-Q8_0.gguf)
// RUSTMLX_GGUF_Q4K   a GGUF file with Q4_K tensors (e.g. the reference quantiser's `--allow-requantize
//                    <q8_0 file> <out> Q4_K_M`)
//                    Q4_K_M files also hold the Q6_K tensors (token_embd, attn_v, some ffn_down)
// RUSTMLX_GGUF_F32 / RUSTMLX_GGUF_Q4K_F32 (optional): the same files converted to F32 by
//                    the reference quantiser's `--allow-requantize <file> <out> F32`, i.e. dequantised by
//                    the GGUF reference's own `dequantize_row_*`; then the agreement is measured.
//
// cargo test --release -p rustmlx --test gguf_quant -- --ignored --nocapture

/// Minimal test-only GGUF reader: tensor name -> (ggml type, ne, absolute data offset).
/// Parses just the header (GGUF v2/v3); not a loader.
mod mini_gguf {
    use std::collections::HashMap;
    use std::io::{Read, Seek, SeekFrom};

    pub struct Info {
        pub ty: u32,
        pub ne: Vec<u64>,
        pub offset: u64,
    }

    struct R<F: Read>(F, u64);
    impl<F: Read> R<F> {
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            let mut b = vec![0u8; n];
            self.0.read_exact(&mut b).unwrap();
            self.1 += n as u64;
            b
        }
        fn u32(&mut self) -> u32 {
            u32::from_le_bytes(self.bytes(4).try_into().unwrap())
        }
        fn u64(&mut self) -> u64 {
            u64::from_le_bytes(self.bytes(8).try_into().unwrap())
        }
        fn string(&mut self) -> String {
            let n = self.u64() as usize;
            String::from_utf8(self.bytes(n)).unwrap()
        }
        /// Skip one value of `ty`, returning it if it is a u32 (for general.alignment).
        fn value(&mut self, ty: u32) -> Option<u32> {
            match ty {
                0 | 1 | 7 => drop(self.bytes(1)),
                2 | 3 => drop(self.bytes(2)),
                4 | 5 => return Some(self.u32()),
                6 => drop(self.bytes(4)),
                10..=12 => drop(self.bytes(8)),
                8 => drop(self.string()),
                9 => {
                    let (et, n) = (self.u32(), self.u64());
                    for _ in 0..n {
                        self.value(et);
                    }
                }
                t => panic!("GGUF value type {t}"),
            }
            None
        }
    }

    pub fn read(path: &str) -> HashMap<String, Info> {
        let f = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let mut r = R(f, 0);
        assert_eq!(r.bytes(4), b"GGUF");
        let version = r.u32();
        assert!(version >= 2, "GGUF v{version}");
        let (nt, nkv) = (r.u64(), r.u64());
        let mut align = 32u64;
        for _ in 0..nkv {
            let key = r.string();
            let ty = r.u32();
            let v = r.value(ty);
            if key == "general.alignment" {
                align = v.unwrap() as u64;
            }
        }
        let mut infos = vec![];
        for _ in 0..nt {
            let name = r.string();
            let nd = r.u32();
            let ne: Vec<u64> = (0..nd).map(|_| r.u64()).collect();
            let (ty, off) = (r.u32(), r.u64());
            infos.push((name, Info { ty, ne, offset: off }));
        }
        let data = r.1.div_ceil(align) * align;
        infos.into_iter().map(|(n, mut i)| (n, { i.offset += data; i })).collect()
    }

    pub fn tensor_bytes(path: &str, off: u64, len: usize) -> Vec<u8> {
        let mut f = std::fs::File::open(path).unwrap();
        f.seek(SeekFrom::Start(off)).unwrap();
        let mut b = vec![0u8; len];
        f.read_exact(&mut b).unwrap();
        b
    }
}

/// Checks every 2-D tensor of the formats `fmts` in the GGUF file `path`: GPU dequant finite
/// and == the independent decoder, and (with `f32_path`, the GGUF reference's F32 copy of the same
/// file) the number of weights that differ from the GGUF reference's `dequantize_row_*`. The tensors
/// of the first and last layers and `output` also run on the CPU stream and through the decode
/// matvec and a tiled prefill (== the contract's unfused segmented graph, bit for bit). Returns
/// (format, tensors, weights, weights differing from the GGUF reference) per format present.
fn real_file(path: &str, f32_path: Option<&str>, fmts: &[GgufFormat]) -> Vec<(GgufFormat, usize, usize, usize)> {
    let reference = f32_path.map(|p| (mini_gguf::read(p), p));
    let infos = mini_gguf::read(path);
    let last = infos.keys().filter_map(|n| n.strip_prefix("blk.")?.split('.').next()?.parse::<usize>().ok()).max().unwrap_or(0);
    let mut r = Rng::new(77);
    let mut report = vec![];
    for &fmt in fmts {
        let mut names: Vec<&String> = infos.iter().filter(|(_, i)| i.ty == fmt.ggml_type() && i.ne.len() == 2).map(|(n, _)| n).collect();
        if names.is_empty() {
            continue;
        }
        names.sort();
        let (mut weights, mut ref_diff) = (0usize, 0usize);
        for name in &names {
            let i = &infos[*name];
            let (k, n) = (i.ne[0] as usize, i.ne[1] as usize);
            let raw = mini_gguf::tensor_bytes(path, i.offset, n * k / fmt.block_elems() * fmt.block_bytes());
            let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
            let full = name.starts_with("blk.0.") || name.starts_with(&format!("blk.{last}.")) || name.starts_with("output");
            let deq = if full { on_both(|d| w.on(d).dequantize(Dtype::F32)) } else { w.dequantize(Dtype::F32).to_bits().unwrap() };
            assert!(deq.iter().all(|&b| f32::from_bits(b).is_finite()), "{name}: non-finite weight");
            assert!(deq == decode(fmt, &raw, k, Dtype::F32), "{name}: != independent decoder");
            if let Some((ref_infos, ref_path)) = &reference {
                let ri = &ref_infos[*name];
                assert_eq!(ri.ty, 0, "{name}: reference file tensor is not F32");
                let b = mini_gguf::tensor_bytes(ref_path, ri.offset, n * k * 4);
                ref_diff += b.chunks(4).zip(&deq).filter(|(c, d)| u32::from_le_bytes((*c).try_into().unwrap()) != **d).count();
            }
            weights += n * k;
            if !full {
                continue;
            }
            // decode matvec and a tiled prefill == the contract's unfused graph, bit for bit
            for m in [1usize, 4, 17] {
                let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-1.0, 1.0)).collect();
                for dt in [Dtype::F32, Dtype::BF16] {
                    let fused = on_both(|d| Array::from_slice(&x, &[m, k], d).unwrap().astype(dt).gguf_matmul(&w.on(d)));
                    let xa = Array::from_slice(&x, &[m, k], Device::Gpu).unwrap().astype(dt);
                    let unfused = qmm::unfused(&xa, &w.dequantize(Dtype::F32), dt).to_bits().unwrap();
                    assert_eq!(fused, unfused, "{name} m={m} {dt:?}");
                }
            }
        }
        eprintln!("{path}: {fmt:?}: {} tensors, {weights} weights: finite, == independent decoder, layers 0/{last}/output also CPU stream and matvec/matmul == unfused", names.len());
        if reference.is_some() {
            eprintln!("{path}: {fmt:?}: GGUF reference dequantize_row_* (F32 copy) differs in {ref_diff} of {weights} weights");
        }
        report.push((fmt, names.len(), weights, ref_diff));
    }
    report
}

fn real(fmt: GgufFormat, var: &str, f32_var: &str) {
    let Ok(path) = std::env::var(var) else {
        eprintln!("{var} not set: skipped");
        return;
    };
    let f32_path = std::env::var(f32_var).ok();
    let report = real_file(&path, f32_path.as_deref(), &[fmt]);
    assert!(!report.is_empty(), "no {fmt:?} tensors in {path}");
    assert!(report.iter().all(|r| r.3 == 0), "f32 dequant is expected to agree with the GGUF reference bit for bit");
}

#[test]
#[ignore = "needs RUSTMLX_GGUF (a Q8_0 GGUF file)"]
fn real_q8_0_tensors() {
    real(GgufFormat::Q8_0, "RUSTMLX_GGUF", "RUSTMLX_GGUF_F32");
}

#[test]
#[ignore = "needs RUSTMLX_GGUF_Q4K (a GGUF file with Q4_K tensors)"]
fn real_q4_k_tensors() {
    real(GgufFormat::Q4K, "RUSTMLX_GGUF_Q4K", "RUSTMLX_GGUF_Q4K_F32");
}

#[test]
#[ignore = "needs RUSTMLX_GGUF_Q4K (a Q4_K_M GGUF file, which holds Q6_K tensors)"]
fn real_q6_k_tensors() {
    real(GgufFormat::Q6K, "RUSTMLX_GGUF_Q4K", "RUSTMLX_GGUF_Q4K_F32");
}

/// RUSTMLX_GGUF_MIX: comma-separated `quantised.gguf=f32.gguf` pairs (the F32 copy made by
/// the reference quantiser's `--allow-requantize <file> <out> F32`), e.g. Q5_K_M, Q3_K_M, Q2_K, Q4_0,
/// Q4_1, Q5_0, Q5_1, IQ4_NL and IQ4_XS copies of one model. Every supported format in every
/// file is checked; the per-format totals are printed and must show no difference.
#[test]
#[ignore = "needs RUSTMLX_GGUF_MIX (quantised=f32 GGUF file pairs)"]
fn real_mixed_files() {
    let Ok(list) = std::env::var("RUSTMLX_GGUF_MIX") else {
        eprintln!("RUSTMLX_GGUF_MIX not set: skipped");
        return;
    };
    let mut total: std::collections::BTreeMap<String, (usize, usize, usize)> = Default::default();
    for pair in list.split(',').filter(|p| !p.is_empty()) {
        let (q, f) = pair.split_once('=').map_or((pair, None), |(q, f)| (q, Some(f)));
        for (fmt, t, w, diff) in real_file(q, f, &GgufFormat::ALL) {
            let e = total.entry(format!("{fmt:?}")).or_default();
            *e = (e.0 + t, e.1 + w, e.2 + diff);
        }
    }
    for (fmt, (t, w, diff)) in &total {
        eprintln!("total {fmt}: {t} tensors, {w} weights, {diff} differ from the GGUF reference");
    }
    assert!(total.values().all(|v| v.2 == 0), "f32 dequant is expected to agree with the GGUF reference bit for bit");
}
