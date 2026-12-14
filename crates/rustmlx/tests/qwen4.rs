#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Qwen4 (`qwen4exp`) unit and end-to-end integration tests (docs/FP_CONTRACT_QWEN4.md):
//! 1. 4-stream low-rank Hyper-Connections (`HcMixer`, `hc_combine`) == `reference::qwen4` (GPU == CPU),
//! 2. QSA Lightning-Indexer (`QsaIndexer`, `sparse_gqa_attention`) == `reference::qwen4` + cached decode == prefill,
//! 3. N-gram PLE hash, sliced `Q8_0` mmap `PleTable`, and dilated conv `PleLayer` == `reference::qwen4` + cached decode == prefill,
//! 4. 2-shard split `qwen4exp` GGUF inference, chunked prefill, and `attn+experts` / `all-linear` QLoRA (GPU == CPU == rerun),
//! 5. Fail-closed errors naming any missing `hc_*`, `indexer.*`, or `per_layer_token_embd` component.

use rustmlx::finetune::{FullTrainConfig, FullTrainer};
use rustmlx::gguf::{ArrayValue, Arch, GgmlType, Gguf, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::kvcache::{KvCacheConfig, KvQuant};
use rustmlx::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer, completion_mask};
use rustmlx::nn::Linear;
use rustmlx::qwen4::{HcMixer, PleConfig, PleLayer, PleTable, QsaIndexer, grouped_rms_norm, hc_combine};
use rustmlx::{Array, AttnImpl, Device, Dtype, Error};
use std::path::{Path, PathBuf};

struct Rng(u64);
impl Rng {
    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((self.0 >> 40) as f32) / ((1u64 << 24) as f32);
        (2.0 * u - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

#[test]
fn hyper_connections_reference_and_gpu_cpu_bit_exact() {
    let (b, t, hc, d, lr, eps) = (2usize, 3usize, 4usize, 32usize, 8usize, 1e-6f32);
    let hc_dim = hc * d;
    let mut rng = Rng(0x4141_0001);
    let x_raw = rng.vec(b * t * hc_dim, 1.2);
    let wn_raw: Vec<f32> = rng.vec(hc_dim, 0.3).into_iter().map(|v| 1.0 + v).collect();
    let wdi_raw = rng.vec((lr + hc) * hc_dim, 0.25);
    let wup_raw = rng.vec(hc_dim * lr, 0.25);
    let blk_raw = rng.vec(b * t * d, 0.9);

    for (dt, rdt) in [(Dtype::F32, reference::dtype::Dtype::F32), (Dtype::BF16, reference::dtype::Dtype::BF16)] {
        let round = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| rdt.load(rdt.store(x))).collect() };
        let xv = round(&x_raw);
        let wdi = round(&wdi_raw);
        let wup = round(&wup_raw);
        let blkv = round(&blk_raw);

        let run_dev = |dev: Device, has_inject: bool| -> (Vec<u32>, Option<Vec<u32>>, Option<Vec<u32>>) {
            let x = Array::from_slice(&xv, &[b, t, hc, d], dev).unwrap().astype(dt);
            let wn = Array::from_slice(&wn_raw, &[hc, d], dev).unwrap();
            let up = Linear::Dense { w: Array::from_slice(&wup, &[hc_dim, lr], dev).unwrap().astype(dt), bias: None };
            let mixer = if has_inject {
                let di = Linear::Dense { w: Array::from_slice(&wdi, &[lr + hc, hc_dim], dev).unwrap().astype(dt), bias: None };
                HcMixer { norm_w: wn, down_inject: Some(di), down: None, inject: None, up, hc_count: hc, low_rank: lr, eps }
            } else {
                let dw = Linear::Dense { w: Array::from_slice(&wdi[..lr * hc_dim], &[lr, hc_dim], dev).unwrap().astype(dt), bias: None };
                HcMixer { norm_w: wn, down_inject: None, down: Some(dw), inject: None, up, hc_count: hc, low_rank: lr, eps }
            };
            let (mixed, inj) = mixer.forward(&x).unwrap();
            let comb = inj.as_ref().map(|iv| {
                let bo = Array::from_slice(&blkv, &[b, t, d], dev).unwrap().astype(dt);
                bits(&hc_combine(&x, &bo, iv).unwrap())
            });
            (bits(&mixed), inj.map(|iv| bits(&iv)), comb)
        };

        for has_inject in [true, false] {
            let gpu = run_dev(Device::Gpu, has_inject);
            let cpu = run_dev(Device::Cpu, has_inject);
            assert_eq!(gpu, cpu, "HcMixer GPU != CPU for {dt:?} inject={has_inject}");

            let mut ref_mix = Vec::new();
            let mut ref_inj = Vec::new();
            let mut ref_comb = Vec::new();
            let dw_slice = if has_inject { &wdi[..] } else { &wdi[..lr * hc_dim] };
            for tok in 0..(b * t) {
                let xs = &xv[tok * hc_dim..(tok + 1) * hc_dim];
                let (m, ij) = reference::qwen4::hc_mix_token(xs, &wn_raw, dw_slice, &wup, hc, d, lr, has_inject, eps, rdt);
                ref_mix.extend(m.iter().map(|&v| rdt.store(v)));
                if let Some(ij) = ij {
                    let c = reference::qwen4::hc_combine_token(xs, &blkv[tok * d..(tok + 1) * d], &ij, hc, d, rdt);
                    ref_inj.extend(ij.iter().map(|&v| rdt.store(v)));
                    ref_comb.extend(c.iter().map(|&v| rdt.store(v)));
                }
            }
            assert_eq!(gpu.0, ref_mix, "HcMixer != reference::qwen4 for {dt:?} inject={has_inject}");
            if has_inject {
                assert_eq!(gpu.1.unwrap(), ref_inj);
                assert_eq!(gpu.2.unwrap(), ref_comb);
            }
        }
    }
}

#[test]
fn qsa_lightning_indexer_reference_and_gpu_cpu_bit_exact() {
    let (d, nh, kd, rotary, kpool, top_k, eps) = (32usize, 4usize, 16usize, 8usize, 2usize, 4usize, 1e-6f32);
    // T = 9 with kpool = 2, top_k = 4 (B_top = 2 blocks): queries at p >= 5 see 3..4 complete blocks
    // and select only the top 2 blocks plus the incomplete tail!
    let t = 9usize;
    let mut rng = Rng(0x4141_0002);
    let x_v = rng.vec(t * d, 1.0);
    let wq_v = rng.vec(nh * kd * d, 0.4);
    let wk_v = rng.vec(kd * d, 0.4);
    let nq_v: Vec<f32> = rng.vec(kd, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let nk_v: Vec<f32> = rng.vec(kd, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let theta = 10_000.0;
    let scaling = rustmlx::rope::Scaling::None;

    let make_idx = |dev: Device| QsaIndexer {
        q_proj: Linear::Dense { w: Array::from_slice(&wq_v, &[nh * kd, d], dev).unwrap(), bias: None },
        k_proj: Linear::Dense { w: Array::from_slice(&wk_v, &[kd, d], dev).unwrap(), bias: None },
        q_norm: Array::from_slice(&nq_v, &[kd], dev).unwrap(),
        k_norm: Array::from_slice(&nk_v, &[kd], dev).unwrap(),
        num_heads: nh,
        head_dim: kd,
        top_k,
        kpool,
        eps,
    };

    // Short T = 1 (< kpool => N_pool = 0) and full T = 9 (sparse block selection active)
    for len in [1usize, t] {
        let run_full = |dev: Device| -> Vec<u32> {
            let idx = make_idx(dev);
            let x = Array::from_slice(&x_v[..len * d], &[1, len, d], dev).unwrap();
            let (cos, sin) = rustmlx::rope::scaled_tables(0, len, rotary, theta, &scaling, len as u64, dev).unwrap();
            let (mask, _) = idx.selection_mask(&x, None, None, 0, &cos, &sin, rotary, theta, &scaling, len as u64).unwrap();
            bits(&mask)
        };
        let gpu_full = run_full(Device::Gpu);
        let cpu_full = run_full(Device::Cpu);
        assert_eq!(gpu_full, cpu_full, "QSA mask GPU != CPU at len={len}");

        if len == t {
            // Confirm sparse dropping actually masked out some earlier keys for p = 8 (4 blocks, B_top = 2 -> 4 masked keys)
            let n_masked = gpu_full[(t - 1) * t..t * t].iter().filter(|&&b| b == f32::NEG_INFINITY.to_bits()).count();
            assert_eq!(n_masked, 4, "query p=8 must keep 2*2=4 pooled keys + 1 tail key = 5 keys, masking 4 of 9");

            // Cached prefill (3 tokens) + step-by-step decode (6 tokens) == single-shot prefill rows!
            for dev in [Device::Gpu, Device::Cpu] {
                let idx = make_idx(dev);
                let cfg = KvCacheConfig::default();
                let x3 = Array::from_slice(&x_v[..3 * d], &[1, 3, d], dev).unwrap();
                let (c3, s3) = rustmlx::rope::scaled_tables(0, 3, rotary, theta, &scaling, 3, dev).unwrap();
                let (m3, mut kbuf) = idx.selection_mask(&x3, None, Some(&cfg), 0, &c3, &s3, rotary, theta, &scaling, 3).unwrap();
                for r in 0..3 {
                    assert_eq!(&bits(&m3)[r * 3..(r + 1) * 3], &gpu_full[r * t..r * t + 3]);
                }
                for pos in 3..t {
                    let xp = Array::from_slice(&x_v[pos * d..(pos + 1) * d], &[1, 1, d], dev).unwrap();
                    let (cp, sp) = rustmlx::rope::scaled_tables(pos as u32, 1, rotary, theta, &scaling, (pos + 1) as u64, dev).unwrap();
                    let (mp, kb) = idx.selection_mask(&xp, kbuf.as_ref(), Some(&cfg), pos, &cp, &sp, rotary, theta, &scaling, (pos + 1) as u64).unwrap();
                    kbuf = kb;
                    assert_eq!(bits(&mp), &gpu_full[pos * t..pos * t + pos + 1], "QSA cached decode mismatch at pos={pos} on {dev:?}");
                }
            }
        }
    }

    // Tie-breaking check on reference::qwen4::qsa_scores_and_mask: equal block scores pick lower block index
    let q_zero = vec![0.0f32; nh * kd];
    let k_zero = vec![0.0f32; 4 * kd];
    let (_, tie_mask) = reference::qwen4::qsa_scores_and_mask(&q_zero, &k_zero, nh, 1, 9, kd, 8, 2, 4);
    let kept: Vec<usize> = tie_mask.iter().enumerate().filter(|&(_, &v)| v == 0.0).map(|(j, _)| j).collect();
    assert_eq!(kept, vec![0, 1, 2, 3, 8], "tied zero scores must pick blocks 0 & 1 plus tail pos 8");
}

#[test]
fn ple_ngram_hash_sliced_mmap_and_dilated_conv_gpu_cpu_bit_exact() {
    let (hc, d, d_ple, ngram, h_per, kk, eos) = (4usize, 32usize, 8usize, 3usize, 2usize, 4usize, 7u32);
    // n_heads = (3 - 1) * 2 = 4; 4 * 8 = 32 == d
    let n_heads = (ngram - 1) * h_per;
    assert_eq!(n_heads * d_ple, d);
    let pc = PleConfig {
        layer: 0,
        ngram_size: ngram,
        heads_per_ngram: h_per,
        head_dim: d_ple,
        conv_kernel: kk,
        eos_token_id: eos,
        layer_multipliers: vec![0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9, 0x94d0_49bb_1331_11eb],
        head_offsets: vec![0, 16, 32, 48],
        head_vocab_sizes: vec![16, 16, 16, 16],
    };
    let seq = [3u32, 5, eos, 9, 11, 4, 2, 8, 6, 1, 10, 12];
    // Chunked history hash == single-shot hash across EOS boundary
    let all_rows = reference::qwen4::ple_ngram_rows(&[], &seq, 1, ngram, h_per, eos, &pc.layer_multipliers, &pc.head_offsets, &pc.head_vocab_sizes);
    let mut hist: Vec<u32> = Vec::new();
    let mut chunked_rows = Vec::new();
    for part in [&seq[..2], &seq[2..5], &seq[5..6], &seq[6..]] {
        chunked_rows.extend(reference::qwen4::ple_ngram_rows(&hist, part, 1, ngram, h_per, eos, &pc.layer_multipliers, &pc.head_offsets, &pc.head_vocab_sizes));
        hist.extend_from_slice(part);
        if hist.len() > ngram - 1 {
            let drop_n = hist.len() - (ngram - 1);
            hist.drain(..drop_n);
        }
    }
    assert_eq!(all_rows, chunked_rows, "chunked PLE N-gram rows != single-shot rows");
    // Position 3 (token 9, preceded by EOS at pos 2) must hash identically to [9] at pos 0 (EOS resets window)
    let after_eos = &all_rows[3 * n_heads..4 * n_heads];
    let fresh_9 = reference::qwen4::ple_ngram_rows(&[], &[9], 1, ngram, h_per, eos, &pc.layer_multipliers, &pc.head_offsets, &pc.head_vocab_sizes);
    assert_eq!(after_eos, fresh_9.as_slice(), "EOS must cut PLE N-gram context");

    // Write a mapped Q8_0 file (cols = 32 so Q8_0 32-element blocks fit) and verify PleTable::from_mapped_file
    let pc32 = PleConfig { head_dim: 32, heads_per_ngram: 1, ngram_size: 2, head_offsets: vec![0], head_vocab_sizes: vec![64], ..pc.clone() };
    let mut rng = Rng(0x4141_0003);
    let tbl_f32 = rng.vec(64 * 32, 1.5);
    let q8_bytes = rustmlx::gguf_quantize::encode(GgmlType::Q8_0, &tbl_f32, 32, 1, None).unwrap();
    let tmp_q8 = std::env::temp_dir().join(format!("rustmlx-ple-q8-{}.bin", std::process::id()));
    std::fs::write(&tmp_q8, &q8_bytes).unwrap();
    let mapped_tbl = PleTable::from_mapped_file(&tmp_q8, 0, 64, 32, GgmlType::Q8_0, Some(0.5)).unwrap();
    let g_gpu = mapped_tbl.gather(&[], &seq, 1, &pc32, Dtype::F32, Device::Gpu).unwrap();
    let g_cpu = mapped_tbl.gather(&[], &seq, 1, &pc32, Dtype::F32, Device::Cpu).unwrap();
    assert_eq!(bits(&g_gpu), bits(&g_cpu));
    std::fs::remove_file(&tmp_q8).ok();

    // PleLayer forward + dilated causal conv (dilation = 3, kernel = 4 -> hist = 9 rows):
    // GPU == CPU, ple_gate_stream reference check, and cached prefill+decode == single-shot prefill!
    let hc_dim = hc * d;
    let res_v = rng.vec(seq.len() * hc_dim, 0.8);
    let wk_v = rng.vec(hc_dim * d, 0.3);
    let wv_v = rng.vec(d * d, 0.3);
    let nk_v: Vec<f32> = rng.vec(hc_dim, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let nq_v: Vec<f32> = rng.vec(hc_dim, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let nc_v: Vec<f32> = rng.vec(hc_dim, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let cw_v = rng.vec(hc_dim * kk, 0.3);
    let dense_tbl = PleTable::from_f32(rng.vec(64 * d_ple, 0.7), 64, d_ple).unwrap();

    let make_ple = |dev: Device| -> PleLayer {
        let cw = Array::from_slice(&cw_v, &[hc_dim, kk], dev).unwrap();
        let taps: Vec<Array> = (0..kk).map(|k| cw.try_slice(1, k, k + 1).unwrap().try_reshape(&[hc_dim]).unwrap()).collect();
        PleLayer {
            key: Linear::Dense { w: Array::from_slice(&wk_v, &[hc_dim, d], dev).unwrap(), bias: None },
            value: Linear::Dense { w: Array::from_slice(&wv_v, &[d, d], dev).unwrap(), bias: None },
            norm_key: Array::from_slice(&nk_v, &[hc, d], dev).unwrap(),
            norm_query: Array::from_slice(&nq_v, &[hc, d], dev).unwrap(),
            norm_conv: Array::from_slice(&nc_v, &[hc, d], dev).unwrap(),
            conv_taps: taps,
            ngram_size: ngram,
            conv_kernel: kk,
            eps: 1e-6,
        }
    };

    // Check signed-sqrt gate formula against reference::qwen4::ple_gate_stream
    {
        let ple_g = make_ple(Device::Gpu);
        let emb1 = dense_tbl.gather(&[], &seq[..1], 1, &pc, Dtype::F32, Device::Gpu).unwrap();
        let r1 = Array::from_slice(&res_v[..hc_dim], &[1, 1, hc, d], Device::Gpu).unwrap();
        let k1 = grouped_rms_norm(&ple_g.key.forward(&emb1).unwrap().reshape(&[1, 1, hc, d]), &ple_g.norm_key, 1e-6).unwrap().to_vec().unwrap();
        let q1 = grouped_rms_norm(&r1, &ple_g.norm_query, 1e-6).unwrap().to_vec().unwrap();
        for s in 0..hc {
            let g = reference::qwen4::ple_gate_stream(&k1[s * d..(s + 1) * d], &q1[s * d..(s + 1) * d], reference::dtype::Dtype::F32);
            assert!(g > 0.0 && g < 1.0);
        }
    }

    let run_single = |dev: Device| -> Vec<u32> {
        let ple = make_ple(dev);
        let emb = dense_tbl.gather(&[], &seq, 1, &pc, Dtype::F32, dev).unwrap();
        let r = Array::from_slice(&res_v, &[1, seq.len(), hc, d], dev).unwrap();
        bits(&ple.forward(&r, &emb, None).unwrap().0)
    };
    let single_gpu = run_single(Device::Gpu);
    let single_cpu = run_single(Device::Cpu);
    assert_eq!(single_gpu, single_cpu, "PleLayer GPU != CPU");

    // Step through chunks [0..4], [4..5], [5..12] using cached conv history + token history
    let ple = make_ple(Device::Gpu);
    let mut prev_toks: Vec<u32> = Vec::new();
    let mut prev_conv: Option<Array> = None;
    let mut pieces = Vec::new();
    for &(lo, hi) in &[(0usize, 4usize), (4, 5), (5, seq.len())] {
        let emb = dense_tbl.gather(&prev_toks, &seq[lo..hi], 1, &pc, Dtype::F32, Device::Gpu).unwrap();
        let r = Array::from_slice(&res_v[lo * hc_dim..hi * hc_dim], &[1, hi - lo, hc, d], Device::Gpu).unwrap();
        let (out, next_c) = ple.forward(&r, &emb, prev_conv.as_ref()).unwrap();
        pieces.extend(bits(&out));
        prev_conv = Some(next_c);
        prev_toks.extend_from_slice(&seq[lo..hi]);
        if prev_toks.len() > ngram - 1 {
            let drop_n = prev_toks.len() - (ngram - 1);
            prev_toks.drain(..drop_n);
        }
    }
    assert_eq!(pieces, single_gpu, "PleLayer chunked/decode != single-shot prefill");
}

struct GTensor {
    name: String,
    ty: GgmlType,
    dims: Vec<usize>,
    data: Vec<u8>,
}

fn gt(name: &str, v: &[f32], shape: &[usize], ty: GgmlType) -> GTensor {
    let data = match ty {
        GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::F16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::F16.store(x) as u16).to_le_bytes()).collect(),
        GgmlType::BF16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::BF16.store(x) as u16).to_le_bytes()).collect(),
        t => rustmlx::gguf_quantize::encode(t, v, *shape.last().unwrap(), 1, None).unwrap(),
    };
    GTensor { name: name.into(), ty, dims: shape.iter().rev().copied().collect(), data }
}

fn write_gguf_at(path: &Path, md: &[(String, Value)], ts: &[GTensor]) {
    let specs = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, md, specs).unwrap();
    for t in ts {
        w.write_tensor(&t.data).unwrap();
    }
    w.finish().unwrap();
}

struct SynthSplit {
    p1: PathBuf,
    md1: Vec<(String, Value)>,
    s1_ts: Vec<GTensor>,
    s2_ts: Vec<GTensor>,
}

/// Build a synthetic 2-shard split `qwen4exp` GGUF in `dir` (`stem-00001-of-00002.gguf` + shard 2
/// holding `Q8_0` `per_layer_token_embd.weight`). Dimensions are multiples of 256 where `Q6_K` is
/// used and multiples of 32 everywhere else.
fn write_synth_qwen4_split(dir: &Path, stem: &str) -> SynthSplit {
    let (d, v, layers, mtp) = (64usize, 64usize, 4usize, 1usize);
    let (h, hkv, hd, rotary) = (4usize, 2usize, 32usize, 16usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
    let conv_dim = 2 * hk * dk + hv * dv; // 256
    let (hc, lr) = (4usize, 32usize);
    let hc_dim = hc * d; // 256
    let (ne, top_e, exp_ff) = (4usize, 2usize, 32usize);
    let (idx_h, idx_d, idx_topk, kpool) = (2usize, 32usize, 4usize, 2usize);
    let (ple_layer, ngram, h_per, ple_hd, ple_k, eos) = (1usize, 3usize, 1usize, 32usize, 4usize, 3u32);
    // n_heads = (3 - 1) * 1 = 2; 2 * 32 = 64 == d

    let mut rng = Rng(0x5157_454e_3400);
    let norm_vec = |r: &mut Rng, n: usize| -> Vec<f32> { r.vec(n, 0.2).into_iter().map(|x| 1.0 + x).collect() };

    let mut s1_ts = vec![
        gt("token_embd.weight", &rng.vec(v * d, 0.5), &[v, d], GgmlType::Q8_0),
        gt("output.weight", &rng.vec(v * d, 0.4), &[v, d], GgmlType::Q8_0),
        gt("output_hc_norm.weight", &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32),
        gt("output_hc_down.weight", &rng.vec(lr * hc_dim, 0.3), &[lr, hc_dim], GgmlType::Q6_K),
        gt("output_hc_up.weight", &rng.vec(hc_dim * lr, 0.3), &[hc_dim, lr], GgmlType::Q8_0),
    ];

    for i in 0..(layers + mtp) {
        let is_mtp = i >= layers;
        let is_lin = !is_mtp && i != 3;
        s1_ts.push(gt(&format!("blk.{i}.hc_attn_norm.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
        s1_ts.push(gt(&format!("blk.{i}.hc_attn_down_inject.weight"), &rng.vec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K));
        s1_ts.push(gt(&format!("blk.{i}.hc_attn_up.weight"), &rng.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.hc_ffn_norm.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
        s1_ts.push(gt(&format!("blk.{i}.hc_ffn_down_inject.weight"), &rng.vec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K));
        s1_ts.push(gt(&format!("blk.{i}.hc_ffn_up.weight"), &rng.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0));

        if is_lin {
            s1_ts.push(gt(&format!("blk.{i}.attn_qkv_gate.weight"), &rng.vec((conv_dim + hv * dv) * d, 0.25), &[conv_dim + hv * dv, d], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.ssm_beta_alpha.weight"), &rng.vec(2 * hv * d, 0.25), &[2 * hv, d], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.ssm_conv1d.weight"), &rng.vec(conv_dim * kc, 0.3), &[conv_dim, kc], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ssm_dt.bias"), &rng.vec(hv, 0.2), &[hv], GgmlType::F32));
            let neg_a: Vec<f32> = (0..hv).map(|h| -0.5 - 0.1 * h as f32).collect();
            s1_ts.push(gt(&format!("blk.{i}.ssm_a"), &neg_a, &[hv], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ssm_norm.weight"), &norm_vec(&mut rng, dv), &[dv], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ssm_out.weight"), &rng.vec(d * hv * dv, 0.25), &[d, hv * dv], GgmlType::Q8_0));
        } else {
            s1_ts.push(gt(&format!("blk.{i}.attn_q.weight"), &rng.vec(h * hd * 2 * d, 0.25), &[h * hd * 2, d], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.attn_k.weight"), &rng.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.attn_v.weight"), &rng.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.attn_output.weight"), &rng.vec(d * h * hd, 0.25), &[d, h * hd], GgmlType::Q8_0));
            s1_ts.push(gt(&format!("blk.{i}.attn_q_norm.weight"), &norm_vec(&mut rng, hd), &[hd], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.attn_k_norm.weight"), &norm_vec(&mut rng, hd), &[hd], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.indexer.q_proj.weight"), &rng.vec(idx_h * idx_d * d, 0.3), &[idx_h * idx_d, d], GgmlType::BF16));
            s1_ts.push(gt(&format!("blk.{i}.indexer.k_proj.weight"), &rng.vec(idx_d * d, 0.3), &[idx_d, d], GgmlType::BF16));
            s1_ts.push(gt(&format!("blk.{i}.indexer.q_norm.weight"), &norm_vec(&mut rng, idx_d), &[idx_d], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.indexer.k_norm.weight"), &norm_vec(&mut rng, idx_d), &[idx_d], GgmlType::F32));
        }

        if !is_mtp && i == ple_layer {
            s1_ts.push(gt(&format!("blk.{i}.ple_key.weight"), &rng.vec(hc_dim * d, 0.3), &[hc_dim, d], GgmlType::BF16));
            s1_ts.push(gt(&format!("blk.{i}.ple_value.weight"), &rng.vec(d * d, 0.3), &[d, d], GgmlType::BF16));
            s1_ts.push(gt(&format!("blk.{i}.ple_norm_key.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ple_norm_query.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ple_norm_conv.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
            s1_ts.push(gt(&format!("blk.{i}.ple_conv1d.weight"), &rng.vec(hc_dim * ple_k, 0.3), &[hc_dim, ple_k], GgmlType::F16));
        }

        s1_ts.push(gt(&format!("blk.{i}.ffn_gate_inp.weight"), &rng.vec(ne * d, 0.3), &[ne, d], GgmlType::F32));
        s1_ts.push(gt(&format!("blk.{i}.ffn_gate_exps.weight"), &rng.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.ffn_up_exps.weight"), &rng.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.ffn_down_exps.weight"), &rng.vec(ne * d * exp_ff, 0.25), &[ne, d, exp_ff], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.ffn_gate_inp_shexp.weight"), &rng.vec(d, 0.3), &[d], GgmlType::F32));
        s1_ts.push(gt(&format!("blk.{i}.ffn_gate_shexp.weight"), &rng.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.ffn_up_shexp.weight"), &rng.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0));
        s1_ts.push(gt(&format!("blk.{i}.ffn_down_shexp.weight"), &rng.vec(d * exp_ff, 0.25), &[d, exp_ff], GgmlType::Q8_0));

        if is_mtp {
            s1_ts.push(gt(&format!("blk.{i}.nextn.eh_proj.weight"), &rng.vec(d * 2 * d, 0.2), &[d, 2 * d], GgmlType::Q8_0));
        }
    }

    let s2_ts = vec![gt("per_layer_token_embd.weight", &rng.vec(128 * ple_hd, 0.5), &[128, ple_hd], GgmlType::Q8_0)];
    let total_tensors = s1_ts.len() + s2_ts.len();
    let u = |x: usize| Value::U32(x as u32);
    let md1 = vec![
        ("general.architecture".into(), Value::String("qwen4exp".into())),
        ("split.no".into(), u(0)),
        ("split.count".into(), u(2)),
        ("split.tensors.count".into(), u(total_tensors)),
        ("qwen4exp.block_count".into(), u(layers + mtp)),
        ("qwen4exp.nextn_predict_layers".into(), u(mtp)),
        ("qwen4exp.embedding_length".into(), u(d)),
        ("qwen4exp.vocab_size".into(), u(v)),
        ("qwen4exp.attention.head_count".into(), u(h)),
        ("qwen4exp.attention.head_count_kv".into(), u(hkv)),
        ("qwen4exp.attention.key_length".into(), u(hd)),
        ("qwen4exp.attention.value_length".into(), u(hd)),
        ("qwen4exp.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen4exp.rope.dimension_count".into(), u(rotary)),
        ("qwen4exp.rope.freq_base".into(), Value::F32(10_000_000.0)),
        ("qwen4exp.attention.recurrent_layers".into(), Value::Array(ArrayValue::Bool(vec![true, true, true, false, false]))),
        ("qwen4exp.ssm.conv_kernel".into(), u(kc)),
        ("qwen4exp.ssm.state_size".into(), u(dk)),
        ("qwen4exp.ssm.group_count".into(), u(hk)),
        ("qwen4exp.ssm.time_step_rank".into(), u(hv)),
        ("qwen4exp.ssm.inner_size".into(), u(hv * dv)),
        ("qwen4exp.expert_count".into(), u(ne)),
        ("qwen4exp.expert_used_count".into(), u(top_e)),
        ("qwen4exp.expert_feed_forward_length".into(), u(exp_ff)),
        ("qwen4exp.expert_shared_feed_forward_length".into(), u(exp_ff)),
        ("qwen4exp.expert_weights_norm".into(), Value::Bool(true)),
        ("qwen4exp.hyper_connection.count".into(), u(hc)),
        ("qwen4exp.hyper_connection.low_rank".into(), u(lr)),
        ("qwen4exp.attention.indexer.head_count".into(), u(idx_h)),
        ("qwen4exp.attention.indexer.key_length".into(), u(idx_d)),
        ("qwen4exp.attention.indexer.top_k".into(), u(idx_topk)),
        ("qwen4exp.attention.compress_ratios".into(), Value::Array(ArrayValue::U32(vec![0, 0, 0, kpool as u32, kpool as u32]))),
        ("qwen4exp.ple.layers".into(), Value::Array(ArrayValue::U32(vec![ple_layer as u32]))),
        ("qwen4exp.ple.ngram_size".into(), u(ngram)),
        ("qwen4exp.ple.heads_per_ngram".into(), u(h_per)),
        ("qwen4exp.ple.conv_kernel".into(), u(ple_k)),
        ("qwen4exp.ple.eos_token_id".into(), u(eos as usize)),
        ("qwen4exp.embedding_length_per_layer_input".into(), u(ple_hd)),
        ("qwen4exp.ple.layer_multipliers".into(), Value::Array(ArrayValue::U64(vec![4354685564936845355, 1609587929392839161, 10847521540075878493]))),
        ("qwen4exp.ple.head_offsets".into(), Value::Array(ArrayValue::U64(vec![0, 64]))),
        ("qwen4exp.ple.head_vocab_sizes".into(), Value::Array(ArrayValue::U64(vec![64, 64]))),
    ];
    let md2 = vec![
        ("split.no".into(), u(1)),
        ("split.count".into(), u(2)),
        ("split.tensors.count".into(), u(total_tensors)),
    ];
    let p1 = dir.join(format!("{stem}-00001-of-00002.gguf"));
    let p2 = dir.join(format!("{stem}-00002-of-00002.gguf"));
    write_gguf_at(&p1, &md1, &s1_ts);
    write_gguf_at(&p2, &md2, &s2_ts);
    SynthSplit { p1, md1, s1_ts, s2_ts }
}

#[test]
fn qwen4exp_split_gguf_inference_chunked_prefill_and_expert_qlora_gpu_eq_cpu() {
    let dir = std::env::temp_dir().join(format!("rustmlx-qwen4-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let SynthSplit { p1, .. } = write_synth_qwen4_split(&dir, "q4");

    let g_gpu = Gguf::open(&p1, Device::Gpu).unwrap();
    let g_cpu = Gguf::open(&p1, Device::Cpu).unwrap();
    assert_eq!(g_gpu.model_config().unwrap().arch, Arch::Qwen4Exp);
    let mut m_gpu = g_gpu.load_model().unwrap();
    let mut m_cpu = g_cpu.load_model().unwrap();
    drop((g_gpu, g_cpu)); // model retains only its own weights + demand-paged PleTable mapping

    // 9-token prompt (> indexer_top_k = 4, crossing EOS token 3) + 4 decode steps
    let seq = [2u32, 7, 11, 3, 19, 5, 13, 23, 29, 31, 17, 41, 43];
    let prompt = &seq[..9];
    let decode = &seq[9..];

    // 1. Default bf16 KV cache: GPU == CPU bit-exact across prefill + decode
    let mut c_gpu_bf16 = m_gpu.new_cache();
    let mut c_cpu_bf16 = m_cpu.new_cache();
    assert_eq!(bits(&m_gpu.forward(prompt, &mut c_gpu_bf16, false).unwrap()), bits(&m_cpu.forward(prompt, &mut c_cpu_bf16, false).unwrap()));
    for &tok in decode {
        assert_eq!(bits(&m_gpu.forward(&[tok], &mut c_gpu_bf16, true).unwrap()), bits(&m_cpu.forward(&[tok], &mut c_cpu_bf16, true).unwrap()));
    }

    // 2. f32 KV cache: uncached hidden_states == cached prefill+decode == chunked prefill (chunk=3) bit-for-bit!
    let uncached = bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(&seq).unwrap()).unwrap());
    let uncached_cpu = bits(&m_cpu.logits_from_hidden(&m_cpu.hidden_states(&seq).unwrap()).unwrap());
    assert_eq!(uncached, uncached_cpu, "uncached Qwen4 GPU != CPU");

    let f32_cfg = KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() };
    let mut c_f32 = m_gpu.new_cache_with(f32_cfg).unwrap();
    let mut step_logits = bits(&m_gpu.forward(prompt, &mut c_f32, false).unwrap());
    for &tok in decode {
        step_logits.extend(bits(&m_gpu.forward(&[tok], &mut c_f32, true).unwrap()));
    }
    assert_eq!(step_logits, uncached, "Qwen4 f32 KV prefill+decode != uncached full forward");

    let chunk_cfg = KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: Some(3), ..Default::default() };
    let mut c_chunk = m_gpu.new_cache_with(chunk_cfg).unwrap();
    let chunk_logits = bits(&m_gpu.forward(&seq, &mut c_chunk, false).unwrap());
    assert_eq!(chunk_logits, uncached, "Qwen4 chunked prefill (chunk=3) != uncached full forward");

    // 3. QLoRA (`attn+experts` + `linear-attn` = `all-linear`): loss drops, GPU == CPU == rerun bit-for-bit!
    let mut cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        target_modules: LoraConfig::parse_targets("attn+experts,linear-attn").unwrap(),
        seed: 42,
        ..LoraConfig::default()
    };
    cfg.base_model_name_or_path = Some("synth-qwen4exp".into());
    let ad_gpu = LoraAdapter::new(&m_gpu, cfg.clone()).unwrap();
    assert!(ad_gpu.has_moe_experts());
    m_gpu.adapter = Some(ad_gpu);
    m_cpu.adapter = Some(LoraAdapter::new(&m_cpu, cfg.clone()).unwrap());

    // B = 0 at init -> forward bits strictly unchanged
    assert_eq!(bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(prompt).unwrap()).unwrap()), &uncached[..prompt.len() * 64]);

    let mask = completion_mask(4, seq.len());
    let batch = Batch::new(vec![(seq.to_vec(), mask.clone()), (seq[..10].to_vec(), completion_mask(3, 10))], 3).unwrap();
    let mut tr_gpu = LoraTrainer::new(&m_gpu, 3e-3, 0.01).unwrap();
    let mut tr_cpu = LoraTrainer::new(&m_cpu, 3e-3, 0.01).unwrap();
    let mut losses = Vec::new();
    for step in 0..5 {
        let sg = tr_gpu.step_batch(&mut m_gpu, &batch).unwrap();
        let sc = tr_cpu.step_batch(&mut m_cpu, &batch).unwrap();
        assert_eq!(sg.loss.to_bits(), sc.loss.to_bits(), "step {step} loss GPU != CPU");
        assert_eq!(sg.grad_norm.to_bits(), sc.grad_norm.to_bits(), "step {step} grad_norm GPU != CPU");
        losses.push(sg.loss);
    }
    assert!(losses[4] < losses[0], "Qwen4 QLoRA loss did not decrease: {losses:?}");
    let gpu_params: Vec<Vec<u32>> = m_gpu.adapter.as_ref().unwrap().params().iter().map(bits).collect();
    let cpu_params: Vec<Vec<u32>> = m_cpu.adapter.as_ref().unwrap().params().iter().map(bits).collect();
    assert_eq!(gpu_params, cpu_params, "trained Qwen4 adapter weights GPU != CPU");

    // Adapter save/load round-trip preserves post-training logits bit-for-bit
    let ad_dir = dir.join("adapter");
    m_gpu.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
    let trained_logits = bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(prompt).unwrap()).unwrap());
    m_gpu.adapter = Some(LoraAdapter::load(&ad_dir, &m_gpu).unwrap());
    assert_eq!(bits(&m_gpu.logits_from_hidden(&m_gpu.hidden_states(prompt).unwrap()).unwrap()), trained_logits);

    // Unsupported modes fail closed with clear messages
    assert!(matches!(m_gpu.new_cache_with(KvCacheConfig { window: Some(8), ..Default::default() }), Err(Error::Unsupported(_))));
    assert!(matches!(m_gpu.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }), Err(Error::Unsupported(_))));
    m_gpu.attn_impl = AttnImpl::Flash;
    let mut cf = m_gpu.new_cache();
    assert!(matches!(m_gpu.forward(prompt, &mut cf, true), Err(Error::Unsupported(_))));
    m_gpu.attn_impl = AttnImpl::Exact;
    m_gpu.adapter = None;
    assert!(matches!(LoraAdapter::new(&m_gpu, LoraConfig::default().with_norms()), Err(Error::Unsupported(_))));
    assert!(matches!(FullTrainer::new(&m_gpu, FullTrainConfig::default()), Err(Error::Unsupported(_))));
    // Review regressions: forward_tapped / hidden_states_at fail-closed on Qwen4 without touching KvCache,
    // base_arrays includes Qwen4Extra weights, and kv_estimate counts QSA indexer + PLE conv checkpoint bytes.
    let mut c_tap = m_gpu.new_cache();
    assert!(matches!(m_gpu.hidden_states_at(prompt, &[0]), Err(Error::Unsupported(_))));
    assert!(matches!(m_gpu.forward_tapped(prompt, &mut c_tap, true, 0), Err(Error::Unsupported(_))));
    assert_eq!(c_tap.len(), 0);
    let ba = rustmlx::lora::base_arrays(&m_gpu);
    let head_w = &m_gpu.qwen4.as_ref().unwrap().head_hc.norm_w;
    let head_bits = bits(head_w);
    assert!(
        ba.iter().any(|a| a.shape() == head_w.shape() && bits(a) == head_bits),
        "base_arrays omitted Qwen4Extra weights"
    );
    let est = m_gpu.kv_estimate(16, 64, &KvCacheConfig::default(), rustmlx::kvcache::KvUse::MultiTurn);
    assert!(est.checkpoint_bytes > 0, "kv_estimate omitted Qwen4 PLE conv MultiTurn checkpoint");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn qsa_incremental_pool_cache_and_gathered_sparse_attention_reference_parity() {
    // T = 21 (> SPARSE_GATHER_Q_TILE = 16) with kpool = 2, top_k = 4 (B_top = 2, n_pool = 10 > 2):
    // verifies multi-tile gathered sparse attention against reference::qwen4::qsa_selected_keys +
    // qsa_sparse_attention_row, GPU == CPU, and incremental `prev_pool_buf` caching across
    // prefill (5 tokens) + step-by-step decode (16 tokens, alternating n_pool == prev_pool_n and +1).
    let (d, nh, kd, rotary, kpool, top_k, eps) = (32usize, 4usize, 16usize, 8usize, 2usize, 4usize, 1e-6f32);
    let (h, hkv, hd, t) = (4usize, 2usize, 16usize, 21usize);
    let gq = h / hkv;
    let scale = 0.25f32;
    let theta = 10_000.0;
    let scaling = rustmlx::rope::Scaling::None;

    let mut rng = Rng(0x5153_415F_2026);
    let x_v = rng.vec(t * d, 1.0);
    let wq_v = rng.vec(nh * kd * d, 0.4);
    let wk_v = rng.vec(kd * d, 0.4);
    let nq_v: Vec<f32> = rng.vec(kd, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let nk_v: Vec<f32> = rng.vec(kd, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let q_v = rng.vec(h * t * hd, 0.6);
    let k_v = rng.vec(hkv * t * hd, 0.6);
    let v_v = rng.vec(hkv * t * hd, 0.6);

    let make_idx = |dev: Device| QsaIndexer {
        q_proj: Linear::Dense { w: Array::from_slice(&wq_v, &[nh * kd, d], dev).unwrap(), bias: None },
        k_proj: Linear::Dense { w: Array::from_slice(&wk_v, &[kd, d], dev).unwrap(), bias: None },
        q_norm: Array::from_slice(&nq_v, &[kd], dev).unwrap(),
        k_norm: Array::from_slice(&nk_v, &[kd], dev).unwrap(),
        num_heads: nh,
        head_dim: kd,
        top_k,
        kpool,
        eps,
    };

    for kv_dt in [Dtype::F32, Dtype::BF16] {
        let rkv = if kv_dt == Dtype::BF16 {
            reference::dtype::Dtype::BF16
        } else {
            reference::dtype::Dtype::F32
        };
        let k_round: Vec<f32> = k_v.iter().map(|&v| rkv.load(rkv.store(v))).collect();
        let v_round: Vec<f32> = v_v.iter().map(|&v| rkv.load(rkv.store(v))).collect();

        let run_uncached = |dev: Device| -> Vec<u32> {
            let idx = make_idx(dev);
            let x = Array::from_slice(&x_v, &[1, t, d], dev).unwrap();
            let (cos, sin) = rustmlx::rope::scaled_tables(0, t, rotary, theta, &scaling, t as u64, dev).unwrap();
            let (sel, _, _) = idx
                .select_keys_with(&x, None, None, None, 0, &cos, &sin, rotary, theta, &scaling, t as u64, rustmlx::MatmulImpl::Exact)
                .unwrap();
            let q = Array::from_slice(&q_v, &[1, h, t, hd], dev).unwrap();
            let k = Array::from_slice(&k_round, &[1, hkv, t, hd], dev).unwrap().astype(kv_dt);
            let v = Array::from_slice(&v_round, &[1, hkv, t, hd], dev).unwrap().astype(kv_dt);
            bits(&rustmlx::qwen4::sparse_gqa_attention_gathered(&q, &k, &v, t, scale, &sel, 0).unwrap())
        };
        let gpu_all = run_uncached(Device::Gpu);
        let cpu_all = run_uncached(Device::Cpu);
        assert_eq!(gpu_all, cpu_all, "gathered QSA GPU != CPU for kv_dt={kv_dt:?}");

        // Direct check against `reference::qwen4::qsa_selected_keys` + `qsa_sparse_attention_row`
        let idx_cpu = make_idx(Device::Cpu);
        let x_cpu = Array::from_slice(&x_v, &[1, t, d], Device::Cpu).unwrap();
        let (cos_c, sin_c) = rustmlx::rope::scaled_tables(0, t, rotary, theta, &scaling, t as u64, Device::Cpu).unwrap();
        let q_idx = idx_cpu
            .q_proj
            .forward(&x_cpu)
            .unwrap()
            .reshape(&[1, t, nh, kd])
            .transpose(&[0, 2, 1, 3])
            .try_rms_norm(&idx_cpu.q_norm, eps)
            .unwrap()
            .try_rope(&cos_c, &sin_c, false)
            .unwrap()
            .to_vec()
            .unwrap();
        let n_pool = t / kpool;
        let kc = idx_cpu
            .k_proj
            .forward(&x_cpu)
            .unwrap()
            .slice(1, 0, n_pool * kpool)
            .reshape(&[1, n_pool, kpool, kd]);
        let k_mean = (&kc.slice(2, 0, 1).reshape(&[1, n_pool, kd])
            + &kc.slice(2, 1, 2).reshape(&[1, n_pool, kd]))
            .binary(&Array::scalar(0.5, Device::Cpu).unwrap(), rustmlx::BinaryOp::Mul);
        let pool_ix = Array::from_indices(&(0..n_pool as u32).map(|p| p * 2).collect::<Vec<_>>(), &[n_pool], Device::Cpu).unwrap();
        let k_pool = k_mean
            .try_rms_norm(&idx_cpu.k_norm, eps)
            .unwrap()
            .reshape(&[1, 1, n_pool, kd])
            .try_rope(&cos_c.take_rows(&pool_ix), &sin_c.take_rows(&pool_ix), false)
            .unwrap()
            .to_vec()
            .unwrap();
        let sel_lists = reference::qwen4::qsa_selected_keys(&q_idx, &k_pool, nh, t, t, kd, 0, kpool, top_k);
        assert_eq!(sel_lists[t - 1].len(), top_k + (t % kpool));
        let mut ref_out = vec![0u32; h * t * hd];
        for hh in 0..h {
            let hk = hh / gq;
            let k_slice = &k_round[hk * t * hd..(hk + 1) * t * hd];
            let v_slice = &v_round[hk * t * hd..(hk + 1) * t * hd];
            for (qi, keys) in sel_lists.iter().enumerate() {
                let q_row = &q_v[(hh * t + qi) * hd..(hh * t + qi + 1) * hd];
                let row = reference::qwen4::qsa_sparse_attention_row(
                    q_row,
                    k_slice,
                    v_slice,
                    keys,
                    hd,
                    scale,
                    reference::dtype::Dtype::F32,
                );
                for (dd, &val) in row.iter().enumerate() {
                    ref_out[(hh * t + qi) * hd + dd] = val.to_bits();
                }
            }
        }
        assert_eq!(gpu_all, ref_out, "gathered QSA != reference::qwen4 for kv_dt={kv_dt:?}");

        // Incremental `prev_k_buf` + `prev_pool_buf` across prefill(5) + 16 decode tokens == uncached!
        for dev in [Device::Gpu, Device::Cpu] {
            let idx = make_idx(dev);
            let cfg = KvCacheConfig::default();
            let k_full = Array::from_slice(&k_round, &[1, hkv, t, hd], dev).unwrap().astype(kv_dt);
            let v_full = Array::from_slice(&v_round, &[1, hkv, t, hd], dev).unwrap().astype(kv_dt);
            let q_full = Array::from_slice(&q_v, &[1, h, t, hd], dev).unwrap();

            let x5 = Array::from_slice(&x_v[..5 * d], &[1, 5, d], dev).unwrap();
            let (c5, s5) = rustmlx::rope::scaled_tables(0, 5, rotary, theta, &scaling, 5, dev).unwrap();
            let (sel5, mut kbuf, mut pbuf) = idx
                .select_keys_with(&x5, None, None, Some(&cfg), 0, &c5, &s5, rotary, theta, &scaling, 5, rustmlx::MatmulImpl::Exact)
                .unwrap();
            assert!(pbuf.is_some(), "pool cache must be populated once n_pool >= 1");
            let o5 = rustmlx::qwen4::sparse_gqa_attention_gathered(&q_full.slice(2, 0, 5), &k_full, &v_full, 5, scale, &sel5, 0).unwrap();
            let mut step_per_head: Vec<Vec<u32>> = (0..h).map(|hh| bits(&o5.slice(1, hh, hh + 1))).collect();

            for pos in 5..t {
                let xp = Array::from_slice(&x_v[pos * d..(pos + 1) * d], &[1, 1, d], dev).unwrap();
                let (cp, sp) = rustmlx::rope::scaled_tables(pos as u32, 1, rotary, theta, &scaling, (pos + 1) as u64, dev).unwrap();
                let (selp, kb, pb) = idx
                    .select_keys_with(
                        &xp,
                        kbuf.as_ref(),
                        pbuf.as_ref(),
                        Some(&cfg),
                        pos,
                        &cp,
                        &sp,
                        rotary,
                        theta,
                        &scaling,
                        (pos + 1) as u64,
                        rustmlx::MatmulImpl::Exact,
                    )
                    .unwrap();
                kbuf = kb;
                pbuf = pb;
                let op = rustmlx::qwen4::sparse_gqa_attention_gathered(
                    &q_full.slice(2, pos, pos + 1),
                    &k_full,
                    &v_full,
                    pos + 1,
                    scale,
                    &selp,
                    pos as u32,
                )
                .unwrap();
                for (hh, dst) in step_per_head.iter_mut().enumerate() {
                    dst.extend(bits(&op.slice(1, hh, hh + 1)));
                }
            }
            let assembled: Vec<u32> = step_per_head.into_iter().flatten().collect();
            assert_eq!(assembled, gpu_all, "incremental k_pool cached decode != uncached on {dev:?} ({kv_dt:?})");
        }
    }

    // Signed-zero (`-0.0`) FTZ-underflow regression on padded multi-query `QsaSelection::Gathered`:
    // row 0 has `cnt = 2 < max_keys = 3` (`!all_full`), `scores = [0.0, -50.0]` (`probs = [1.0, ~1.93e-22]`),
    // and `V = [0.0, -1.0e-20, 0.0]`, so `dot_chain` FTZ-underflows to `-0.0` (`0x8000_0000`).
    // Padded slot 2 must preserve `0x8000_0000` identically to single-row decode (`max_keys = 2`) and reference.
    let ref_neg_zero = reference::qwen4::qsa_sparse_attention_row(
        &[1.0f32, 0.0],
        &[0.0f32, 0.0, -50.0, 0.0, 5.0, 0.0],
        &[0.0f32, 0.0, -1.0e-20, 0.0, 9.0, 0.0],
        &[0, 1],
        2,
        1.0,
        reference::dtype::Dtype::F32,
    );
    assert_eq!(ref_neg_zero[0].to_bits(), (-0.0f32).to_bits());
    for dev in [Device::Gpu, Device::Cpu] {
        let q_nz = Array::from_slice(&[1.0f32, 0.0, 1.0, 0.0], &[1, 1, 2, 2], dev).unwrap();
        let k_nz = Array::from_slice(&[0.0f32, 0.0, -50.0, 0.0, 5.0, 0.0], &[1, 1, 3, 2], dev).unwrap();
        let v_nz = Array::from_slice(&[0.0f32, 0.0, -1.0e-20, 0.0, 9.0, 0.0], &[1, 1, 3, 2], dev).unwrap();
        let sel_padded = rustmlx::qwen4::QsaSelection::Gathered {
            key_idx: Array::from_indices(&[0u32, 1, 0, 0, 1, 2], &[1, 2, 3], dev).unwrap(),
            row_counts: vec![2, 3],
            max_keys: 3,
        };
        let out_padded = rustmlx::qwen4::sparse_gqa_attention_gathered(&q_nz, &k_nz, &v_nz, 3, 1.0, &sel_padded, 0).unwrap();
        assert_eq!(bits(&out_padded)[0], (-0.0f32).to_bits(), "padded slot flipped -0.0 -> +0.0 on {dev:?}");
    }
}

#[test]
fn qwen4exp_fail_closed_when_any_subsystem_is_missing() {
    let dir = std::env::temp_dir().join(format!("rustmlx-qwen4-err-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let SynthSplit { md1, s1_ts, s2_ts, .. } = write_synth_qwen4_split(&dir, "base");

    // Missing any required hc_*, indexer.*, or ple_* tensor in shard 1 is refused naming the missing tensor
    for missing in [
        "output_hc_norm.weight",
        "blk.0.hc_attn_up.weight",
        "blk.3.indexer.q_proj.weight",
        "blk.1.ple_conv1d.weight",
    ] {
        let kept: Vec<GTensor> = s1_ts
            .iter()
            .filter(|t| t.name != missing)
            .map(|t| GTensor { name: t.name.clone(), ty: t.ty, dims: t.dims.clone(), data: t.data.clone() })
            .collect();
        let mut m1 = md1.clone();
        for (k, v) in &mut m1 {
            if k == "split.tensors.count" {
                *v = Value::U32((kept.len() + s2_ts.len()) as u32);
            }
        }
        let m2 = vec![
            ("split.no".into(), Value::U32(1)),
            ("split.count".into(), Value::U32(2)),
            ("split.tensors.count".into(), Value::U32((kept.len() + s2_ts.len()) as u32)),
        ];
        let tag = missing.replace('.', "_");
        let p1 = dir.join(format!("{tag}-00001-of-00002.gguf"));
        let p2 = dir.join(format!("{tag}-00002-of-00002.gguf"));
        write_gguf_at(&p1, &m1, &kept);
        write_gguf_at(&p2, &m2, &s2_ts);
        match Gguf::open(&p1, Device::Cpu).unwrap().load_model() {
            Err(Error::Format(msg)) => assert!(msg.contains(missing), "expected {missing} in {msg}"),
            Err(other) => panic!("expected Format error for {missing}, got {other:?}"),
            Ok(_) => panic!("loaded despite missing {missing}"),
        }
    }

    // Missing per_layer_token_embd.weight when ple.layers is configured -> clear Format error naming it
    let mut single_md: Vec<(String, Value)> = md1.into_iter().filter(|(k, _)| !k.starts_with("split.")).collect();
    let single_p = dir.join("no_ple_table.gguf");
    write_gguf_at(&single_p, &single_md, &s1_ts);
    match Gguf::open(&single_p, Device::Cpu).unwrap().load_model() {
        Err(Error::Format(msg)) => assert!(msg.contains("per_layer_token_embd.weight"), "unexpected error: {msg}"),
        Err(other) => panic!("expected Format error for missing per_layer_token_embd.weight, got {other:?}"),
        Ok(_) => panic!("loaded without per_layer_token_embd.weight"),
    }

    // Missing hyper_connection.count metadata -> clear Format error naming it
    single_md.retain(|(k, _)| k != "qwen4exp.hyper_connection.count");
    let no_hc_p = dir.join("no_hc_md.gguf");
    write_gguf_at(&no_hc_p, &single_md, &s1_ts);
    match Gguf::open(&no_hc_p, Device::Cpu).unwrap().load_model() {
        Err(Error::Format(msg)) => assert!(msg.contains("qwen4exp.hyper_connection.count"), "unexpected error: {msg}"),
        Err(other) => panic!("expected Format error, got {other:?}"),
        Ok(_) => panic!("loaded without hyper_connection.count"),
    }

    // Public-API guard regressions: PleTable::gather(b=0), PleTable::from_mapped_file bad block_size,
    // sparse_gqa_attention bad shapes & SPARSE_Q_TILE tiling bit-exactness, and split GGUF sibling missing split.no.
    let tbl = PleTable::from_f32(vec![0.0; 64 * 8], 64, 8).unwrap();
    let bad_pc = PleConfig {
        layer: 0,
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: 8,
        conv_kernel: 2,
        eos_token_id: 0,
        layer_multipliers: vec![1, 2, 3],
        head_offsets: vec![0, 16, 32, 48],
        head_vocab_sizes: vec![16, 16, 16, 16],
    };
    assert!(matches!(tbl.gather(&[], &[1, 2], 0, &bad_pc, Dtype::F32, Device::Cpu), Err(Error::InvalidArgument(_))));
    assert!(matches!(PleTable::from_mapped_file(&single_p, 0, 16, 7, GgmlType::Q8_0, None), Err(Error::Format(_))));
    let q_bad = Array::from_slice(&[1.0f32; 4], &[2, 2], Device::Cpu).unwrap();
    assert!(matches!(rustmlx::qwen4::sparse_gqa_attention(&q_bad, &q_bad, &q_bad, 1.0, &q_bad), Err(Error::InvalidArgument(_))));
    let tq_big = rustmlx::qwen4::SPARSE_Q_TILE + 5;
    let q_big = Array::from_slice(&vec![0.25f32; 2 * tq_big * 4], &[1, 2, tq_big, 4], Device::Gpu).unwrap();
    let kv_big = Array::from_slice(&[0.5f32; 8 * 4], &[1, 1, 8, 4], Device::Gpu).unwrap();
    let m_big = Array::from_slice(&vec![0.0f32; tq_big * 8], &[1, tq_big, 8], Device::Gpu).unwrap();
    let o_gpu = rustmlx::qwen4::sparse_gqa_attention(&q_big, &kv_big, &kv_big, 0.5, &m_big).unwrap();
    let o_cpu = rustmlx::qwen4::sparse_gqa_attention(
        &Array::from_slice(&vec![0.25f32; 2 * tq_big * 4], &[1, 2, tq_big, 4], Device::Cpu).unwrap(),
        &Array::from_slice(&[0.5f32; 8 * 4], &[1, 1, 8, 4], Device::Cpu).unwrap(),
        &Array::from_slice(&[0.5f32; 8 * 4], &[1, 1, 8, 4], Device::Cpu).unwrap(),
        0.5,
        &Array::from_slice(&vec![0.0f32; tq_big * 8], &[1, tq_big, 8], Device::Cpu).unwrap(),
    )
    .unwrap();
    assert_eq!(bits(&o_gpu), bits(&o_cpu));

    let bad_s1 = dir.join("badsplit-00001-of-00002.gguf");
    let bad_s2 = dir.join("badsplit-00002-of-00002.gguf");
    write_gguf_at(&bad_s1, &[("split.no".into(), Value::U32(0)), ("split.count".into(), Value::U32(2))], &s1_ts[..1]);
    write_gguf_at(&bad_s2, &[], &s2_ts[..1]);
    assert!(matches!(Gguf::open(&bad_s1, Device::Cpu), Err(Error::Format(_))));

    std::fs::remove_dir_all(&dir).ok();
}
