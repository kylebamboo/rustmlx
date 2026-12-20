#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Qwen4 (`qwen4exp`) unit and end-to-end integration tests (docs/FP_CONTRACT_QWEN4.md):
//! 1. 4-stream low-rank Hyper-Connections (`HcMixer`, `hc_combine`) == `reference::qwen4` (GPU == CPU),
//! 2. QSA Lightning-Indexer (`QsaIndexer`, `sparse_gqa_attention`) == `reference::qwen4` + cached decode == prefill,
//! 3. N-gram PLE hash, sliced `Q8_0` mmap `PleTable`, and dilated conv `PleLayer` == `reference::qwen4` + cached decode == prefill,
//! 4. 2-shard split `qwen4exp` GGUF inference, chunked prefill, and `attn+experts` / `all-linear` QLoRA (GPU == CPU == rerun),
//! 5. Fail-closed errors naming any missing `hc_*`, `indexer.*`, or `per_layer_token_embd` component.

#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustmlx::gguf::GgmlType;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::nn::Linear;
use rustmlx::qwen4::{HcMixer, PleConfig, PleLayer, PleTable, QsaIndexer, hc_combine};
use rustmlx::{Array, Device, Dtype};

pub(crate) struct Rng(pub(crate) u64);
impl Rng {
    pub(crate) fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((self.0 >> 40) as f32) / ((1u64 << 24) as f32);
        (2.0 * u - 1.0) * scale
    }
    pub(crate) fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

pub(crate) fn bits(a: &Array) -> Vec<u32> {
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
        qk_proj: None,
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

    // Write a mapped Q8_0 file (cols = 64 = 2 Q8_0 blocks) and verify both single-thread (< 64 rows)
    // and 16-thread parallel (>= 64 rows) PleTable::from_mapped_file against repack + dequant_f32!
    let pc64 = PleConfig {
        head_dim: 64,
        heads_per_ngram: 2,
        ngram_size: 2,
        head_offsets: vec![0, 32],
        head_vocab_sizes: vec![32, 32],
        ..pc.clone()
    };
    let mut rng = Rng(0x4141_0003);
    let tbl_f32 = rng.vec(64 * 64, 1.5);
    let q8_bytes = rustmlx::gguf_quantize::encode(GgmlType::Q8_0, &tbl_f32, 64, 1, None).unwrap();
    let tmp_q8 = TmpPath::new("rustmlx-ple", "q8.bin");
    std::fs::write(&tmp_q8, &q8_bytes).unwrap();
    let mapped_tbl = PleTable::from_mapped_file(&tmp_q8, 0, 64, 64, GgmlType::Q8_0, Some(0.5)).unwrap();
    let g_gpu = mapped_tbl.gather(&[], &seq, 1, &pc64, Dtype::F32, Device::Gpu).unwrap();
    let g_cpu = mapped_tbl.gather(&[], &seq, 1, &pc64, Dtype::F32, Device::Cpu).unwrap();
    assert_eq!(bits(&g_gpu), bits(&g_cpu));
    let long_seq: Vec<u32> = (0..96u32).map(|i| (i * 7 + 3) % 31).collect(); // 96 * 2 = 192 >= 64 rows (parallel path)
    let g_par = mapped_tbl.gather(&[], &long_seq, 1, &pc64, Dtype::F32, Device::Gpu).unwrap();
    let par_ids = reference::qwen4::ple_ngram_rows(
        &[],
        &long_seq,
        1,
        pc64.ngram_size,
        pc64.heads_per_ngram,
        pc64.eos_token_id,
        &pc64.layer_multipliers,
        &pc64.head_offsets,
        &pc64.head_vocab_sizes,
    );
    let planes = reference::gguf::repack(rustmlx::GgufFormat::Q8_0, &q8_bytes, 64, 64).unwrap();
    let planes_ref = &planes;
    let oracle_bits: Vec<u32> = par_ids
        .iter()
        .flat_map(|&r| {
            (0..64).map(move |c| {
                reference::ops::mul(reference::gguf::dequant_f32(rustmlx::GgufFormat::Q8_0, planes_ref, 64, r, c), 0.5).to_bits()
            })
        })
        .collect();
    assert_eq!(bits(&g_par), oracle_bits, "parallel Q8_0 PleTable::gather != repack + dequant_f32 oracle");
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

    let run_single = |dev: Device| -> Vec<u32> {
        let ple = make_ple(dev);
        let emb = dense_tbl.gather(&[], &seq, 1, &pc, Dtype::F32, dev).unwrap();
        let r = Array::from_slice(&res_v, &[1, seq.len(), hc, d], dev).unwrap();
        bits(&ple.forward(&r, &emb, None).unwrap().0)
    };
    let single_gpu = run_single(Device::Gpu);
    let single_cpu = run_single(Device::Cpu);
    assert_eq!(single_gpu, single_cpu, "PleLayer GPU != CPU");

    // Pure scalar reference oracle for PleLayer::forward (signed-sqrt gate + grouped RMSNorm +
    // dilated causal depthwise conv with dilation `ngram` + owned silu_f32 + residual add):
    {
        use reference::ops::{add, fma, mul};
        let t_len = seq.len();
        let emb_v = dense_tbl.gather(&[], &seq, 1, &pc, Dtype::F32, Device::Cpu).unwrap().to_vec().unwrap();
        let dot_row = |a: &[f32], b: &[f32]| -> f32 {
            let mut acc = 0.0f32;
            for (&x, &y) in a.iter().zip(b) {
                acc = fma(x, y, acc);
            }
            acc
        };
        let mut gated_all = vec![0.0f32; t_len * hc_dim];
        let mut normed_all = vec![0.0f32; t_len * hc_dim];
        for ti in 0..t_len {
            let e_row = &emb_v[ti * d..(ti + 1) * d];
            let key_proj: Vec<f32> = (0..hc_dim).map(|o| dot_row(e_row, &wk_v[o * d..(o + 1) * d])).collect();
            let val_proj: Vec<f32> = (0..d).map(|o| dot_row(e_row, &wv_v[o * d..(o + 1) * d])).collect();
            for s in 0..hc {
                let k_norm = reference::norm::rms_norm_row(&key_proj[s * d..(s + 1) * d], &nk_v[s * d..(s + 1) * d], 1e-6);
                let q_in = &res_v[ti * hc_dim + s * d..ti * hc_dim + (s + 1) * d];
                let q_norm = reference::norm::rms_norm_row(q_in, &nq_v[s * d..(s + 1) * d], 1e-6);
                let g = reference::qwen4::ple_gate_stream(&k_norm, &q_norm, reference::dtype::Dtype::F32);
                assert!(g > 0.0 && g < 1.0);
                let g_slice = &mut gated_all[ti * hc_dim + s * d..ti * hc_dim + (s + 1) * d];
                for j in 0..d {
                    g_slice[j] = mul(val_proj[j], g);
                }
                let c_norm = reference::norm::rms_norm_row(g_slice, &nc_v[s * d..(s + 1) * d], 1e-6);
                normed_all[ti * hc_dim + s * d..ti * hc_dim + (s + 1) * d].copy_from_slice(&c_norm);
            }
        }
        let hist = (kk - 1) * ngram;
        let mut ref_bits = Vec::with_capacity(t_len * hc_dim);
        for ti in 0..t_len {
            for c in 0..hc_dim {
                let mut conv_acc = 0.0f32;
                for k in 0..kk {
                    let src_idx = k * ngram + ti;
                    let x_val = if src_idx < hist { 0.0f32 } else { normed_all[(src_idx - hist) * hc_dim + c] };
                    let w_val = cw_v[c * kk + k];
                    let prod = mul(x_val, w_val);
                    conv_acc = if k == 0 { prod } else { add(conv_acc, prod) };
                }
                let conv_act = reference::qwen4::silu_f32(conv_acc);
                let delta = add(gated_all[ti * hc_dim + c], conv_act);
                let out = add(res_v[ti * hc_dim + c], delta);
                ref_bits.push(out.to_bits());
            }
        }
        assert_eq!(single_gpu, ref_bits, "PleLayer::forward != scalar reference::qwen4 oracle");
    }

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
        qk_proj: None,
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
            let o5 = rustmlx::qwen4::sparse_gqa_attention_cached(&q_full.slice(2, 0, 5), &k_full, &v_full, 5, scale, &sel5, 0).unwrap();
            let o5_g = rustmlx::qwen4::sparse_gqa_attention_gathered(&q_full.slice(2, 0, 5), &k_full, &v_full, 5, scale, &sel5, 0).unwrap();
            assert_eq!(bits(&o5), bits(&o5_g), "Prim::QsaAttention != gathered on prefill(5) ({dev:?}, {kv_dt:?})");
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
                let op = rustmlx::qwen4::sparse_gqa_attention_cached(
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
            counts: Array::from_indices(&[2u32, 3], &[1, 2], dev).unwrap(),
            row_counts: vec![2, 3],
            max_keys: 3,
        };
        let out_padded = rustmlx::qwen4::sparse_gqa_attention_gathered(&q_nz, &k_nz, &v_nz, 3, 1.0, &sel_padded, 0).unwrap();
        let out_cached = rustmlx::qwen4::sparse_gqa_attention_cached(&q_nz, &k_nz, &v_nz, 3, 1.0, &sel_padded, 0).unwrap();
        assert_eq!(bits(&out_padded)[0], (-0.0f32).to_bits(), "padded slot flipped -0.0 -> +0.0 on {dev:?}");
        assert_eq!(bits(&out_cached), bits(&out_padded), "Prim::QsaAttention != gathered on -0.0 case ({dev:?})");
    }

    // Multi-slice GQA group (`G = 10 > 8`, `B = 2`, `BF16` & `F16` activations) GPU == CPU == gathered!
    {
        let (b2, h2, hkv2, tq2, tk2, d2) = (2usize, 20usize, 2usize, 5usize, 9usize, 16usize);
        let mut rng2 = Rng(0x4141_9999);
        let qv2 = rng2.vec(b2 * h2 * tq2 * d2, 1.1);
        let kv2 = rng2.vec(b2 * hkv2 * tk2 * d2, 1.1);
        let vv2 = rng2.vec(b2 * hkv2 * tk2 * d2, 1.1);
        let idx_raw: Vec<u32> = (0..(b2 * tq2))
            .flat_map(|r| {
                let base = (r % 4) as u32;
                [base, base + 2, base + 4, 0]
            })
            .collect();
        let cnt_raw: Vec<u32> = (0..(b2 * tq2)).map(|r| if r % 2 == 0 { 3 } else { 4 }).collect();
        let row_cnts: Vec<usize> = cnt_raw[..tq2].iter().map(|&c| c as usize).collect();
        // Make batch 0 and batch 1 share `row_counts` (`sparse_gqa_attention_gathered` contract: query `i` count is batch-uniform)
        let cnt_uniform: Vec<u32> = (0..b2).flat_map(|_| row_cnts.iter().map(|&c| c as u32)).collect();
        let mut idx_uniform = idx_raw.clone();
        for bi in 0..b2 {
            for qi in 0..tq2 {
                if row_cnts[qi] == 4 {
                    idx_uniform[(bi * tq2 + qi) * 4 + 3] = ((qi % 4) + 5) as u32;
                }
            }
        }
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let run = |dev: Device, cached: bool| -> Vec<u32> {
                let q = Array::from_slice(&qv2, &[b2, h2, tq2, d2], dev).unwrap().astype(dt);
                let k = Array::from_slice(&kv2, &[b2, hkv2, tk2, d2], dev).unwrap().astype(dt);
                let v = Array::from_slice(&vv2, &[b2, hkv2, tk2, d2], dev).unwrap().astype(dt);
                let sel = rustmlx::qwen4::QsaSelection::Gathered {
                    key_idx: Array::from_indices(&idx_uniform, &[b2, tq2, 4], dev).unwrap(),
                    counts: Array::from_indices(&cnt_uniform, &[b2, tq2], dev).unwrap(),
                    row_counts: row_cnts.clone(),
                    max_keys: 4,
                };
                let out = if cached {
                    rustmlx::qwen4::sparse_gqa_attention_cached(&q, &k, &v, tk2, 0.25, &sel, 0).unwrap()
                } else {
                    rustmlx::qwen4::sparse_gqa_attention_gathered(&q, &k, &v, tk2, 0.25, &sel, 0).unwrap()
                };
                bits(&out)
            };
            let g_cached = run(Device::Gpu, true);
            let c_cached = run(Device::Cpu, true);
            let g_gath = run(Device::Gpu, false);
            assert_eq!(g_cached, c_cached, "Prim::QsaAttention GPU != CPU for {dt:?} (G=10, B=2)");
            assert_eq!(g_cached, g_gath, "Prim::QsaAttention != gathered for {dt:?} (G=10, B=2)");
        }
    }
}

mod qsa_select;
mod split_gguf;
