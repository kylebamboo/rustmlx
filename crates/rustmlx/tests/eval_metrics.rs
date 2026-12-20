//! The `eval_ppl` example's metric code (the reference perplexity tool's chunking, PPL, KLD statistics and
//! base-file format; docs/EVAL.md) against hand-computed values on tiny synthetic logits.

#[path = "../examples/eval_ppl/metrics.rs"]
mod metrics;

use metrics::{Chunks, ExactKld, Format, Header, Kld, Ppl, Rows};

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn chunking_matches_llama_perplexity() {
    // 41 tokens, n_ctx 8: 5 chunks (the tail is dropped); --chunks caps it
    assert_eq!(Chunks::new(41, 8, None), Ok(Chunks { n_ctx: 8, n_chunk: 5 }));
    assert_eq!(Chunks::new(41, 8, Some(3)), Ok(Chunks { n_ctx: 8, n_chunk: 3 }));
    assert_eq!(Chunks::new(41, 8, Some(99)), Ok(Chunks { n_ctx: 8, n_chunk: 5 }));
    // fewer than 2 * n_ctx tokens is refused, as the reference perplexity tool does
    assert!(Chunks::new(15, 8, None).is_err());
    assert!(Chunks::new(16, 8, Some(0)).is_err());

    let ch = Chunks::new(41, 8, None).unwrap_or(Chunks { n_ctx: 0, n_chunk: 0 });
    // logits of positions 4..7 (first = 4) predict tokens 5..8: 3 scored per chunk
    assert_eq!((ch.first(), ch.scored()), (4, 3));
    let toks: Vec<u32> = (100..141).collect();
    assert_eq!(ch.input(&toks, 1, None), (108..116).collect::<Vec<u32>>());
    // BOS replaces (not prepends) the chunk's first token; the targets are never touched
    assert_eq!(ch.input(&toks, 1, Some(7)), [7, 109, 110, 111, 112, 113, 114, 115]);
    assert_eq!(ch.targets(&toks, 1), [113, 114, 115]);
    // odd context: first = 4, scored = 9 - 1 - 4 = 4
    let odd = Chunks { n_ctx: 9, n_chunk: 1 };
    assert_eq!((odd.first(), odd.scored()), (4, 4));
}

#[test]
fn ppl_and_its_uncertainty() {
    // uniform over 4 tokens: nll = ln 4
    assert!(close(metrics::nll_plain(&[0.0; 4], 1), 4f64.ln(), 1e-7));
    // p = (1/4, 3/4): nll of token 1 = ln(4/3), shift-invariant
    let row = [5.0f32, 5.0 + 3f32.ln()];
    assert!(close(metrics::nll_plain(&row, 1), (4.0f64 / 3.0).ln(), 1e-6));

    // nll values 1, 2, 3: PPL = e^2, var = 14/3 - 4 = 2/3, uncertainty = e^2 sqrt(var / 2)
    let mut p = Ppl::default();
    for v in [1.0, 2.0, 3.0] {
        p.add(v);
    }
    let (ppl, unc) = p.estimate();
    assert!(close(ppl, 2f64.exp(), 1e-12));
    assert!(close(unc.unwrap_or(0.0), 2f64.exp() * (1.0f64 / 3.0).sqrt(), 1e-12));
    // equal values: no positive variance
    let mut q = Ppl::default();
    q.add(1.0);
    q.add(1.0);
    assert_eq!(q.estimate().1, None);
}

#[test]
fn statistics_helpers() {
    // mean and standard error: values 0..=10 (11 values > 10), mean 5, var 10, se sqrt(10/10)
    let (s, s2) = (0..=10).fold((0.0, 0.0), |(a, b), v| (a + v as f64, b + (v * v) as f64));
    let (m, u) = metrics::mean_and_uncertainty(s, s2, 11);
    assert!(close(m, 5.0, 1e-12) && close(u, 1.0, 1e-12));
    // ten or fewer values: no uncertainty
    assert_eq!(metrics::mean_and_uncertainty(3.0, 5.0, 2).1, 0.0);
    let v = [0.0f32, 1.0, 2.0, 3.0, 4.0];
    assert_eq!(metrics::percentile(&v, 0.5), 2.0);
    assert!((metrics::percentile(&v, 0.9) - 3.6).abs() < 1e-6);
    assert_eq!((metrics::percentile(&v, 0.0), metrics::percentile(&v, 1.0)), (0.0, 4.0));
    assert_eq!(metrics::median(&[1.0, 2.0, 3.0, 4.0]), 2.5);
    assert_eq!(metrics::median(&v), 2.0);
}

#[test]
fn base_row_coding() {
    // ggml's nearest_int rounds half to even
    assert_eq!([2.5f32, 3.5, -1.5, 0.49, 65534.6].map(metrics::nearest_int), [2, 4, -2, 0, 65535]);
    assert_eq!(metrics::row_words(5), 10); // 4 header words + 5 codes + 1 pad
    assert_eq!(metrics::row_words(6), 10);

    // logits 0, -1, -2, -20: max 0, min clamped to max - 16, scale 16/65535
    let row = [0.0f32, -1.0, -2.0, -20.0];
    let mut out = vec![0xffffu16; metrics::row_words(4)];
    let nll = metrics::encode_row(&row, 1, &mut out);
    let lse = (1.0 + (-1f64).exp() + (-2f64).exp() + (-20f64).exp()).ln();
    assert!(close(nll, 1.0 + lse, 1e-6));
    let (scale, min_lp) = metrics::row_header(&out);
    assert_eq!(scale, 16.0f32 / 65535.0);
    assert!(close(f64::from(min_lp), -16.0 - lse, 1e-5));
    // codes: (l - min) / scale rounded; at or below the clamp: 0
    assert_eq!(&out[4..8], &[65535, 61439, 57343, 0]);
    let lp = metrics::decode_row(&out, 4);
    for i in 0..3 {
        assert!(close(f64::from(lp[i]), f64::from(row[i]) - lse, 2e-4), "{i}: {}", lp[i]);
    }
    assert_eq!(lp[3], min_lp); // clamped to the minimum's log-prob
    // as model-side logits, the clamped entry goes 16 nats further down
    let as_logits = metrics::decode_row_as_logits(&out, 4);
    assert_eq!(&as_logits[..3], &lp[..3]);
    assert_eq!(as_logits[3], min_lp - 16.0);
    // a constant row has scale 0 and all-zero codes
    let mut z = vec![1u16; metrics::row_words(3)];
    metrics::encode_row(&[1.0; 3], 0, &mut z);
    assert_eq!(metrics::row_header(&z).0, 0.0);
    assert!(z[4..].iter().all(|&c| c == 0));
}

#[test]
fn kld_formulas() {
    let coded = |row: &[f32], tok: usize| {
        let mut out = vec![0u16; metrics::row_words(row.len())];
        metrics::encode_row(row, tok, &mut out);
        out
    };
    // base p = (0.5, 0.5), model q = (0.9, 0.1):
    // KL = 0.5 ln(0.5/0.9) + 0.5 ln(0.5/0.1), Δp(token 0) = 0.9 - 0.5, top-1 equal (index 0)
    let base = [0.5f32.ln(), 0.5f32.ln()];
    let model = [0.9f32.ln(), 0.1f32.ln()];
    let want = 0.5 * (0.5f64 / 0.9).ln() + 0.5 * (0.5f64 / 0.1).ln();
    let mut k = Kld::default();
    k.add(&model, &coded(&base, 0), 0);
    assert!(close(k.sum_kld, want, 1e-4), "{} vs {want}", k.sum_kld);
    assert_eq!((k.count, k.n_same_top), (1, 1));
    assert!(close(k.sum_p_diff, 0.4, 1e-4));
    assert!(close(k.sum_nll, -(0.9f64.ln()), 1e-6));
    assert!(close(k.sum_nll_base, 2f64.ln(), 1e-4));
    let mut e = ExactKld::default();
    e.add(&model, &base);
    assert!(close(e.kld().0, want, 1e-7));

    // a model equal to its base: KLD ~ 0, same top, Δp ~ 0. Not exactly 0: the coded
    // log-probs are off by up to scale/2 and no longer normalise, a floor of order 1e-5
    let mut k = Kld::default();
    let rows: Vec<Vec<f32>> = (0..20).map(|r| (0..50).map(|i| ((i * 7 + r * 3) % 23) as f32 * 0.37 - 4.0).collect()).collect();
    for (r, row) in rows.iter().enumerate() {
        k.add(row, &coded(row, r % 50), r % 50);
    }
    let s = k.summary();
    assert!(s.kld.0.abs() < 1e-4, "{}", s.kld.0);
    assert_eq!(s.same_top.0, 1.0);
    assert!(s.rms_p_diff.0 < 1e-4);
    assert!(close(s.ppl.0, s.ppl_base.0, 1e-3 * s.ppl.0));
    assert!(s.report().contains("Same top p: 100.000"));
}

#[test]
fn logits_files_round_trip() {
    let tokens: Vec<u32> = (0..16).map(|i| i * 1000 + 7).collect();
    let rows: Vec<f32> = (0..3 * 5).map(|i| i as f32 * 0.25 - 1.0).collect(); // n_ctx 8: 3 scored, n_vocab 5
    for format in [Format::Coded, Format::Rx] {
        let h = Header { format, n_ctx: 8, n_vocab: 5, n_chunk: 2, tokens: tokens.clone() };
        let mut buf = vec![];
        let assert_ok = |r: Result<(), String>| assert_eq!(r, Ok(()));
        assert_ok(h.write(&mut buf));
        let header_len = 20 + 4 * 16;
        assert_eq!(buf.len(), header_len);
        let mut coded = vec![0u16; 3 * metrics::row_words(5)];
        for (j, r) in rows.chunks(5).enumerate() {
            metrics::encode_row(r, j, &mut coded[j * 10..(j + 1) * 10]);
        }
        for _ in 0..2 {
            match format {
                Format::Coded => assert_ok(metrics::write_coded(&mut buf, &coded)),
                Format::Rx => assert_ok(metrics::write_logits(&mut buf, &rows)),
            }
        }
        // llama's layout: magic, i32 n_ctx, n_vocab, n_chunk, i32 tokens, u16 rows
        let row_bytes = match format {
            Format::Coded => 2 * 10,
            Format::Rx => 4 * 5,
        };
        assert_eq!(buf.len(), header_len + 2 * 3 * row_bytes);
        assert_eq!(&buf[..8], if format == Format::Coded { b"_logits_" } else { b"RXLOGIT1" });
        assert_eq!(&buf[8..20], &[8, 0, 0, 0, 5, 0, 0, 0, 2, 0, 0, 0]);
        let mut r = buf.as_slice();
        let back = Header::read(&mut r);
        assert_eq!(back.as_ref(), Ok(&h));
        for _ in 0..2 {
            let want = match format {
                Format::Coded => Rows::Coded(coded.clone()),
                Format::Rx => Rows::Logits(rows.clone()),
            };
            assert_eq!(h.read_rows(&mut r), Ok(want));
        }
        assert!(h.read_rows(&mut r).is_err()); // past the end
    }
    assert!(Header::read(&mut &b"_logitz_\x08\0\0\0\x05\0\0\0\x01\0\0\0"[..]).is_err());
}

/// 300 synthetic rows (n_vocab 37) of a model against a different base, in 4 "chunks".
fn synthetic_kld() -> Kld {
    let mut k = Kld::default();
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    let n_vocab = 37;
    for r in 0..300 {
        let base: Vec<f32> = (0..n_vocab).map(|_| 6.0 * rnd() - 3.0).collect();
        let model: Vec<f32> = base.iter().map(|&b| b + 1.5 * rnd() - 0.75).collect();
        let mut coded = vec![0u16; metrics::row_words(n_vocab)];
        metrics::encode_row(&base, r % n_vocab, &mut coded);
        k.add(&model, &coded, r % n_vocab);
    }
    k
}

/// The final KL report, pinned: produced by the code before the per-chunk progress stopped
/// sorting (and so unchanged by that), and the progress figures equal the report's.
#[test]
fn kld_report_is_pinned() {
    let k = synthetic_kld();
    let s = k.summary();
    assert_eq!(s.report(), PINNED_REPORT);
    // the per-chunk line comes from the running sums alone
    let p = k.progress();
    assert_eq!((p.ppl, p.ln_ppl_ratio, p.kld, p.rms_p_diff, p.same_top), (s.ppl, s.ln_ppl_ratio, s.kld, s.rms_p_diff, s.same_top));
}

const PINNED_REPORT: &str = "====== Perplexity statistics ======
Mean PPL(Q)                   : 129.065434 ±  13.657491
Mean PPL(base)                : 116.125122 ±  11.801989
Cor(ln(PPL(Q)), ln(PPL(base))):  97.14%
Mean ln(PPL(Q)/PPL(base))     :   0.105651 ±   0.025135
Mean PPL(Q)/PPL(base)         :   1.111434 ±   0.027935
Mean PPL(Q)-PPL(base)         :  12.940312 ±   3.556491

====== KL divergence statistics ======
Mean    KLD:   0.082888 ±   0.001340
Maximum KLD:   0.151360
99.9%   KLD:   0.147385
99.0%   KLD:   0.133144
95.0%   KLD:   0.121581
90.0%   KLD:   0.113784
Median  KLD:   0.082500
10.0%   KLD:   0.051383
 5.0%   KLD:   0.047983
 1.0%   KLD:   0.037308
 0.1%   KLD:   0.026652
Minimum KLD:   0.025108

====== Token probability statistics ======
Mean    Δp: -0.109 ± 0.107 %
Maximum Δp: 13.400%
99.9%   Δp: 11.410%
99.0%   Δp:  5.183%
95.0%   Δp:  2.627%
90.0%   Δp:  1.209%
75.0%   Δp:  0.161%
Median  Δp: -0.022%
25.0%   Δp: -0.333%
10.0%   Δp: -1.709%
 5.0%   Δp: -3.602%
 1.0%   Δp: -5.772%
 0.1%   Δp: -7.005%
Minimum Δp: -7.072%
RMS Δp    :  1.857 ± 0.198 %
Same top p: 43.333 ± 2.866 %
";
