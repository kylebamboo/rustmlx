//! The engine-independent half of the `eval_ppl` example: the reference perplexity tool's chunking, its
//! per-token log-softmax, its KL-divergence base-file format and its statistics, replicated
//! operation for operation from GGUF reference `tools/perplexity/perplexity.cpp` (docs/EVAL.md).
//! Plain std, no rustmlx types, so `tests/eval_metrics.rs` can include it with `#[path]`.
//!
//! Float precision follows the C++ source and the installed (Homebrew, Apple clang) binary,
//! whose disassembly shows which products clang contracted into FMAs; those are `mul_add` here
//! (marked "fused"). Everything else is the C++ expression in the same order and precision.

#![allow(dead_code)] // the test includes this file and uses a subset

use std::io::{Read, Write};

/// The reference perplexity tool's base-file magic (`--kl-divergence-base`).
pub const CODED_MAGIC: &[u8; 8] = b"_logits_";
/// Our lossless format: raw f32 logits of the scored positions.
pub const RX_MAGIC: &[u8; 8] = b"RXLOGIT1";

// ---------------------------------------------------------------------------------------------
// Chunking

/// How the reference perplexity tool splits a token stream: `n_chunk` disjoint windows of `n_ctx` tokens
/// from the start, each evaluated from an empty cache; only the second half is scored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunks {
    pub n_ctx: usize,
    pub n_chunk: usize,
}

impl Chunks {
    /// `tokens / n_ctx` chunks, capped by `--chunks`; the reference perplexity tool refuses fewer than
    /// `2 * n_ctx` tokens.
    pub fn new(n_tokens: usize, n_ctx: usize, max_chunks: Option<usize>) -> Result<Chunks, String> {
        if n_ctx < 4 {
            return Err(format!("context {n_ctx} is too small"));
        }
        if n_tokens < 2 * n_ctx {
            return Err(format!("need at least {} tokens for a context of {n_ctx}, got {n_tokens}", 2 * n_ctx));
        }
        let max = n_tokens / n_ctx;
        let n_chunk = max_chunks.map_or(max, |m| m.min(max));
        if n_chunk == 0 {
            return Err("zero chunks".into());
        }
        Ok(Chunks { n_ctx, n_chunk })
    }

    /// First position whose logits are scored: `n_ctx / 2`.
    pub fn first(&self) -> usize {
        self.n_ctx / 2
    }

    /// Scored positions per chunk: logits of positions `first .. n_ctx - 1` predict tokens
    /// `first + 1 .. n_ctx`, i.e. `n_ctx - 1 - first`.
    pub fn scored(&self) -> usize {
        self.n_ctx - 1 - self.first()
    }

    /// The `n_ctx` input tokens of chunk `i`; with `bos`, its first token is replaced by BOS
    /// (the reference perplexity tool does this when the vocabulary's `add_bos` is set).
    pub fn input(&self, tokens: &[u32], i: usize, bos: Option<u32>) -> Vec<u32> {
        let start = i * self.n_ctx;
        let mut v = tokens[start..start + self.n_ctx].to_vec();
        if let Some(b) = bos {
            v[0] = b;
        }
        v
    }

    /// The tokens the scored rows of chunk `i` predict (the original tokens, never BOS).
    pub fn targets<'a>(&self, tokens: &'a [u32], i: usize) -> &'a [u32] {
        let start = i * self.n_ctx + self.first() + 1;
        &tokens[start..start + self.scored()]
    }
}

// ---------------------------------------------------------------------------------------------
// Per-row log-softmax

/// `std::max(a, b)` / `std::min(a, b)` as the C++ library defines them.
fn cmax(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}
fn cmin(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// Sum of `expf(l - max)` in double, in index order.
fn sum_exp(row: &[f32], max: f32) -> f64 {
    let mut s = 0.0f64;
    for &v in row {
        s += f64::from((v - max).exp());
    }
    s
}

/// Negative log-likelihood of `tok` as plain PPL mode computes it:
/// `-(double(l[tok] - max) - log(sum_exp))`.
pub fn nll_plain(row: &[f32], tok: usize) -> f64 {
    let mut max = row[0];
    for &v in &row[1..] {
        max = cmax(max, v);
    }
    let s = sum_exp(row, max);
    -(f64::from(row[tok] - max) - s.ln())
}

/// `nearest_int` of ggml: round half to even through the 1.5·2^23 trick.
pub fn nearest_int(f: f32) -> i32 {
    let val = f + 12_582_912.0f32;
    (val.to_bits() as i32 & 0x007f_ffff) - 0x0040_0000
}

/// u16 words per row of a llama base file: two f32 (scale, min log-prob) then `n_vocab`
/// codes, padded to an even count.
pub fn row_words(n_vocab: usize) -> usize {
    2 * n_vocab.div_ceil(2) + 4
}

/// Encode one logits row as the reference perplexity tool's base file does (`log_softmax(..., uint16_t*)`)
/// into `out` (`row_words(n_vocab)` words) and return the NLL of `tok` it computes on the
/// way (float arithmetic, as that mode reports its PPL).
pub fn encode_row(row: &[f32], tok: usize, out: &mut [u16]) -> f64 {
    let mut max = row[0];
    let mut min = row[0];
    for &v in &row[1..] {
        max = cmax(max, v);
        min = cmin(min, v);
    }
    min = cmax(min, max - 16.0);
    let s = sum_exp(row, max);
    let lse = s.ln() as f32;
    let min_log_prob = min - max - lse;
    let scale = (max - min) / 65535.0;
    let (a, b) = (scale.to_bits(), min_log_prob.to_bits());
    out[0] = a as u16;
    out[1] = (a >> 16) as u16;
    out[2] = b as u16;
    out[3] = (b >> 16) as u16;
    let codes = &mut out[4..];
    codes.fill(0);
    if scale != 0.0 {
        let inv = 1.0 / scale;
        for (c, &v) in codes.iter_mut().zip(row) {
            // C: int stored into uint16_t, i.e. modulo 2^16
            *c = if v > min { nearest_int(inv * (v - min)) as u16 } else { 0 };
        }
    }
    f64::from(max + lse - row[tok])
}

/// (scale, min log-prob) of an encoded row.
pub fn row_header(r: &[u16]) -> (f32, f32) {
    let f = |lo: u16, hi: u16| f32::from_bits(u32::from(lo) | (u32::from(hi) << 16));
    (f(r[0], r[1]), f(r[2], r[3]))
}

/// The log-probabilities an encoded row stands for: `scale*q + min_log_prob` (fused).
pub fn decode_row(r: &[u16], n_vocab: usize) -> Vec<f32> {
    let (scale, min_lp) = row_header(r);
    r[4..4 + n_vocab].iter().map(|&q| scale.mul_add(f32::from(q), min_lp)).collect()
}

/// A coded row turned back into model-side logits (`--logits` with a llama file). Codes of 0
/// (at or below the 16-nat window) carry no value; decoding them as `min_log_prob` would give
/// the ~150k tail tokens of a large vocabulary far too much mass (a KLD offset of ~0.008 on
/// the model measured in docs/EVAL.md), so they are put a further 16 nats down instead, where
/// their total mass is negligible. The remaining error is the true tail mass, which the
/// format does not record.
pub fn decode_row_as_logits(r: &[u16], n_vocab: usize) -> Vec<f32> {
    let (scale, min_lp) = row_header(r);
    r[4..4 + n_vocab].iter().map(|&q| if q == 0 { min_lp - 16.0 } else { scale.mul_add(f32::from(q), min_lp) }).collect()
}

// ---------------------------------------------------------------------------------------------
// KL-divergence accumulation (llama's `kl_divergence_result` and `log_softmax(..., kld)`)

#[derive(Clone, Debug, Default)]
pub struct Kld {
    pub sum_nll: f64,
    pub sum_nll2: f64,
    pub sum_nll_base: f64,
    pub sum_nll_base2: f64,
    pub sum_nll_nll_base: f64,
    pub sum_kld: f64,
    pub sum_kld2: f64,
    pub sum_p_diff: f64,
    pub sum_p_diff2: f64,
    pub sum_p_diff4: f64,
    pub max_p_diff: f32,
    pub n_same_top: usize,
    pub count: usize,
    /// per-token KLD and Δp, for the percentiles
    pub kld_values: Vec<f32>,
    pub p_diff_values: Vec<f32>,
}

impl Kld {
    /// Score one row of model logits against one encoded base row (llama's per-token code).
    pub fn add(&mut self, logits: &[f32], base: &[u16], tok: usize) {
        let n_vocab = logits.len();
        let mut max = logits[0];
        let mut imax = 0usize;
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > max {
                max = v;
                imax = i;
            }
        }
        let lse = sum_exp(logits, max).ln() as f32;
        let (scale, min_lp) = row_header(base);
        let q = &base[4..4 + n_vocab];

        let nll = max + lse - logits[tok];
        self.sum_nll += f64::from(nll);
        self.sum_nll2 += f64::from(nll * nll);
        let nll_base = -scale.mul_add(f32::from(q[tok]), min_lp); // fused
        self.sum_nll_base += f64::from(nll_base);
        self.sum_nll_base2 += f64::from(nll_base * nll_base);
        self.sum_nll_nll_base += f64::from(nll * nll_base);

        let max = max + lse;
        let mut sum = 0.0f64;
        let mut imax_base = 0usize;
        let mut p_log_base_max = 0.0f32;
        for i in 0..n_vocab {
            let p_log_base = scale.mul_add(f32::from(q[i]), min_lp); // fused
            if i == 0 || p_log_base > p_log_base_max {
                p_log_base_max = p_log_base;
                imax_base = i;
            }
            if p_log_base > -16.0 {
                let p_base = p_log_base.exp();
                sum += f64::from(p_base * (p_log_base - logits[i] + max));
            }
        }
        self.sum_kld += sum;
        self.sum_kld2 = sum.mul_add(sum, self.sum_kld2); // fused
        self.count += 1;
        if imax == imax_base {
            self.n_same_top += 1;
        }

        let p_base = (-nll_base).exp();
        let p = (-nll).exp();
        let p_diff = p - p_base;
        self.sum_p_diff += f64::from(p_diff);
        let p_diff2 = f64::from(p_diff * p_diff);
        self.sum_p_diff2 += p_diff2;
        self.sum_p_diff4 = p_diff2.mul_add(p_diff2, self.sum_p_diff4); // fused
        self.max_p_diff = cmax(self.max_p_diff, p_diff.abs());
        self.kld_values.push(sum as f32);
        self.p_diff_values.push(p_diff);
    }

    /// The statistics with the percentiles: sorts copies of every per-token value, so call
    /// it once, for the final report.
    pub fn summary(&self) -> KldSummary {
        let mut kld = self.kld_values.clone();
        let mut pd = self.p_diff_values.clone();
        kld.sort_by(f32::total_cmp);
        pd.sort_by(f32::total_cmp);
        KldSummary { kld_sorted: kld, p_diff_sorted: pd, ..self.progress() }
    }

    /// The statistics from the running sums alone (O(1); the sorted values are left empty,
    /// so this is not for [`KldSummary::report`]): the per-chunk progress line.
    pub fn progress(&self) -> KldSummary {
        let n = self.count;
        let log_ppl = mean_and_uncertainty(self.sum_nll, self.sum_nll2, n);
        let log_ppl_base = mean_and_uncertainty(self.sum_nll_base, self.sum_nll_base2, n);
        let cov = covariance(self.sum_nll, self.sum_nll_base, self.sum_nll_nll_base, n);
        let ppl = log_ppl.0.exp();
        let ppl_base = log_ppl_base.0.exp();
        let ratio_unc = (log_ppl.1 * log_ppl.1 + log_ppl_base.1 * log_ppl_base.1 - 2.0 * cov).sqrt();
        let mse = mean_and_uncertainty(self.sum_p_diff2, self.sum_p_diff4, n);
        let rms = mse.0.sqrt();
        let top = self.n_same_top as f64 / n as f64;
        KldSummary {
            count: n,
            ppl: (ppl, ppl * log_ppl.1),
            ppl_base: (ppl_base, ppl_base * log_ppl_base.1),
            log_ppl_cov: cov,
            cor: cov / (log_ppl.1 * log_ppl_base.1),
            ln_ppl_ratio: (log_ppl.0 - log_ppl_base.0, ratio_unc),
            kld: mean_and_uncertainty(self.sum_kld, self.sum_kld2, n),
            kld_sorted: vec![],
            p_diff: mean_and_uncertainty(self.sum_p_diff, self.sum_p_diff2, n),
            p_diff_sorted: vec![],
            rms_p_diff: (rms, 0.5 / rms * mse.1),
            same_top: (top, (top * (1.0 - top) / (n as f64 - 1.0)).sqrt()),
        }
    }
}

/// llama's `mean_and_uncertainty`: mean and the standard error of the mean (0 for ≤ 10 values).
pub fn mean_and_uncertainty(sum: f64, sum2: f64, count: usize) -> (f64, f64) {
    if count < 1 {
        return (0.0, 0.0);
    }
    let f = sum / count as f64;
    let df = sum2 / count as f64 - f * f;
    let df = if df > 0.0 && count > 10 { (df / (count as f64 - 1.0)).sqrt() } else { 0.0 };
    (f, df)
}

/// llama's `covariance` of the two means (0 for fewer than 10 values).
pub fn covariance(suma: f64, sumb: f64, sumab: f64, count: usize) -> f64 {
    if count < 10 {
        return 0.0;
    }
    let c = count as f64;
    (sumab / c - (suma / c) * (sumb / c)) / (c - 1.0)
}

/// llama's percentile of sorted values (float interpolation).
pub fn percentile(v: &[f32], fraction: f32) -> f32 {
    if fraction <= 0.0 {
        return v[0];
    }
    if fraction >= 1.0 {
        return v[v.len() - 1];
    }
    let mut p = fraction * (v.len() - 1) as f32;
    let ip = p as usize;
    p -= ip as f32;
    (1.0 - p) * v[ip] + p * v[(ip + 1).min(v.len() - 1)]
}

/// llama's median: mean of the two middle values for an even count.
pub fn median(v: &[f32]) -> f32 {
    let n = v.len();
    if n.is_multiple_of(2) { 0.5 * (v[n / 2] + v[n / 2 - 1]) } else { v[n / 2] }
}

#[derive(Clone, Debug)]
pub struct KldSummary {
    pub count: usize,
    pub ppl: (f64, f64),
    pub ppl_base: (f64, f64),
    pub log_ppl_cov: f64,
    pub cor: f64,
    pub ln_ppl_ratio: (f64, f64),
    pub kld: (f64, f64),
    pub kld_sorted: Vec<f32>,
    pub p_diff: (f64, f64),
    pub p_diff_sorted: Vec<f32>,
    pub rms_p_diff: (f64, f64),
    pub same_top: (f64, f64),
}

impl KldSummary {
    /// The final report in the reference perplexity tool's layout and number formats.
    pub fn report(&self) -> String {
        use std::fmt::Write as _;
        let mut s = String::new();
        let (k, d) = (&self.kld_sorted, &self.p_diff_sorted);
        let _ = writeln!(s, "====== Perplexity statistics ======");
        let _ = writeln!(s, "Mean PPL(Q)                   : {:10.6} ± {:10.6}", self.ppl.0, self.ppl.1);
        let _ = writeln!(s, "Mean PPL(base)                : {:10.6} ± {:10.6}", self.ppl_base.0, self.ppl_base.1);
        let _ = writeln!(s, "Cor(ln(PPL(Q)), ln(PPL(base))): {:6.2}%", 100.0 * self.cor);
        let _ = writeln!(s, "Mean ln(PPL(Q)/PPL(base))     : {:10.6} ± {:10.6}", self.ln_ppl_ratio.0, self.ln_ppl_ratio.1);
        let r = self.ln_ppl_ratio.0.exp();
        let _ = writeln!(s, "Mean PPL(Q)/PPL(base)         : {:10.6} ± {:10.6}", r, r * self.ln_ppl_ratio.1);
        let cov = self.ppl.0 * self.ppl_base.0 * self.log_ppl_cov;
        let diff_unc = (self.ppl.1 * self.ppl.1 + self.ppl_base.1 * self.ppl_base.1 - 2.0 * cov).sqrt();
        let _ = writeln!(s, "Mean PPL(Q)-PPL(base)         : {:10.6} ± {:10.6}", self.ppl.0 - self.ppl_base.0, diff_unc);
        let _ = writeln!(s, "\n====== KL divergence statistics ======");
        let _ = writeln!(s, "Mean    KLD: {:10.6} ± {:10.6}", self.kld.0, self.kld.1);
        let _ = writeln!(s, "Maximum KLD: {:10.6}", k[k.len() - 1]);
        for (name, f) in [("99.9%", 0.999f32), ("99.0%", 0.99), ("95.0%", 0.95), ("90.0%", 0.9)] {
            let _ = writeln!(s, "{name}   KLD: {:10.6}", percentile(k, f));
        }
        let _ = writeln!(s, "Median  KLD: {:10.6}", median(k));
        for (name, f) in [("10.0%", 0.1f32), (" 5.0%", 0.05), (" 1.0%", 0.01), (" 0.1%", 0.001)] {
            let _ = writeln!(s, "{name}   KLD: {:10.6}", percentile(k, f));
        }
        let _ = writeln!(s, "Minimum KLD: {:10.6}", k[0]);
        let _ = writeln!(s, "\n====== Token probability statistics ======");
        let _ = writeln!(s, "Mean    Δp: {:6.3} ± {:5.3} %", 100.0 * self.p_diff.0, 100.0 * self.p_diff.1);
        let _ = writeln!(s, "Maximum Δp: {:6.3}%", 100.0 * d[d.len() - 1]);
        for (name, f) in [("99.9%", 0.999f32), ("99.0%", 0.99), ("95.0%", 0.95), ("90.0%", 0.9), ("75.0%", 0.75)] {
            let _ = writeln!(s, "{name}   Δp: {:6.3}%", 100.0 * percentile(d, f));
        }
        let _ = writeln!(s, "Median  Δp: {:6.3}%", 100.0 * median(d));
        for (name, f) in [("25.0%", 0.25f32), ("10.0%", 0.1), (" 5.0%", 0.05), (" 1.0%", 0.01), (" 0.1%", 0.001)] {
            let _ = writeln!(s, "{name}   Δp: {:6.3}%", 100.0 * percentile(d, f));
        }
        let _ = writeln!(s, "Minimum Δp: {:6.3}%", 100.0 * d[0]);
        let _ = writeln!(s, "RMS Δp    : {:6.3} ± {:5.3} %", 100.0 * self.rms_p_diff.0, 100.0 * self.rms_p_diff.1);
        let _ = writeln!(s, "Same top p: {:6.3} ± {:5.3} %", 100.0 * self.same_top.0, 100.0 * self.same_top.1);
        s
    }
}

// ---------------------------------------------------------------------------------------------
// Exact (f64) comparison, possible only with an f32 base (our format)

/// log-softmax in f64.
pub fn log_softmax_f64(row: &[f32]) -> Vec<f64> {
    let max = row.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
    let s: f64 = row.iter().map(|&v| (f64::from(v) - max).exp()).sum();
    let lse = max + s.ln();
    row.iter().map(|&v| f64::from(v) - lse).collect()
}

/// KL(base || model) over the full vocabulary in f64, and top-1 agreement, from unquantised
/// rows: the reference the llama-style (u16 base, `p_base > e^-16` cut-off) figure approximates.
#[derive(Clone, Debug, Default)]
pub struct ExactKld {
    pub sum_kld: f64,
    pub sum_kld2: f64,
    pub values: Vec<f64>,
    pub n_same_top: usize,
    pub count: usize,
}

fn argmax(row: &[f32]) -> usize {
    let mut im = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[im] {
            im = i;
        }
    }
    im
}

impl ExactKld {
    pub fn add(&mut self, logits: &[f32], base: &[f32]) {
        let lq = log_softmax_f64(logits);
        let lb = log_softmax_f64(base);
        let k: f64 = lb.iter().zip(&lq).map(|(&b, &q)| b.exp() * (b - q)).sum();
        self.sum_kld += k;
        self.sum_kld2 += k * k;
        self.values.push(k);
        self.count += 1;
        if argmax(logits) == argmax(base) {
            self.n_same_top += 1;
        }
    }
    pub fn kld(&self) -> (f64, f64) {
        mean_and_uncertainty(self.sum_kld, self.sum_kld2, self.count)
    }
    /// `(p99, max)` of the per-token exact KLDs (`None` if empty).
    pub fn p99_and_max(&self) -> Option<(f64, f64)> {
        if self.values.is_empty() {
            return None;
        }
        let mut s = self.values.clone();
        s.sort_by(f64::total_cmp);
        let pos = 0.99 * (s.len() - 1) as f64;
        let i = pos as usize;
        let f = pos - i as f64;
        let p99 = if i + 1 < s.len() { s[i] * (1.0 - f) + s[i + 1] * f } else { s[i] };
        Some((p99, s[s.len() - 1]))
    }
    pub fn same_top(&self) -> f64 {
        self.n_same_top as f64 / self.count as f64
    }
}

// ---------------------------------------------------------------------------------------------
// PPL accumulation

#[derive(Clone, Copy, Debug, Default)]
pub struct Ppl {
    pub nll: f64,
    pub nll2: f64,
    pub count: usize,
}

impl Ppl {
    pub fn add(&mut self, v: f64) {
        self.nll += v;
        self.nll2 = v.mul_add(v, self.nll2); // fused in the binary
        self.count += 1;
    }
    /// Running PPL, as printed after each chunk (`[i]ppl,`).
    pub fn ppl(&self) -> f64 {
        (self.nll / self.count as f64).exp()
    }
    /// Final estimate: PPL and its uncertainty `PPL * sqrt(var(nll) / (count - 1))`
    /// (`None` when the variance is not positive, where llama prints an error).
    pub fn estimate(&self) -> (f64, Option<f64>) {
        let n = self.count as f64;
        let nll = self.nll / n;
        let ppl = nll.exp();
        let var = self.nll2 / n - nll * nll;
        (ppl, (var > 0.0).then(|| (var / (n - 1.0)).sqrt() * ppl))
    }
}

// ---------------------------------------------------------------------------------------------
// Logits files

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// The reference perplexity tool's base file: u16-coded log-probs.
    Coded,
    /// ours: raw f32 logits.
    Rx,
}

/// Header of a logits file. Both formats store the evaluation tokens of all chunks (the
/// original tokens, before any BOS replacement), then the scored rows chunk by chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub format: Format,
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub n_chunk: usize,
    pub tokens: Vec<u32>,
}

/// One chunk's scored rows.
#[derive(Clone, Debug, PartialEq)]
pub enum Rows {
    /// `scored × row_words(n_vocab)` words
    Coded(Vec<u16>),
    /// `scored × n_vocab` logits
    Logits(Vec<f32>),
}

fn io(e: std::io::Error) -> String {
    e.to_string()
}

fn u32_at(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

impl Header {
    pub fn write(&self, w: &mut impl Write) -> Result<(), String> {
        let n = |v: usize| u32::try_from(v).map_err(|_| format!("{v} does not fit the header"));
        let mut b = Vec::with_capacity(20 + 4 * self.tokens.len());
        b.extend_from_slice(match self.format {
            Format::Coded => CODED_MAGIC,
            Format::Rx => RX_MAGIC,
        });
        for v in [self.n_ctx, self.n_vocab, self.n_chunk] {
            b.extend_from_slice(&n(v)?.to_le_bytes());
        }
        for &t in &self.tokens {
            b.extend_from_slice(&t.to_le_bytes());
        }
        w.write_all(&b).map_err(io)
    }

    pub fn read(r: &mut impl Read) -> Result<Header, String> {
        let mut b = [0u8; 20];
        r.read_exact(&mut b).map_err(|e| format!("reading the header: {e}"))?;
        let format = match &b[..8] {
            m if m == CODED_MAGIC => Format::Coded,
            m if m == RX_MAGIC => Format::Rx,
            _ => return Err("not a logits file (magic is neither _logits_ nor RXLOGIT1)".into()),
        };
        let (n_ctx, n_vocab, n_chunk) = (u32_at(&b[8..]) as usize, u32_at(&b[12..]) as usize, u32_at(&b[16..]) as usize);
        if n_ctx < 4 || n_vocab == 0 || n_chunk == 0 || n_ctx.saturating_mul(n_chunk) > 1 << 30 {
            return Err(format!("implausible header: n_ctx {n_ctx}, n_vocab {n_vocab}, n_chunk {n_chunk}"));
        }
        let mut t = vec![0u8; 4 * n_ctx * n_chunk];
        r.read_exact(&mut t).map_err(|e| format!("reading the tokens: {e}"))?;
        let tokens = t.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        Ok(Header { format, n_ctx, n_vocab, n_chunk, tokens })
    }

    pub fn chunks(&self) -> Chunks {
        Chunks { n_ctx: self.n_ctx, n_chunk: self.n_chunk }
    }

    /// Read the next chunk's scored rows.
    pub fn read_rows(&self, r: &mut impl Read) -> Result<Rows, String> {
        let scored = self.chunks().scored();
        match self.format {
            Format::Coded => {
                let mut b = vec![0u8; 2 * scored * row_words(self.n_vocab)];
                r.read_exact(&mut b).map_err(|e| format!("reading log-probs: {e}"))?;
                Ok(Rows::Coded(b.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect()))
            }
            Format::Rx => {
                let mut b = vec![0u8; 4 * scored * self.n_vocab];
                r.read_exact(&mut b).map_err(|e| format!("reading logits: {e}"))?;
                Ok(Rows::Logits(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()))
            }
        }
    }
}

/// Append one chunk's coded rows (llama format).
pub fn write_coded(w: &mut impl Write, rows: &[u16]) -> Result<(), String> {
    let b: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    w.write_all(&b).map_err(io)
}

/// Append one chunk's logits (our format).
pub fn write_logits(w: &mut impl Write, rows: &[f32]) -> Result<(), String> {
    let b: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    w.write_all(&b).map_err(io)
}
