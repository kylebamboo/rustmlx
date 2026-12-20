//! Per-request `logit_bias` and token log-probability capture (`logprobs` / `top_logprobs` /
//! `n_probs`) shared by every sampling path (`radix::sample_one`: single-slot decode, batched
//! decode, prompt-lookup and MTP speculative verification).
//!
//! Semantics (documented in `docs/SERVE_REFERENCE.md`):
//! - `logit_bias` is added to the raw model logits before grammar masking and the sampler chain,
//!   so it shapes the distribution every path (including speculative verification) samples from.
//! - Reported log-probabilities are `log_softmax(logits + logit_bias)` restricted to the tokens the
//!   active grammar allows (masked tokens are excluded and the rest renormalized; a grammar-forced
//!   token therefore reports `0.0`). They are taken *before* the sampler chain: temperature,
//!   penalties and truncation samplers (`top_k` / `top_p` / `min_p` / ...) are not applied, which
//!   matches OpenAI's model-distribution semantics and llama.cpp's default
//!   `post_sampling_probs: false`.

use crate::grammar::HostMaskStep;
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, Result};
use std::fmt::Write as _;

/// Maximum `top_logprobs` / `logprobs` / `n_probs` alternatives per token (OpenAI limit).
pub const MAX_TOP_LOGPROBS: usize = 20;

/// Log-probability of one generated token plus its `top` alternatives (`(token_id, logprob)`,
/// most likely first).
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub id: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

#[derive(Clone, Debug, Default)]
enum Capture {
    #[default]
    None,
    Dense,
    Sparse,
}

/// Request-level sampling extensions plus the per-step capture scratch they need.
#[derive(Clone, Debug, Default)]
pub struct SampleExt {
    /// Sparse `(token_id, bias)` additive logit bias.
    pub logit_bias: Vec<(u32, f32)>,
    /// `Some(n)`: record each generated token's logprob with `n` top alternatives.
    pub n_probs: Option<usize>,
    capture: Capture,
    dense: Vec<f32>,
    sparse: Vec<(u32, f32)>,
    pending: Option<TokenLogprob>,
}

impl SampleExt {
    /// Whether any extension is requested (disables the GPU batched pre-sample fast path).
    pub fn is_active(&self) -> bool {
        !self.logit_bias.is_empty() || self.n_probs.is_some()
    }

    /// Return `logits + logit_bias` as a host-resident f32 row, or `None` when no bias is set.
    pub(super) fn biased(&self, logits: &Array) -> Result<Option<Array>> {
        if self.logit_bias.is_empty() {
            return Ok(None);
        }
        let mut row = logits.to_vec()?;
        for &(id, b) in &self.logit_bias {
            if let Some(v) = row.get_mut(id as usize) {
                *v += b;
            }
        }
        Array::from_slice(&row, logits.shape(), Device::Cpu).map(Some)
    }

    /// Snapshot the (already biased) unmasked row before the sampler chain mutates anything.
    pub(super) fn capture_logits(&mut self, logits: &Array) -> Result<()> {
        if self.n_probs.is_none() {
            return Ok(());
        }
        self.dense.clear();
        logits.read_f32_into(&mut self.dense)?;
        self.capture = Capture::Dense;
        Ok(())
    }

    /// Snapshot a grammar mask step (`Masked` / `Sparse`; `Forced` and `Dormant` need nothing).
    pub(super) fn capture_mask(&mut self, step: &HostMaskStep<'_>) {
        if self.n_probs.is_none() {
            return;
        }
        match step {
            HostMaskStep::Masked(row) => {
                self.dense.clear();
                self.dense.extend_from_slice(row);
                self.capture = Capture::Dense;
            }
            HostMaskStep::Sparse(pairs) => {
                self.sparse.clear();
                self.sparse.extend_from_slice(pairs);
                self.capture = Capture::Sparse;
            }
            HostMaskStep::Forced(_) | HostMaskStep::Dormant => self.capture = Capture::None,
        }
    }

    /// Finalize the captured distribution for the sampled token `tok` (a step without a capture,
    /// such as a grammar-forced token, reports probability `1`).
    pub(super) fn record(&mut self, tok: u32) {
        let Some(n) = self.n_probs else { return };
        let capture = std::mem::take(&mut self.capture);
        self.pending = Some(match capture {
            Capture::None => forced_logprob(tok, n),
            Capture::Dense => {
                let it = self.dense.iter().enumerate().map(|(i, &v)| (i as u32, v));
                dist_logprob(it, tok, n)
            }
            Capture::Sparse => dist_logprob(self.sparse.iter().copied(), tok, n),
        });
    }

    /// Take the logprob for the token being emitted (`stopped_by_token` EOS tokens are not
    /// reported). Tokens emitted without sampling (grammar forced-run fast-forward) are forced
    /// under the grammar, so they report `0.0`.
    pub(super) fn take_for_emit(&mut self, tok: u32, stopped_by_token: bool) -> Vec<TokenLogprob> {
        let pending = self.pending.take();
        let Some(n) = self.n_probs.filter(|_| !stopped_by_token) else {
            return Vec::new();
        };
        vec![pending.filter(|p| p.id == tok).unwrap_or_else(|| forced_logprob(tok, n))]
    }
}

fn forced_logprob(tok: u32, n: usize) -> TokenLogprob {
    TokenLogprob { id: tok, logprob: 0.0, top: if n > 0 { vec![(tok, 0.0)] } else { Vec::new() } }
}

/// `log_softmax` over the finite entries of `(id, logit)` pairs: the sampled token's logprob plus
/// the `n` most likely alternatives (ties broken by lower token id).
fn dist_logprob(pairs: impl Iterator<Item = (u32, f32)> + Clone, tok: u32, n: usize) -> TokenLogprob {
    let max = pairs.clone().map(|(_, v)| v).filter(|v| v.is_finite()).fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return forced_logprob(tok, n);
    }
    let sum: f64 = pairs.clone().filter(|(_, v)| v.is_finite()).map(|(_, v)| f64::from(v - max).exp()).sum();
    let lse = f64::from(max) + sum.ln();
    let lp = |v: f32| -> f32 { if v.is_finite() { (f64::from(v) - lse) as f32 } else { f32::NEG_INFINITY } };
    let mut tok_lp = f32::NEG_INFINITY;
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(n + 1);
    for (id, v) in pairs {
        if id == tok {
            tok_lp = lp(v);
        }
        if n == 0 || !v.is_finite() {
            continue;
        }
        let better = |o: &(u32, f32)| v > o.1 || (v == o.1 && id < o.0);
        if top.len() < n || top.last().is_some_and(better) {
            let pos = top.iter().position(better).unwrap_or(top.len());
            top.insert(pos, (id, v));
            top.truncate(n);
        }
    }
    for e in &mut top {
        e.1 = lp(e.1);
    }
    TokenLogprob { id: tok, logprob: tok_lp, top }
}

/// Which response shapes a request asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LogprobOutput {
    /// OpenAI chat `choices[].logprobs.content[]`.
    pub chat: bool,
    /// OpenAI legacy completions `choices[].logprobs.{tokens,token_logprobs,top_logprobs,text_offset}`.
    pub legacy: bool,
    /// llama.cpp `/completion` `completion_probabilities[]` (`n_probs`).
    pub llama: bool,
}

impl LogprobOutput {
    pub fn any(self) -> bool {
        self.chat || self.legacy || self.llama
    }
}

type ApiErr = (u16, &'static str, String);

fn bad(m: String) -> ApiErr {
    (400, "invalid_request_error", m)
}

fn parse_count(v: &Json, key: &str) -> std::result::Result<usize, ApiErr> {
    let n = v
        .as_u64()
        .ok_or_else(|| bad(format!("\"{key}\" must be an integer in 0..={MAX_TOP_LOGPROBS}")))?;
    usize::try_from(n)
        .ok()
        .filter(|&n| n <= MAX_TOP_LOGPROBS)
        .ok_or_else(|| bad(format!("\"{key}\" must be an integer in 0..={MAX_TOP_LOGPROBS}")))
}

fn present<'a>(root: &'a Json, key: &str) -> Option<&'a Json> {
    root.get(key).filter(|v| !v.is_null())
}

/// Parse `logit_bias`, `logprobs` / `top_logprobs` (chat), `logprobs: N` (legacy completions) and
/// `n_probs` (llama.cpp) for one request.
pub(crate) fn parse_sample_ext(
    root: &Json,
    chat: bool,
    vocab_size: usize,
) -> std::result::Result<(SampleExt, LogprobOutput), ApiErr> {
    let mut ext = SampleExt { logit_bias: parse_logit_bias(root, vocab_size)?, ..SampleExt::default() };
    let mut out = LogprobOutput::default();
    if present(root, "post_sampling_probs").and_then(Json::as_bool) == Some(true) {
        return Err(bad("\"post_sampling_probs\": true is not supported; logprobs are reported pre-sampler-chain".into()));
    }
    if chat {
        let want = match present(root, "logprobs") {
            None => false,
            Some(v) => v.as_bool().ok_or_else(|| bad("\"logprobs\" must be a boolean".into()))?,
        };
        let top = present(root, "top_logprobs").map(|v| parse_count(v, "top_logprobs")).transpose()?;
        if top.is_some() && !want {
            return Err(bad("\"top_logprobs\" requires \"logprobs\": true".into()));
        }
        if want {
            ext.n_probs = Some(top.unwrap_or(0));
            out.chat = true;
        }
    } else if let Some(v) = present(root, "logprobs") {
        let n = match v.as_bool() {
            Some(false) => None,
            Some(true) => Some(0),
            None => Some(parse_count(v, "logprobs")?),
        };
        if let Some(n) = n {
            ext.n_probs = Some(n);
            out.legacy = true;
        }
    }
    if let Some(v) = present(root, "n_probs") {
        let n = parse_count(v, "n_probs")?;
        if n > 0 {
            ext.n_probs = Some(ext.n_probs.map_or(n, |m| m.max(n)));
            out.llama = true;
        }
    }
    Ok((ext, out))
}

fn parse_logit_bias(root: &Json, vocab_size: usize) -> std::result::Result<Vec<(u32, f32)>, ApiErr> {
    let Some(lb) = present(root, "logit_bias") else { return Ok(Vec::new()) };
    let mut entries: Vec<(u32, f32)> = Vec::new();
    let mut push = |id_text: String, id: Option<u64>, val: &Json| -> std::result::Result<(), ApiErr> {
        let id = id
            .and_then(|i| u32::try_from(i).ok())
            .filter(|&i| (i as usize) < vocab_size)
            .ok_or_else(|| bad(format!("\"logit_bias\" key {id_text} is not a token id in 0..{vocab_size}")))?;
        let b = val
            .as_f64()
            .filter(|b| (-100.0..=100.0).contains(b))
            .ok_or_else(|| bad(format!("\"logit_bias\" value for token {id} must be a number in [-100, 100]")))?;
        match entries.iter_mut().find(|e| e.0 == id) {
            Some(e) => e.1 = b as f32,
            None => entries.push((id, b as f32)),
        }
        Ok(())
    };
    match lb {
        Json::Object(map) => {
            for (k, v) in map {
                push(format!("{k:?}"), k.trim().parse::<u64>().ok(), v)?;
            }
        }
        Json::Array(items) => {
            for item in items {
                let pair = item.as_array().filter(|p| p.len() == 2).ok_or_else(|| {
                    bad("\"logit_bias\" array entries must be [token_id, bias] pairs".into())
                })?;
                push(pair[0].to_json(), pair[0].as_u64(), &pair[1])?;
            }
        }
        _ => return Err(bad("\"logit_bias\" must be an object mapping token ids to biases".into())),
    }
    Ok(entries)
}

/// JSON-safe logprob number (`-inf` -> `-9999.0`, OpenAI's floor for vanishing probabilities).
fn num(v: f32) -> String {
    if v.is_finite() { format!("{v}") } else { "-9999.0".into() }
}

fn piece_bytes(tok: &Tokenizer, id: u32) -> Vec<u8> {
    tok.token_piece_bytes(id, false).unwrap_or_default()
}

fn piece_text(tok: &Tokenizer, id: u32) -> String {
    String::from_utf8_lossy(&piece_bytes(tok, id)).into_owned()
}

fn bytes_json(b: &[u8]) -> String {
    let items: Vec<String> = b.iter().map(u8::to_string).collect();
    format!("[{}]", items.join(","))
}

fn chat_entry(tok: &Tokenizer, id: u32, lp: f32) -> String {
    format!(
        "\"token\":{},\"logprob\":{},\"bytes\":{}",
        super::chat::json_quote(&piece_text(tok, id)),
        num(lp),
        bytes_json(&piece_bytes(tok, id))
    )
}

/// OpenAI chat `{"content":[...]}` logprobs object.
pub(crate) fn chat_logprobs_json(tok: &Tokenizer, lps: &[TokenLogprob]) -> String {
    let mut s = String::from("{\"content\":[");
    for (i, t) in lps.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let tops: Vec<String> = t.top.iter().map(|&(id, lp)| format!("{{{}}}", chat_entry(tok, id, lp))).collect();
        let _ = write!(s, "{{{},\"top_logprobs\":[{}]}}", chat_entry(tok, t.id, t.logprob), tops.join(","));
    }
    s.push_str("],\"refusal\":null}");
    s
}

/// OpenAI legacy completions logprobs object; `text_offset` counts characters from
/// `base_offset` (the length of the text already returned in earlier chunks).
pub(crate) fn legacy_logprobs_json(tok: &Tokenizer, lps: &[TokenLogprob], base_offset: &mut usize) -> String {
    let (mut tokens, mut lp, mut tops, mut offs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for t in lps {
        let text = piece_text(tok, t.id);
        offs.push(base_offset.to_string());
        *base_offset += text.chars().count();
        tokens.push(super::chat::json_quote(&text));
        lp.push(num(t.logprob));
        let mut obj = Vec::with_capacity(t.top.len());
        for &(id, l) in &t.top {
            let key = super::chat::json_quote(&piece_text(tok, id));
            if !obj.iter().any(|e: &String| e.starts_with(&format!("{key}:"))) {
                obj.push(format!("{key}:{}", num(l)));
            }
        }
        tops.push(format!("{{{}}}", obj.join(",")));
    }
    format!(
        "{{\"tokens\":[{}],\"token_logprobs\":[{}],\"top_logprobs\":[{}],\"text_offset\":[{}]}}",
        tokens.join(","),
        lp.join(","),
        tops.join(","),
        offs.join(",")
    )
}

fn llama_entry(tok: &Tokenizer, id: u32, lp: f32) -> String {
    format!("\"id\":{id},{}", chat_entry(tok, id, lp))
}

/// llama.cpp `/completion` `completion_probabilities` array.
pub(crate) fn llama_probs_json(tok: &Tokenizer, lps: &[TokenLogprob]) -> String {
    let items: Vec<String> = lps
        .iter()
        .map(|t| {
            let tops: Vec<String> = t.top.iter().map(|&(id, lp)| format!("{{{}}}", llama_entry(tok, id, lp))).collect();
            format!("{{{},\"top_logprobs\":[{}]}}", llama_entry(tok, t.id, t.logprob), tops.join(","))
        })
        .collect();
    format!("[{}]", items.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dist_logprob_is_log_softmax_over_finite_entries() {
        let row = [1.0f32, 3.0, f32::NEG_INFINITY, 2.0];
        let pairs = row.iter().enumerate().map(|(i, &v)| (i as u32, v));
        let t = dist_logprob(pairs, 3, 2);
        let lse = (1f64.exp() + 3f64.exp() + 2f64.exp()).ln();
        assert!((f64::from(t.logprob) - (2.0 - lse)).abs() < 1e-6);
        assert_eq!(t.top.iter().map(|e| e.0).collect::<Vec<_>>(), vec![1, 3]);
        assert!((f64::from(t.top[0].1) - (3.0 - lse)).abs() < 1e-6);
        let masked = dist_logprob(row.iter().enumerate().map(|(i, &v)| (i as u32, v)), 2, 0);
        assert_eq!(masked.logprob, f32::NEG_INFINITY);
        assert!(masked.top.is_empty());
    }

    #[test]
    fn take_for_emit_reports_forced_tokens_and_skips_eos() {
        let mut ext = SampleExt { n_probs: Some(1), ..SampleExt::default() };
        assert_eq!(ext.take_for_emit(7, false), vec![TokenLogprob { id: 7, logprob: 0.0, top: vec![(7, 0.0)] }]);
        ext.record(9);
        assert!(ext.take_for_emit(9, true).is_empty());
        assert!(ext.pending.is_none());
        assert!(SampleExt::default().take_for_emit(1, false).is_empty());
    }

    #[test]
    fn logit_bias_parses_object_and_pair_forms_with_range_checks() {
        let j = crate::json::parse(r#"{"logit_bias":{"5":-100,"7":2.5}}"#).unwrap_or(Json::Null);
        let (ext, out) = parse_sample_ext(&j, true, 10).unwrap_or_default();
        assert_eq!(ext.logit_bias, vec![(5, -100.0), (7, 2.5)]);
        assert!(!out.any());
        let j = crate::json::parse(r#"{"logit_bias":[[3,1]],"logprobs":2,"n_probs":4}"#).unwrap_or(Json::Null);
        let (ext, out) = parse_sample_ext(&j, false, 10).unwrap_or_default();
        assert_eq!((ext.logit_bias, ext.n_probs, out.legacy, out.llama), (vec![(3, 1.0)], Some(4), true, true));
        for bad_req in [r#"{"logit_bias":{"10":1}}"#, r#"{"logit_bias":{"1":101}}"#, r#"{"logit_bias":{"x":1}}"#,
            r#"{"top_logprobs":2}"#, r#"{"logprobs":true,"top_logprobs":21}"#] {
            let j = crate::json::parse(bad_req).unwrap_or(Json::Null);
            assert!(parse_sample_ext(&j, true, 10).is_err(), "{bad_req}");
        }
    }
}
