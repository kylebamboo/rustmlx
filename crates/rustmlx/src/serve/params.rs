//! OpenAI + reference-server generation & sampler parameter parsing (`POST /v1/chat/completions`
//! and `POST /v1/completions`).

use super::engine::SharedScheduler;
use crate::json::Json;
use crate::random::SamplerChainParams;

pub(crate) struct ParsedGenOpts {
    pub params: SamplerChainParams,
    pub custom_dry_breakers: bool,
    pub seed: u64,
    pub max_tokens: usize,
    pub stream: bool,
    pub include_usage: bool,
    pub stop_strings: Vec<String>,
    pub split_reasoning: bool,
    pub cache_prompt: bool,
    pub cache_prefix_tokens: Option<usize>,
    pub grammar: Option<crate::grammar::Grammar>,
    /// The request's LoRA adapter set (`lora: [{id, scale}]`, else the global scales).
    pub lora: super::lora_set::AdapterSetKey,
}

fn parse_f32_opt(
    root: &Json,
    keys: &[&str],
) -> std::result::Result<Option<f32>, (u16, &'static str, String)> {
    for &k in keys {
        if let Some(v) = root.get(k).filter(|v| !v.is_null()) {
            let f = v.as_f64().ok_or_else(|| {
                (400u16, "invalid_request_error", format!("{k:?} must be a number"))
            })?;
            return Ok(Some(f as f32));
        }
    }
    Ok(None)
}

fn parse_usize_opt(
    root: &Json,
    keys: &[&str],
) -> std::result::Result<Option<usize>, (u16, &'static str, String)> {
    for &k in keys {
        if let Some(v) = root.get(k).filter(|v| !v.is_null()) {
            let u = v.as_u64().ok_or_else(|| {
                (400u16, "invalid_request_error", format!("{k:?} must be a non-negative integer"))
            })?;
            let n = usize::try_from(u).map_err(|_| {
                (400u16, "invalid_request_error", format!("{k:?} integer overflow"))
            })?;
            return Ok(Some(n));
        }
    }
    Ok(None)
}

fn parse_i32_opt(
    root: &Json,
    keys: &[&str],
) -> std::result::Result<Option<i32>, (u16, &'static str, String)> {
    for &k in keys {
        if let Some(v) = root.get(k).filter(|v| !v.is_null()) {
            if let Some(u) = v.as_u64() {
                let n = i32::try_from(u).map_err(|_| {
                    (400u16, "invalid_request_error", format!("{k:?} exceeds i32::MAX"))
                })?;
                return Ok(Some(n));
            }
            if let Some(f) = v.as_f64()
                && f.is_finite()
                && f.fract() == 0.0
                && f >= (i32::MIN as f64)
                && f <= (i32::MAX as f64)
            {
                return Ok(Some(f as i32));
            }
            return Err((400u16, "invalid_request_error", format!("{k:?} must be a 32-bit integer")));
        }
    }
    Ok(None)
}

pub(crate) fn parse_gen_opts(
    root: &Json,
    sched: &SharedScheduler,
) -> std::result::Result<ParsedGenOpts, (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let mut params = SamplerChainParams::default();

    if let Some(t) = parse_f32_opt(root, &["temperature"])? {
        params.temperature = t;
    }
    if let Some(p) = parse_f32_opt(root, &["top_p"])? {
        params.top_p = p;
    }
    if let Some(k) = parse_usize_opt(root, &["top_k"])? {
        params.top_k = k;
    }
    if let Some(mk) = parse_usize_opt(root, &["min_keep"])? {
        params.min_keep = mk;
    }
    if let Some(mp) = parse_f32_opt(root, &["min_p"])? {
        params.min_p = mp;
    }
    if let Some(ns) = parse_f32_opt(root, &["top_n_sigma"])? {
        params.top_n_sigma = ns;
    }
    if let Some(tp) = parse_f32_opt(root, &["typical_p"])? {
        params.typical_p = tp;
    }
    if let Some(xp) = parse_f32_opt(root, &["xtc_probability"])? {
        params.xtc_probability = xp;
    }
    if let Some(xt) = parse_f32_opt(root, &["xtc_threshold"])? {
        params.xtc_threshold = xt;
    }
    if let Some(rp) = parse_f32_opt(root, &["repeat_penalty"])? {
        params.repeat_penalty = rp;
    }
    if let Some(rn) = parse_i32_opt(root, &["repeat_last_n"])? {
        params.repeat_last_n = rn;
    }
    if let Some(fp) = parse_f32_opt(root, &["frequency_penalty"])? {
        params.frequency_penalty = fp;
    }
    if let Some(pp) = parse_f32_opt(root, &["presence_penalty"])? {
        params.presence_penalty = pp;
    }
    if let Some(dm) = parse_f32_opt(root, &["dry_multiplier"])? {
        params.dry_multiplier = dm;
    }
    if let Some(db) = parse_f32_opt(root, &["dry_base"])? {
        params.dry_base = db;
    }
    if let Some(da) = parse_usize_opt(root, &["dry_allowed_length"])? {
        params.dry_allowed_length = da;
    }
    if let Some(dn) = parse_i32_opt(root, &["dry_penalty_last_n"])? {
        params.dry_penalty_last_n = dn;
    }
    let mut custom_dry_breakers = false;
    if let Some(sb) = root.get("dry_sequence_breakers").filter(|v| !v.is_null()) {
        let arr = sb
            .as_array()
            .ok_or_else(|| bad("\"dry_sequence_breakers\" must be an array of strings".into()))?;
        let mut list = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item
                .as_str()
                .ok_or_else(|| bad("\"dry_sequence_breakers\" entries must be strings".into()))?;
            list.push(s.to_string());
        }
        params.dry_sequence_breakers = list;
        custom_dry_breakers = true;
    }
    if let Some(m) = parse_usize_opt(root, &["mirostat"])? {
        params.mirostat = u8::try_from(m).unwrap_or(u8::MAX);
    }
    if let Some(tau) = parse_f32_opt(root, &["mirostat_tau"])? {
        params.mirostat_tau = tau;
    }
    if let Some(eta) = parse_f32_opt(root, &["mirostat_eta"])? {
        params.mirostat_eta = eta;
    }
    params.validate().map_err(bad)?;

    let seed = match root.get("seed").filter(|v| !v.is_null()) {
        None => 0,
        Some(v) => v
            .as_u64()
            .or_else(|| {
                v.as_f64()
                    .filter(|&f| {
                        f.is_finite()
                            && f.fract() == 0.0
                            && f >= (i64::MIN as f64)
                            && f < 9_223_372_036_854_775_808.0
                    })
                    .map(|f| (f as i64) as u64)
            })
            .ok_or_else(|| bad("\"seed\" must be a 64-bit integer".into()))?,
    };
    let (max_key, max_val) = if let Some(v) = root.get("max_tokens").filter(|v| !v.is_null()) {
        ("max_tokens", Some(v))
    } else if let Some(v) = root.get("max_completion_tokens").filter(|v| !v.is_null()) {
        ("max_completion_tokens", Some(v))
    } else if let Some(v) = root.get("n_predict").filter(|v| !v.is_null()) {
        ("n_predict", Some(v))
    } else {
        ("max_tokens", None)
    };
    let max_tokens = match max_val {
        None => sched.default_max_tokens,
        Some(v) => {
            if let Some(u) = v.as_u64() {
                usize::try_from(u).unwrap_or(sched.ctx_size)
            } else if max_key == "n_predict" && v.as_f64() == Some(-1.0) {
                sched.ctx_size
            } else {
                return Err(bad(format!("\"{max_key}\" must be a non-negative integer")));
            }
        }
    };
    let stream = match root.get("stream").filter(|v| !v.is_null()) {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| bad("\"stream\" must be a boolean".into()))?,
    };
    let include_usage = match root
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .filter(|v| !v.is_null())
    {
        None => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| bad("\"stream_options.include_usage\" must be a boolean".into()))?,
    };

    let mut stop_strings = Vec::new();
    if let Some(st) = root.get("stop").filter(|v| !v.is_null()) {
        match st {
            Json::String(s) => stop_strings.push(s.clone()),
            Json::Array(arr) => {
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or_else(|| bad("\"stop\" array entries must be strings".into()))?;
                    stop_strings.push(s.to_string());
                }
            }
            _ => return Err(bad("\"stop\" must be a string or array of strings".into())),
        }
    }

    let split_reasoning = match root.get("reasoning_format").and_then(Json::as_str) {
        Some("none") => false,
        Some("deepseek" | "auto") => true,
        Some(other) => {
            return Err(bad(format!(
                "unsupported reasoning_format {other:?} (expected \"deepseek\" or \"none\")"
            )));
        }
        None => sched.reasoning_split,
    };

    let cache_prompt = match root.get("cache_prompt").filter(|v| !v.is_null()) {
        None => true,
        Some(v) => v.as_bool().ok_or_else(|| bad("\"cache_prompt\" must be a boolean".into()))?,
    };
    let cache_prefix_tokens = match root.get("cache_prefix_tokens").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| bad("\"cache_prefix_tokens\" must be a non-negative integer".into()))?;
            let n = usize::try_from(n).map_err(|_| bad("\"cache_prefix_tokens\" overflow".into()))?;
            (n > 0).then_some(n)
        }
    };

    let grammar = parse_response_grammar(root)?;

    Ok(ParsedGenOpts {
        params,
        custom_dry_breakers,
        seed,
        max_tokens,
        stream,
        include_usage,
        stop_strings,
        split_reasoning,
        cache_prompt,
        cache_prefix_tokens,
        grammar,
        lora: sched.lora.request_key(root)?,
    })
}

fn parse_response_grammar(
    root: &Json,
) -> std::result::Result<Option<crate::grammar::Grammar>, (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    if let Some(g_val) = root.get("grammar").filter(|v| !v.is_null()) {
        let g_str = g_val
            .as_str()
            .ok_or_else(|| bad("\"grammar\" must be a GBNF string".into()))?;
        let compiled =
            crate::grammar::cached_compile_gbnf(g_str).map_err(|e| bad(e.to_string()))?;
        return Ok(Some(compiled));
    }
    if let Some(js_val) = root.get("json_schema").filter(|v| !v.is_null()) {
        let compiled =
            crate::grammar::cached_compile_json_schema(js_val).map_err(|e| bad(e.to_string()))?;
        return Ok(Some(compiled));
    }
    let Some(rf) = root.get("response_format").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if let Some(s) = rf.as_str() {
        return match s {
            "json" | "json_object" => crate::grammar::cached_compile_json_object_grammar()
                .map(Some)
                .map_err(|e| bad(e.to_string())),
            "text" => Ok(None),
            other => Err(bad(format!("unsupported response_format {other:?}"))),
        };
    }
    let ty = rf
        .get("type")
        .and_then(Json::as_str)
        .ok_or_else(|| bad("\"response_format.type\" must be a string".into()))?;
    match ty {
        "text" => Ok(None),
        "json_object" => {
            if let Some(sch) = rf.get("schema").filter(|v| !v.is_null()) {
                let compiled = crate::grammar::cached_compile_json_schema(sch)
                    .map_err(|e| bad(e.to_string()))?;
                Ok(Some(compiled))
            } else {
                crate::grammar::cached_compile_json_object_grammar()
                    .map(Some)
                    .map_err(|e| bad(e.to_string()))
            }
        }
        "json_schema" => {
            let js_obj = rf.get("json_schema").unwrap_or(rf);
            let schema = js_obj
                .get("schema")
                .ok_or_else(|| bad("\"response_format.json_schema.schema\" is required".into()))?;
            let compiled = crate::grammar::cached_compile_json_schema(schema)
                .map_err(|e| bad(e.to_string()))?;
            Ok(Some(compiled))
        }
        other => Err(bad(format!(
            "unsupported response_format.type {other:?} (expected \"text\", \"json_object\", or \"json_schema\")"
        ))),
    }
}
