//! The tokenizer metadata: the pre-tokenizer fingerprint (`tokenizer.ggml.pre`), added
//! tokens, and `tokenizer_metadata` / `special_vocab` (`_set_vocab_gpt2` + `SpecialVocab`).

use super::{HfArch, ferr, read_json, read_json_opt, unsup};
use crate::gguf::{ArrayValue, Value};
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};
use std::path::Path;

// ---- tokenizer ---------------------------------------------------------------------------

/// The converter's pre-tokenizer check text (`get_vocab_base_pre`).
const CHKTXT: &str = "\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n🚀 (normal) 😶\u{200d}🌫️ (multiple emojis concatenated) ✅ 🦙🦙 3 33 333 3333 33333 333333 3333333 33333333 3.3 3..3 3...3 កាន់តែពិសេសអាច😁 ?我想在apple工作1314151天～ ------======= нещо на Български ''''''```````\"\"\"\"......!!!!!!?????? I've been 'told he's there, 'RE you sure? 'M not sure I'll make it, 'D you like some tea? We'Ve a'lL";

/// Fingerprints of the supported families (`conversion/base.py` `get_vocab_base_pre`).
const PRE_HASHES: [(&str, &str); 7] = [
    ("0ef9807a4087ebef797fc749390439009c3b9eda9ad1a097abbe738f486c01e5", "llama-bpe"),
    ("e636dc30a262dcc0d8c323492e32ae2b70728f4df7dfe9737d9f920a282b8aea", "qwen2"),
    ("d4540891389ea895b53b399da6ac824becc30f2fba0e9ddbb98f92e55ca0e97c", "qwen2"),
    ("6e040dfe72e4b85855588c53acf4909ac4e98e55bc3a33cd7db499180dc42a78", "qwen2"),
    ("d30d75d9059f1aa2c19359de71047b3ae408c70875e8a3ccf8c5fba56c9d8af4", "qwen35"),
    ("b3f499bb4255f8ca19fccd664443283318f2fd2414d5e0b040fbdd0cc195d6c5", "deepseek-r1-qwen"),
    ("0e9433cbbb161f89e264eb32e8e64bfe69e834973ffca5d41d3948a604a3e2a3", "pixtral"),
];

/// The converter's fingerprint of a tokenizer: SHA-256 of Python's `str()` of the token ids
/// of [`CHKTXT`] (encoded with special tokens, as `tokenizer.encode` does by default).
pub fn pre_tokenizer_hash(tok: &Tokenizer) -> Result<String> {
    let ids = tok.encode(CHKTXT, true)?;
    let repr = format!("[{}]", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(", "));
    Ok(crate::sha256::sha256_hex(repr.as_bytes()))
}

/// `does_token_look_special`.
fn looks_special(t: &str) -> bool {
    matches!(t, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (t.starts_with("<|") && t.ends_with("|>"))
        || (t.starts_with("<｜") && t.ends_with("｜>"))
        || (t.starts_with("<unused") && t.ends_with('>'))
}

struct AddedTok {
    id: u32,
    content: String,
    special: bool,
    normalized: bool,
}

/// The tokenizer the converter fingerprints, `AutoTokenizer.from_pretrained(dir)`: transformers
/// (4.57.6, `PreTrainedTokenizerFast.__init__`) takes `add_prefix_space` from
/// `tokenizer_config.json` (default false) and, when the top-level pre-tokenizer's state has an
/// `add_prefix_space` that differs, rebuilds it with that value. So a top-level ByteLevel with
/// `add_prefix_space: true` loses its prefix space unless the config also sets it; a `Sequence`
/// (no top-level key) keeps its nested ByteLevel's flag. A non-boolean config value makes the
/// rebuild fail, which transformers ignores. `tokenizers` itself (and [`Tokenizer::from_file`])
/// keeps the tokenizer.json flag.
fn converter_tokenizer(tj: &Json, tokenizer_config: Option<&Json>) -> Result<Tokenizer> {
    let want = match tokenizer_config.and_then(|t| t.get("add_prefix_space")) {
        None => Some(false),
        Some(v) => v.as_bool(),
    };
    let mut tj = tj.clone();
    if let Some(want) = want
        && let Json::Object(o) = &mut tj
        && let Some((_, Json::Object(pt))) = o.iter_mut().find(|(k, _)| k == "pre_tokenizer")
        && let Some((_, v)) = pt.iter_mut().find(|(k, _)| k == "add_prefix_space")
    {
        *v = Json::Bool(want);
    }
    if let Some(pp) = llama_fast_post_processor(&tj, tokenizer_config)?
        && let Json::Object(o) = &mut tj
    {
        match o.iter_mut().find(|(k, _)| k == "post_processor") {
            Some((_, v)) => *v = pp,
            None => o.push(("post_processor".into(), pp)),
        }
    }
    Tokenizer::from_json(&tj)
}

/// The post-processor transformers (4.57.6) installs when `tokenizer_config.json` names
/// `LlamaTokenizerFast` (as DeepSeek-R1-Distill-Qwen does): `update_post_processor` replaces
/// tokenizer.json's with a template that adds the bos (`add_bos_token`, default true) and eos
/// (`add_eos_token`, default false), so the fingerprinted encoding starts with the bos. `None`
/// for any other tokenizer class. The class also adds a default `"<unk>"` token, which changes
/// the vocabulary; only an explicit `unk_token` of null or an existing token is accepted.
fn llama_fast_post_processor(tj: &Json, tokenizer_config: Option<&Json>) -> Result<Option<Json>> {
    let Some(tc) = tokenizer_config.filter(|t| t.get("tokenizer_class").and_then(Json::as_str) == Some("LlamaTokenizerFast")) else {
        return Ok(None);
    };
    let content = |k: &str| -> Option<String> {
        let e = tc.get(k)?;
        e.as_str().map(str::to_string).or_else(|| e.get("content").and_then(Json::as_str).map(str::to_string))
    };
    let id_of = |t: &str| -> Option<u64> {
        let added = tj.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]);
        added.iter().find(|a| a.get("content").and_then(Json::as_str) == Some(t)).and_then(|a| a.get("id")).and_then(Json::as_u64).or_else(|| tj.get("model")?.get("vocab")?.get(t)?.as_u64())
    };
    match tc.get("unk_token") {
        Some(Json::Null) => {}
        Some(_) if content("unk_token").is_some_and(|u| id_of(&u).is_some()) => {}
        _ => return Err(unsup("tokenizer_class LlamaTokenizerFast without an unk_token that is null or in the vocabulary (transformers would add \"<unk>\")")),
    }
    let flag = |k: &str, default: bool| -> Result<bool> {
        match tc.get(k) {
            None | Some(Json::Null) => Ok(default),
            Some(v) => v.as_bool().ok_or_else(|| ferr(format!("tokenizer_config {k} is not a boolean"))),
        }
    };
    let (add_bos, add_eos) = (flag("add_bos_token", true)?, flag("add_eos_token", false)?);
    let mut single = vec![];
    let mut specials = vec![];
    for (on, key, at_start) in [(add_bos, "bos_token", true), (add_eos, "eos_token", false)] {
        if !on {
            continue;
        }
        let t = content(key).ok_or_else(|| unsup(format!("LlamaTokenizerFast add_{key} without a {key}")))?;
        let id = id_of(&t).ok_or_else(|| unsup(format!("LlamaTokenizerFast {key} {t:?} is not in the vocabulary")))?;
        let name = Json::String(t).to_json();
        let item = format!(r#"{{"SpecialToken":{{"id":{name},"type_id":0}}}}"#);
        if at_start { single.insert(0, item) } else { single.push(item) }
        specials.push(format!(r#"{name}:{{"id":{name},"ids":[{id}],"tokens":[{name}]}}"#));
    }
    let a = r#"{"Sequence":{"id":"A","type_id":0}}"#;
    let pos = usize::from(add_bos);
    single.insert(pos, a.to_string());
    let text = format!(r#"{{"type":"TemplateProcessing","single":[{}],"pair":[],"special_tokens":{{{}}}}}"#, single.join(","), specials.join(","));
    crate::json::parse(&text).map(Some).map_err(|e| Error::Internal(format!("LlamaTokenizerFast template: {e:?}")))
}

/// The pre-tokenizer fingerprint the reference converter computes for the model directory `dir`
/// ([`pre_tokenizer_hash`] of its tokenizer as transformers loads it; see `converter_tokenizer`).
pub fn dir_pre_tokenizer_hash(dir: &Path) -> Result<String> {
    let tj = read_json(&dir.join("tokenizer.json"))?;
    pre_tokenizer_hash(&converter_tokenizer(&tj, read_json_opt(&dir.join("tokenizer_config.json"))?.as_ref())?)
}

/// The tokenizer metadata, in the converter's order (`_set_vocab_gpt2` + `SpecialVocab`).
pub(super) fn tokenizer_metadata(dir: &Path, arch: HfArch, vocab_size: usize, cfg: &Json, pre_override: Option<&str>) -> Result<Vec<(String, Value)>> {
    if dir.join("tokenizer.model").exists() {
        return Err(unsup("a sentencepiece tokenizer.model (only tokenizer.json byte-level BPE is converted)"));
    }
    let tj_path = dir.join("tokenizer.json");
    let tj = read_json(&tj_path)?;
    let model = tj.get("model").ok_or_else(|| ferr("tokenizer.json has no model"))?;
    if model.get("type").and_then(Json::as_str) != Some("BPE") {
        return Err(unsup("tokenizer.json model is not BPE"));
    }
    if arch == HfArch::Llama {
        // LlamaHfVocab takes byte-fallback BPE with a Sequence decoder (Llama 2 style)
        let is_llama3 = model.get("ignore_merges").and_then(Json::as_bool) == Some(true) && model.get("byte_fallback").and_then(Json::as_bool) == Some(false);
        let hf = model.get("byte_fallback").and_then(Json::as_bool) == Some(true) && tj.get("decoder").and_then(|d| d.get("type")).and_then(Json::as_str) == Some("Sequence");
        if !is_llama3 && hf {
            return Err(unsup("a byte-fallback (sentencepiece-style) llama tokenizer"));
        }
        // without it, AutoTokenizer picks LlamaTokenizerFast, which adds a default "<unk>"
        let class = read_json_opt(&dir.join("tokenizer_config.json"))?.and_then(|t| t.get("tokenizer_class").and_then(Json::as_str).map(str::to_string));
        if class.as_deref() != Some("PreTrainedTokenizerFast") {
            return Err(unsup(format!("llama tokenizer_class {class:?} (Llama 3 checkpoints declare PreTrainedTokenizerFast)")));
        }
    }
    let tok = converter_tokenizer(&tj, read_json_opt(&dir.join("tokenizer_config.json"))?.as_ref())?;
    let mut added = vec![];
    for a in tj.get("added_tokens").and_then(Json::as_array).unwrap_or(&[]) {
        let id = a.get("id").and_then(Json::as_u64).and_then(|v| u32::try_from(v).ok()).ok_or_else(|| ferr("added token without an id"))?;
        let content = a.get("content").and_then(Json::as_str).ok_or_else(|| ferr("added token without content"))?.to_string();
        added.push(AddedTok { id, content, special: a.get("special").and_then(Json::as_bool).unwrap_or(false), normalized: a.get("normalized").and_then(Json::as_bool).unwrap_or(true) });
    }
    // id -> token text (the vocabulary with added tokens)
    let vocab = model.get("vocab").and_then(Json::as_object).ok_or_else(|| ferr("tokenizer.json model has no vocab"))?;
    let mut by_id: std::collections::BTreeMap<u32, &str> = std::collections::BTreeMap::new();
    for (t, id) in vocab {
        let id = id.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| ferr(format!("vocab id of {t:?}")))?;
        if by_id.insert(id, t).is_some_and(|o| o != t) {
            return Err(unsup(format!("vocabulary id {id} has two tokens")));
        }
    }
    for a in &added {
        if by_id.insert(a.id, &a.content).is_some_and(|o| o != a.content) {
            return Err(unsup(format!("added token {:?} reuses id {}", a.content, a.id)));
        }
    }
    if by_id.keys().next_back().is_some_and(|&m| m as usize >= vocab_size) {
        return Err(ferr(format!("tokenizer ids reach past vocab_size {vocab_size}")));
    }
    let hash = pre_tokenizer_hash(&tok)?;
    let pre = match (PRE_HASHES.iter().find(|(h, _)| *h == hash), pre_override) {
        (Some((_, p)), _) => *p,
        (None, Some(p @ ("llama-bpe" | "qwen2" | "qwen35" | "deepseek-r1-qwen" | "pixtral"))) => p,
        (None, Some(p)) => return Err(Error::InvalidArgument(format!("pre-tokenizer {p:?} (llama-bpe, qwen2, qwen35, deepseek-r1-qwen or pixtral)"))),
        (None, None) => return Err(unsup(format!("pre-tokenizer fingerprint {hash} is not the GGUF reference's llama-bpe, qwen2, qwen35, deepseek-r1-qwen or pixtral"))),
    };
    let mut tokens = Vec::with_capacity(vocab_size);
    let mut types = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size as u32 {
        let Some(&t) = by_id.get(&i) else {
            tokens.push(format!("[PAD{i}]"));
            types.push(5);
            continue;
        };
        let mut t = t.to_string();
        if added.iter().any(|a| a.content == t) {
            let a = added.iter().find(|a| a.id == i).ok_or_else(|| unsup(format!("token {t:?} is an added token's text under another id")))?;
            if !a.normalized {
                t = tok.decode(&tok.encode(&t, false)?, false)?;
            }
            if a.special || looks_special(&t) {
                types.push(3);
            } else {
                t = t.replace('▁', " ");
                types.push(4);
            }
        } else {
            types.push(1);
        }
        tokens.push(t);
    }
    let mut md: Vec<(String, Value)> = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String(pre.into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
    ];
    md.extend(special_vocab(dir, &tj, &added, cfg)?);
    Ok(md)
}

/// `gguf.SpecialVocab(dir, load_merges=True).add_to_gguf()` for byte-level BPE tokenizers.
fn special_vocab(dir: &Path, tj: &Json, added: &[AddedTok], cfg: &Json) -> Result<Vec<(String, Value)>> {
    const TYPES: [&str; 7] = ["bos", "eos", "unk", "sep", "pad", "cls", "mask"];
    let mut md = vec![];
    // merges: strings as-is; pairs joined by a space, spaces inside a part as U+0120
    let merges: Vec<String> = match tj.get("model").and_then(|m| m.get("merges")).and_then(Json::as_array) {
        Some(m) if !m.is_empty() => m
            .iter()
            .map(|e| match (e.as_str(), e.as_array()) {
                (Some(s), _) => Ok(s.to_string()),
                (None, Some([a, b])) => {
                    let part = |p: &Json| p.as_str().map(|s| s.replace(' ', "\u{120}")).ok_or_else(|| ferr("merge part is not a string"));
                    Ok(format!("{} {}", part(a)?, part(b)?))
                }
                _ => Err(ferr("unknown tokenizer merges format")),
            })
            .collect::<Result<_>>()?,
        _ => vec![],
    };
    if !merges.is_empty() {
        md.push(("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(merges))));
    }
    let mut tc = read_json_opt(&dir.join("tokenizer_config.json"))?;
    let tc_str = |tc: &Option<Json>, k: &str| -> Option<String> {
        let e = tc.as_ref()?.get(k)?;
        e.as_str().map(str::to_string).or_else(|| e.get("content").and_then(Json::as_str).map(str::to_string))
    };
    // ordered maps (insertion order matters)
    let mut add_special: Vec<(String, bool)> = vec![];
    let set_add = |v: &mut Vec<(String, bool)>, k: &str, b: bool, overwrite: bool| match v.iter_mut().find(|(t, _)| t == k) {
        Some(e) if overwrite => e.1 = b,
        Some(_) => {}
        None => v.push((k.to_string(), b)),
    };
    let special_bos = tc_str(&tc, "bos_token");
    let special_eos = tc_str(&tc, "eos_token");
    if tc_str(&tc, "cls_token").is_some() || tc_str(&tc, "sep_token").is_some() {
        return Err(unsup("cls_token / sep_token in tokenizer_config.json"));
    }
    if let Some(pp) = tj.get("post_processor").filter(|p| !p.is_null()) {
        let procs: Vec<&Json> = match pp.get("processors").and_then(Json::as_array) {
            Some(a) => a.iter().collect(),
            None => vec![pp],
        };
        for p in procs {
            match p.get("type").and_then(Json::as_str) {
                Some("ByteLevel") => {
                    set_add(&mut add_special, "bos", false, false);
                    set_add(&mut add_special, "eos", false, false);
                }
                Some("TemplateProcessing") => {
                    let single = p.get("single").and_then(Json::as_array).unwrap_or(&[]);
                    let pair = p.get("pair").and_then(Json::as_array).unwrap_or(&[]);
                    let sid = |e: &Json| e.get("SpecialToken").and_then(|s| s.get("id")).and_then(Json::as_str).map(str::to_string);
                    let seqid = |e: &Json| e.get("Sequence").and_then(|s| s.get("id")).and_then(Json::as_str).map(str::to_string);
                    let (mut first, mut last) = (None, None);
                    if single.len() > 1 {
                        first = sid(&single[0]);
                        if let Some(f) = &first {
                            if tc.is_none() || Some(f) != special_bos.as_ref() {
                                return Err(unsup(format!("TemplateProcessing leading token {f:?} is not the tokenizer_config bos_token")));
                            }
                            set_add(&mut add_special, "bos", true, true);
                        }
                        last = sid(&single[single.len() - 1]);
                        if let Some(l) = &last {
                            if tc.is_none() || Some(l) != special_eos.as_ref() {
                                return Err(unsup(format!("TemplateProcessing trailing token {l:?} is not the tokenizer_config eos_token")));
                            }
                            set_add(&mut add_special, "eos", true, true);
                        }
                    }
                    if !pair.is_empty() {
                        let start = usize::from(first.is_some() && sid(&pair[0]) == first);
                        let stop = if last.is_some() && sid(&pair[pair.len() - 1]) == last { pair.len() - 1 } else { pair.len() };
                        let inner = pair.get(start..stop).unwrap_or(&[]);
                        if !inner.is_empty() {
                            let (a, b) = (seqid(&inner[0]), seqid(&inner[inner.len() - 1]));
                            let mid = if inner.len() >= 2 { &inner[1..inner.len() - 1] } else { &[][..] };
                            if a.as_deref() == Some("A") && b.as_deref() == Some("B") && !mid.is_empty() {
                                // A [sep] [eos] B: a separator only if it is the eos (no sep token here)
                                let mut add_sep = false;
                                if sid(&mid[0]).is_some_and(|e| Some(&e) == special_eos.as_ref()) && last.is_none() {
                                    add_sep = true;
                                }
                                if mid.len() == 2 && sid(&mid[1]).is_some_and(|e| Some(&e) == special_eos.as_ref()) {
                                    add_sep = true;
                                }
                                if add_sep {
                                    return Err(unsup("a TemplateProcessing pair separator"));
                                }
                                set_add(&mut add_special, "sep", false, true);
                            }
                        }
                    }
                }
                other => return Err(unsup(format!("tokenizer.json post_processor {other:?}"))),
            }
        }
    }
    let mut ids: Vec<(String, u32)> = vec![];
    let mut set_id = |typ: &str, id: Option<u64>| {
        if let Some(id) = id.and_then(|v| u32::try_from(v).ok())
            && !ids.iter().any(|(t, _)| t == typ)
        {
            ids.push((typ.to_string(), id));
        }
    };
    let (mut chat_template, mut clean_spaces) = (None, None);
    if let Some(tcj) = tc.take() {
        let jinja = dir.join("chat_template.jinja");
        let ct_json = dir.join("chat_template.json");
        chat_template = tcj.get("chat_template").cloned();
        if jinja.is_file() {
            if dir.join("additional_chat_templates").is_dir() {
                return Err(unsup("additional_chat_templates"));
            }
            chat_template = Some(Json::String(std::fs::read_to_string(&jinja).map_err(|e| Error::Io(format!("{}: {e}", jinja.display())))?));
        } else if ct_json.is_file() {
            chat_template = read_json(&ct_json)?.get("chat_template").cloned();
        }
        if let Some(ct) = &chat_template
            && !ct.is_null()
            && ct.as_str().is_none()
        {
            return Err(unsup("a chat_template that is not a string"));
        }
        clean_spaces = tcj.get("clean_up_tokenization_spaces").and_then(Json::as_bool);
        for typ in TYPES {
            if let Some(b) = tcj.get(&format!("add_{typ}_token")).and_then(Json::as_bool) {
                set_add(&mut add_special, typ, b, false);
            }
            let entry = tcj.get(&format!("{typ}_token"));
            let content = entry.and_then(|e| e.as_str().map(str::to_string).or_else(|| e.get("content").and_then(Json::as_str).map(str::to_string)));
            if let Some(c) = content {
                set_id(typ, added.iter().find(|a| a.content == c).map(|a| a.id as u64));
            }
        }
    }
    for typ in TYPES {
        let v = cfg.get(&format!("{typ}_token_id")).filter(|v| !v.is_null());
        // a list (e.g. several eos ids) is ignored, as the converter ignores non-ints
        set_id(typ, v.and_then(Json::as_u64));
    }
    for (typ, id) in ids {
        let key = match typ.as_str() {
            "bos" => "bos_token_id",
            "eos" => "eos_token_id",
            "unk" => "unknown_token_id",
            "sep" => "seperator_token_id",
            "pad" => "padding_token_id",
            "mask" => "mask_token_id",
            _ => continue, // cls: the writer has no handler
        };
        md.push((format!("tokenizer.ggml.{key}"), Value::U32(id)));
    }
    for (typ, b) in add_special {
        if matches!(typ.as_str(), "bos" | "eos" | "sep") {
            md.push((format!("tokenizer.ggml.add_{typ}_token"), Value::Bool(b)));
        }
    }
    if let Some(ct) = chat_template.as_ref().and_then(Json::as_str).filter(|s| !s.is_empty()) {
        md.push(("tokenizer.chat_template".into(), Value::String(ct.into())));
    }
    // normalizer flags
    let (mut nfc, mut other_norm) = (None, false);
    fn walk(n: &Json, nfc: &mut Option<bool>, other: &mut bool) {
        match n.get("type").and_then(Json::as_str) {
            Some("NFC") => *nfc = Some(true),
            Some("Sequence") => {
                for x in n.get("normalizers").and_then(Json::as_array).unwrap_or(&[]) {
                    walk(x, nfc, other);
                }
            }
            Some("Lowercase" | "StripAccents" | "BertNormalizer") => *other = true,
            _ => {}
        }
    }
    if let Some(n) = tj.get("normalizer").filter(|n| !n.is_null()) {
        walk(n, &mut nfc, &mut other_norm);
    }
    if other_norm {
        return Err(unsup("a lower-casing or accent-stripping normalizer"));
    }
    if let Some(b) = nfc {
        md.push(("tokenizer.ggml.normalizer.nfc".into(), Value::Bool(b)));
    }
    if let Some(b) = clean_spaces {
        md.push(("tokenizer.ggml.clean_spaces".into(), Value::Bool(b)));
    }
    Ok(md)
}
