//! Loading a Hugging Face `tokenizer.json`: `Tokenizer::from_file` / `from_json` and the
//! post-processor template.

use super::pretokenize::{LLAMA3_PATTERN, QWEN35_PATTERN, QWEN_PATTERN};
use super::{
    AddedToken, ChatTemplateMeta, Classes, MAX_VOCAB, Pattern, Tokenizer, byte_chars, fmt_err,
    unsupported,
};
use crate::json::{self, Json};
use crate::{Error, Result};
use std::collections::HashMap;
use std::path::Path;

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Tokenizer> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let mut tok = Tokenizer::from_json(&json::parse_bytes(&bytes)?)?;
        if let Some(dir) = path.parent() {
            load_hf_dir_chat_meta(dir, &mut tok);
        }
        Ok(tok)
    }

    pub fn from_json(j: &Json) -> Result<Tokenizer> {
        if let Some(wp) = super::wordpiece::WordPiece::from_hf_json(j)? {
            return Ok(wp);
        }
        if let Some(ug) = super::unigram::Unigram::from_hf_json(j)? {
            return Ok(ug);
        }
        let get = |k: &str| j.get(k).unwrap_or(&Json::Null);
        // normalizer
        let nfc = match get("normalizer") {
            Json::Null => false,
            n if n.get("type").and_then(Json::as_str) == Some("NFC") => true,
            n if n.get("type").and_then(Json::as_str) == Some("Sequence") && n.get("normalizers").and_then(Json::as_array).is_some_and(|a| a.is_empty()) => false,
            n => return Err(unsupported(format!("normalizer {}", n.to_json()))),
        };
        // pre-tokenizer
        let pt = get("pre_tokenizer");
        let ty = |x: &Json| x.get("type").and_then(Json::as_str).unwrap_or("").to_string();
        let flag = |x: &Json, k: &str| x.get(k).and_then(Json::as_bool).unwrap_or(false);
        // ByteLevel's use_regex defaults to true when absent (as in HF)
        let use_regex = |x: &Json| x.get("use_regex").and_then(Json::as_bool).unwrap_or(true);
        let (split, add_prefix_space, byte_level_regex) = match ty(pt).as_str() {
            "ByteLevel" => (None, flag(pt, "add_prefix_space"), use_regex(pt)),
            "Sequence" => {
                let items = pt.get("pretokenizers").and_then(Json::as_array).unwrap_or(&[]);
                let [split_cfg, bl] = items else { return Err(unsupported(format!("pre_tokenizer {}", pt.to_json()))) };
                let pat = split_cfg.get("pattern").and_then(|p| p.get("Regex")).and_then(Json::as_str);
                let pattern = match pat {
                    Some(QWEN_PATTERN) => Pattern::Qwen,
                    Some(QWEN35_PATTERN) => Pattern::Qwen35,
                    Some(LLAMA3_PATTERN) => Pattern::Llama3,
                    _ => return Err(unsupported(format!("split pattern {pat:?}"))),
                };
                let ok = ty(split_cfg) == "Split"
                    && split_cfg.get("behavior").and_then(Json::as_str) == Some("Isolated")
                    && !flag(split_cfg, "invert")
                    && ty(bl) == "ByteLevel";
                if !ok {
                    return Err(unsupported(format!("pre_tokenizer {}", pt.to_json())));
                }
                (Some(pattern), flag(bl, "add_prefix_space"), use_regex(bl))
            }
            _ => return Err(unsupported(format!("pre_tokenizer {}", pt.to_json()))),
        };
        if ty(get("decoder")) != "ByteLevel" {
            return Err(unsupported(format!("decoder {}", get("decoder").to_json())));
        }
        // model
        let m = get("model");
        let empty_or_null = |k: &str| m.get(k).is_none_or(|v| v.is_null() || v.as_str() == Some(""));
        let model_ok = ty(m) == "BPE"
            && m.get("dropout").is_none_or(Json::is_null)
            && !flag(m, "byte_fallback")
            && empty_or_null("continuing_subword_prefix")
            && empty_or_null("end_of_word_suffix");
        if !model_ok {
            return Err(unsupported("model must be byte-level BPE without dropout, byte fallback or affixes"));
        }
        let mut vocab = HashMap::new();
        let mut id_to_token: Vec<Option<String>> = vec![];
        let put = |id_to_token: &mut Vec<Option<String>>, id: u32, s: &str| -> Result<()> {
            let i = id as usize;
            if i >= MAX_VOCAB {
                return Err(fmt_err(format!("token id {id} exceeds {MAX_VOCAB}")));
            }
            if id_to_token.len() <= i {
                id_to_token.resize(i + 1, None);
            }
            if id_to_token[i].as_deref().is_some_and(|old| old != s) {
                return Err(fmt_err(format!("id {id} assigned to two tokens")));
            }
            id_to_token[i] = Some(s.to_string());
            Ok(())
        };
        for (tok, id) in m.get("vocab").and_then(Json::as_object).ok_or_else(|| fmt_err("model.vocab missing"))? {
            let id = id.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| fmt_err(format!("vocab id of {tok:?}")))?;
            put(&mut id_to_token, id, tok)?;
            vocab.insert(tok.clone(), id);
        }
        let mut merges = HashMap::new();
        for (rank, mj) in m.get("merges").and_then(Json::as_array).ok_or_else(|| fmt_err("model.merges missing"))?.iter().enumerate() {
            let (a, b) = match mj {
                Json::String(s) => {
                    let mut it = s.split(' ');
                    match (it.next(), it.next(), it.next()) {
                        (Some(a), Some(b), None) => (a.to_string(), b.to_string()),
                        _ => return Err(fmt_err(format!("merge {s:?}"))),
                    }
                }
                Json::Array(p) => match p.as_slice() {
                    [Json::String(a), Json::String(b)] => (a.clone(), b.clone()),
                    _ => return Err(fmt_err(format!("merge {}", mj.to_json()))),
                },
                _ => return Err(fmt_err(format!("merge {}", mj.to_json()))),
            };
            let id = |s: &str| vocab.get(s).copied().ok_or_else(|| fmt_err(format!("merge token {s:?} not in vocab")));
            let (ia, ib, im) = (id(&a)?, id(&b)?, id(&format!("{a}{b}"))?);
            if merges.insert((ia, ib), (rank as u32, im)).is_some() {
                return Err(fmt_err(format!("duplicate merge {a:?} {b:?}")));
            }
        }
        let bc = byte_chars();
        let mut byte_ids = [None; 256];
        for (b, c) in bc.iter().enumerate() {
            byte_ids[b] = vocab.get(&c.to_string()).copied();
        }
        // added tokens
        let mut added = vec![];
        let mut special_ids = std::collections::HashSet::new();
        for t in get("added_tokens").as_array().unwrap_or(&[]) {
            let content = t.get("content").and_then(Json::as_str).ok_or_else(|| fmt_err("added token without content"))?.to_string();
            let id = t.get("id").and_then(Json::as_u64).and_then(|x| u32::try_from(x).ok()).ok_or_else(|| fmt_err("added token id"))?;
            if flag(t, "single_word") {
                return Err(unsupported(format!("added token {content:?} uses single_word")));
            }
            let lstrip = flag(t, "lstrip");
            let rstrip = flag(t, "rstrip");
            if content.is_empty() {
                return Err(fmt_err("empty added token"));
            }
            let special = flag(t, "special");
            let normalized = t.get("normalized").and_then(Json::as_bool).unwrap_or(!special);
            put(&mut id_to_token, id, &content)?;
            if special {
                special_ids.insert(id);
            }
            let match_content = if nfc && normalized { super::nfc::normalize_nfc(&content).into_owned() } else { content.clone() };
            if match_content.is_empty() {
                return Err(fmt_err("empty normalized added token"));
            }
            added.push(AddedToken { content, match_content, id, normalized, lstrip, rstrip, user_defined: false });
        }
        let mut added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
        let mut raw_added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
        let mut norm_added_by_first: HashMap<u8, Vec<usize>> = HashMap::new();
        for (i, t) in added.iter().enumerate() {
            added_by_first.entry(t.content.as_bytes()[0]).or_default().push(i);
            if t.normalized {
                norm_added_by_first.entry(t.match_content.as_bytes()[0]).or_default().push(i);
            } else {
                raw_added_by_first.entry(t.content.as_bytes()[0]).or_default().push(i);
            }
        }
        for v in added_by_first.values_mut() {
            v.sort_by_key(|&i| std::cmp::Reverse(added[i].content.len()));
        }
        for v in raw_added_by_first.values_mut() {
            v.sort_by_key(|&i| std::cmp::Reverse(added[i].content.len()));
        }
        for v in norm_added_by_first.values_mut() {
            v.sort_by_key(|&i| std::cmp::Reverse(added[i].match_content.len()));
        }
        let mut templates = 0;
        let (prefix, suffix) = post_processor(get("post_processor"), &mut templates)?;
        let char_bytes = bc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Tokenizer {
            instance_id: super::next_tokenizer_id(),
            vocab,
            id_to_token,
            merges,
            byte_ids,
            ignore_merges: flag(m, "ignore_merges"),
            nfc,
            split,
            classes: Classes::Hf,
            special_order: None,
            verbatim_ids: std::collections::HashSet::new(),
            add_prefix_space,
            byte_level_regex,
            added,
            added_by_first,
            raw_added_by_first,
            norm_added_by_first,
            special_ids,
            empty_ids: std::collections::HashSet::new(),
            byte_chars: bc,
            char_bytes,
            prefix,
            suffix,
            bos: None,
            spm_bpe: None,
            wordpiece: None,
            unigram: None,
            chat_meta: ChatTemplateMeta::default(),
        })
    }
}

fn apply_json_chat_template(val: &Json, meta: &mut ChatTemplateMeta) {
    match val {
        Json::String(s) if !s.is_empty() => {
            meta.chat_template = Some(s.clone());
        }
        Json::Array(items) => {
            for item in items {
                if let (Some(name), Some(tmpl)) = (
                    item.get("name").and_then(Json::as_str),
                    item.get("template").and_then(Json::as_str),
                ) && !tmpl.is_empty()
                {
                    if (name == "default" || meta.chat_template.is_none()) && name != "tool_use" {
                        meta.chat_template = Some(tmpl.to_string());
                    }
                    meta.named_templates.push((name.to_string(), tmpl.to_string()));
                }
            }
            if meta.chat_template.is_none()
                && let Some((_, first)) = meta.named_templates.first()
            {
                meta.chat_template = Some(first.clone());
            }
        }
        _ => {}
    }
}

fn extract_hf_tok_str(val: Option<&Json>) -> Option<String> {
    let v = val?;
    v.as_str()
        .map(str::to_string)
        .or_else(|| v.get("content").and_then(Json::as_str).map(str::to_string))
}

fn load_hf_dir_chat_meta(dir: &Path, tok: &mut Tokenizer) {
    let mut meta = ChatTemplateMeta::default();
    let tc_path = dir.join("tokenizer_config.json");
    if let Ok(bytes) = std::fs::read(&tc_path)
        && let Ok(tc) = json::parse_bytes(&bytes)
    {
        if let Some(ct) = tc.get("chat_template") {
            apply_json_chat_template(ct, &mut meta);
        }
        meta.bos_token = extract_hf_tok_str(tc.get("bos_token"));
        meta.eos_token = extract_hf_tok_str(tc.get("eos_token"));
        meta.unk_token = extract_hf_tok_str(tc.get("unk_token"));
        meta.sep_token = extract_hf_tok_str(tc.get("sep_token"));
        meta.pad_token = extract_hf_tok_str(tc.get("pad_token"));
    }
    let ct_json_path = dir.join("chat_template.json");
    if let Ok(bytes) = std::fs::read(&ct_json_path)
        && let Ok(ctj) = json::parse_bytes(&bytes)
        && let Some(ct) = ctj.get("chat_template")
    {
        apply_json_chat_template(ct, &mut meta);
    }
    let jinja_path = dir.join("chat_template.jinja");
    if let Ok(s) = std::fs::read_to_string(&jinja_path)
        && !s.is_empty()
    {
        meta.chat_template = Some(s);
    }
    if meta.bos_token.is_none()
        && tok.wordpiece.is_none()
        && tok.prefix.len() == 1
        && let Some(s) = tok.id_to_token(tok.prefix[0])
    {
        meta.bos_token = Some(s.to_string());
    }
    tok.chat_meta = meta;
}

/// (prefix ids, suffix ids) of the single-sequence template.
pub(super) fn post_processor(p: &Json, templates: &mut usize) -> Result<(Vec<u32>, Vec<u32>)> {
    match p.get("type").and_then(Json::as_str) {
        None if p.is_null() => Ok((vec![], vec![])),
        Some("ByteLevel") => Ok((vec![], vec![])),
        Some("RobertaProcessing") => {
            let id_of = |key: &str| -> Result<u32> {
                let arr = p
                    .get(key)
                    .and_then(Json::as_array)
                    .ok_or_else(|| fmt_err(format!("RobertaProcessing missing {key}")))?;
                arr.get(1)
                    .and_then(Json::as_u64)
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| fmt_err(format!("RobertaProcessing {key} id")))
            };
            Ok((vec![id_of("cls")?], vec![id_of("sep")?]))
        }
        Some("Sequence") => {
            let (mut pre, mut suf) = (vec![], vec![]);
            for q in p.get("processors").and_then(Json::as_array).unwrap_or(&[]) {
                let (a, b) = post_processor(q, templates)?;
                pre.extend(a);
                suf.extend(b);
            }
            Ok((pre, suf))
        }
        Some("TemplateProcessing") => {
            // HF applies a Sequence's processors in turn (later prefixes go first); one
            // template is all real tokenizers use, so refuse more rather than model that
            *templates += 1;
            if *templates > 1 {
                return Err(unsupported("more than one TemplateProcessing"));
            }
            let specials = p.get("special_tokens");
            let ids_of = |name: &str| -> Result<Vec<u32>> {
                let ids = specials.and_then(|s| s.get(name)).and_then(|s| s.get("ids")).and_then(Json::as_array).ok_or_else(|| fmt_err(format!("template token {name:?}")))?;
                ids.iter().map(|i| i.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| fmt_err("template id"))).collect()
            };
            let (mut pre, mut suf, mut seen_a) = (vec![], vec![], false);
            for item in p.get("single").and_then(Json::as_array).ok_or_else(|| fmt_err("template without `single`"))? {
                if let Some(s) = item.get("SpecialToken") {
                    let ids = ids_of(s.get("id").and_then(Json::as_str).unwrap_or(""))?;
                    if seen_a { suf.extend(ids) } else { pre.extend(ids) }
                } else if item.get("Sequence").and_then(|s| s.get("id")).and_then(Json::as_str) == Some("A") && !seen_a {
                    seen_a = true;
                } else {
                    return Err(unsupported(format!("template item {}", item.to_json())));
                }
            }
            Ok((pre, suf))
        }
        _ => Err(unsupported(format!("post_processor {}", p.to_json()))),
    }
}
