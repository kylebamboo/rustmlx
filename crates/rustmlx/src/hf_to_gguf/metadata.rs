//! The model-name metadata the reference converter writes (`general.name`, `.basename`,
//! `.finetune`, `.version`, `.size_label`, `.organization`, the model-card keys), ported from
//! gguf-py `metadata.py` (`Metadata.load`, `get_model_id_components`, `id_to_title`,
//! `apply_metadata_heuristic`, `set_gguf_meta_model`) and `conversion/base.py`
//! `prepare_metadata` at GGUF reference 1579b02.
//!
//! Sources, first set wins: the `README.md` model card's YAML front matter, then
//! `_name_or_path` in `config.json` (when it has at most one `/`), then the directory name;
//! `--name` overrides `general.name` only; `general.size_label` falls back to the parameter
//! count.
//!
//! The model card is read with a small YAML subset (docs/QUANTIZE_SAFETENSORS.md, "general.name and
//! friends"): top-level `key: value` lines with plain, quoted or `[flow]` scalar values (a
//! plain scalar may continue on indented lines, folded as PyYAML folds it) and block
//! sequences of scalars, typed as PyYAML's `safe_load` types them. A key the converter
//! reads whose value is outside the subset (block scalars, nested mappings, multi-line
//! quoted or flow scalars, a non-string where the converter needs a string) or that PyYAML
//! rejects is refused rather than guessed; other keys are skipped unparsed. Character classes are ASCII where Python's are Unicode
//! (`\d`, `isdecimal`), which only matters for non-ASCII digits in a name.

use crate::gguf::{ArrayValue, Value};
use crate::json::Json;
use crate::{Error, Result};
use std::path::Path;

mod names;
mod yaml;
#[cfg(test)]
mod tests;

use names::{id_to_title, model_id_components, py_path_name, size_label};
use yaml::{Yaml, parse_front_matter};

fn unsup(m: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("HF conversion: README.md model card: {m}"))
}

// ---- Metadata.load -----------------------------------------------------------------------

#[derive(Default)]
struct Entry {
    name: Option<String>,
    version: Option<String>,
    organization: Option<String>,
    repo_url: Option<String>,
}

#[derive(Default)]
struct Meta {
    name: Option<String>,
    author: Option<String>,
    version: Option<String>,
    organization: Option<String>,
    finetune: Option<String>,
    basename: Option<String>,
    description: Option<String>,
    size_label: Option<String>,
    license: Option<String>,
    license_name: Option<String>,
    license_link: Option<String>,
    source_url: Option<String>,
    source_doi: Option<String>,
    source_uuid: Option<String>,
    source_repo_url: Option<String>,
    base_models: Option<Vec<Entry>>,
    datasets: Option<Vec<Entry>>,
    tags: Option<Vec<String>>,
    languages: Option<Vec<String>>,
}

fn card_get<'a>(card: &'a [(String, Yaml)], key: &str) -> Option<&'a Yaml> {
    card.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// `use_model_card_metadata` over `keys` in order: the first non-null string.
fn card_str(card: &[(String, Yaml)], keys: &[&str]) -> Result<Option<String>> {
    for k in keys {
        match card_get(card, k) {
            None | Some(Yaml::Null) => {}
            Some(Yaml::Str(s)) => return Ok(Some(s.clone())),
            Some(Yaml::Unsupported(why)) => return Err(unsup(format!("`{k}`: {why}"))),
            Some(_) => return Err(unsup(format!("`{k}` is not a string"))),
        }
    }
    Ok(None)
}

/// `use_array_model_card_metadata`: appends a string or a list of strings.
fn card_append(card: &[(String, Yaml)], key: &str, to: &mut Option<Vec<String>>) -> Result<()> {
    let items: Vec<Yaml> = match card_get(card, key) {
        None | Some(Yaml::Null) => return Ok(()),
        Some(Yaml::Str(s)) => vec![Yaml::Str(s.clone())],
        Some(Yaml::List(l)) => l.clone(),
        Some(Yaml::NonStr | Yaml::Map) => vec![],
        Some(Yaml::Unsupported(why)) => return Err(unsup(format!("`{key}`: {why}"))),
    };
    let v = to.get_or_insert_with(Vec::new);
    for it in items {
        match it {
            Yaml::Str(s) => v.push(s),
            _ => return Err(unsup(format!("`{key}` has a non-string item"))),
        }
    }
    Ok(())
}

/// The `base_model` / `datasets` entries.
fn card_entries(card: &[(String, Yaml)], keys: &[&str], total: u64) -> Result<Option<Vec<Entry>>> {
    let Some((key, v)) = keys.iter().find_map(|k| card_get(card, k).map(|v| (*k, v))) else { return Ok(None) };
    let items: Vec<Yaml> = match v {
        Yaml::Str(s) => vec![Yaml::Str(s.clone())],
        Yaml::List(l) => l.clone(),
        Yaml::Null | Yaml::NonStr | Yaml::Map => vec![],
        Yaml::Unsupported(why) => return Err(unsup(format!("`{key}`: {why}"))),
    };
    let mut out = vec![];
    for it in items {
        let mut e = Entry::default();
        match it {
            Yaml::Str(id) => {
                if id.starts_with("http://") || id.starts_with("https://") || id.starts_with("ssh://") {
                    e.repo_url = Some(id.clone());
                    // re.match(r"https?://huggingface.co/([^/]+/[^/]+)$", id)
                    let m = id.contains("huggingface.co").then(|| id.strip_prefix("http://").or_else(|| id.strip_prefix("https://"))).flatten().and_then(|r| {
                        let host: Vec<char> = r.chars().take(15).collect();
                        let ok = host.len() == 15 && host[..11].iter().collect::<String>() == "huggingface" && host[12..].iter().collect::<String>() == "co/";
                        let rest: String = r.chars().skip(15).collect();
                        let p: Vec<&str> = rest.split('/').collect();
                        (ok && p.len() == 2 && !p[0].is_empty() && !p[1].is_empty()).then_some(rest)
                    });
                    if let Some(mid) = m {
                        let c = model_id_components(&mid, total);
                        e.name = Some(id_to_title(&c.full));
                        e.organization = c.org.as_deref().map(id_to_title);
                        e.version = c.version;
                    }
                } else {
                    let c = model_id_components(&id, total);
                    e.name = Some(id_to_title(&c.full));
                    e.organization = c.org.as_deref().map(id_to_title);
                    e.version = c.version;
                    if let Some(o) = &c.org {
                        e.repo_url = Some(format!("https://huggingface.co/{o}/{}", c.full));
                    }
                }
            }
            Yaml::Null | Yaml::NonStr => {} // logged by the converter and kept as an empty entry
            Yaml::Map => return Err(unsup(format!("`{key}` entries given as mappings"))),
            Yaml::List(_) | Yaml::Unsupported(_) => return Err(unsup(format!("`{key}` item"))),
        }
        out.push(e);
    }
    Ok(Some(out))
}

fn fill_from_id(m: &mut Meta, id: &str, total: u64) {
    let c = model_id_components(id, total);
    m.name.get_or_insert_with(|| id_to_title(&c.full));
    if m.organization.is_none() {
        m.organization = c.org.as_deref().map(id_to_title);
    }
    m.basename = m.basename.take().or(c.basename);
    m.finetune = m.finetune.take().or(c.finetune);
    m.version = m.version.take().or(c.version);
    m.size_label = m.size_label.take().or(c.size_label);
}

/// The `general.*` name and model-card keys the reference converter writes for the model
/// directory `dir` (as given on the command line), in its order. `name`: `--model-name`.
/// `total_params`: the converted tensors' element count.
pub(crate) fn name_metadata(dir: &Path, cfg: &Json, name: Option<&str>, total_params: u64) -> Result<Vec<(String, Value)>> {
    let readme = dir.join("README.md");
    let card = if readme.is_file() {
        let bytes = std::fs::read(&readme).map_err(|e| Error::Io(format!("{}: {e}", readme.display())))?;
        let text = String::from_utf8(bytes).map_err(|_| unsup("not UTF-8"))?;
        parse_front_matter(&text)?
    } else {
        vec![]
    };
    let mut m = Meta {
        name: card_str(&card, &["name", "model_name"])?,
        author: card_str(&card, &["author", "model_author", "model_creator"])?,
        version: card_str(&card, &["version", "model_version"])?,
        organization: card_str(&card, &["organization", "model_organization"])?,
        description: card_str(&card, &["description", "model_description"])?,
        finetune: card_str(&card, &["finetune", "model_finetune"])?,
        basename: card_str(&card, &["basename", "model_basename", "model_type"])?,
        size_label: card_str(&card, &["size_label", "model_size_label"])?,
        source_url: card_str(&card, &["url", "model_url"])?,
        source_doi: card_str(&card, &["doi", "model_doi"])?,
        source_uuid: card_str(&card, &["uuid", "model_uuid"])?,
        source_repo_url: card_str(&card, &["repo_url", "model_repo_url"])?,
        base_models: card_entries(&card, &["base_model", "base_models", "base_model_sources"], total_params)?,
        datasets: card_entries(&card, &["datasets", "dataset", "dataset_sources"], total_params)?,
        license_name: card_str(&card, &["license_name"])?,
        license_link: card_str(&card, &["license_link"])?,
        ..Default::default()
    };
    m.license = match card_get(&card, "license") {
        None | Some(Yaml::Null) => None,
        Some(Yaml::Str(s)) => Some(s.clone()),
        Some(Yaml::List(l)) => Some(l.iter().map(|x| if let Yaml::Str(s) = x { Ok(s.as_str()) } else { Err(unsup("`license` has a non-string item")) }).collect::<Result<Vec<_>>>()?.join(",")),
        Some(Yaml::Unsupported(why)) => return Err(unsup(format!("`license`: {why}"))),
        Some(_) => return Err(unsup("`license` is not a string")),
    };
    card_append(&card, "tags", &mut m.tags)?;
    card_append(&card, "pipeline_tag", &mut m.tags)?;
    card_append(&card, "languages", &mut m.languages)?;
    card_append(&card, "language", &mut m.languages)?;
    if let Some(id) = cfg.get("_name_or_path").and_then(Json::as_str).filter(|s| s.matches('/').count() <= 1) {
        fill_from_id(&mut m, id, total_params);
    }
    let dir_name = py_path_name(dir);
    fill_from_id(&mut m, &dir_name, total_params);
    if let Some(n) = name {
        m.name = Some(n.to_string());
    }
    if m.size_label.is_none() && total_params > 0 {
        m.size_label = Some(size_label(total_params));
    }

    let mut md: Vec<(String, Value)> = vec![];
    let mut s = |k: &str, v: &Option<String>| {
        if let Some(v) = v.as_ref().filter(|v| !v.is_empty()) {
            md.push((k.to_string(), Value::String(v.clone())));
        }
    };
    s("general.name", &m.name);
    s("general.author", &m.author);
    s("general.version", &m.version);
    s("general.organization", &m.organization);
    s("general.finetune", &m.finetune);
    s("general.basename", &m.basename);
    s("general.description", &m.description);
    s("general.size_label", &m.size_label);
    s("general.license", &m.license);
    s("general.license.name", &m.license_name);
    s("general.license.link", &m.license_link);
    s("general.source.url", &m.source_url);
    s("general.source.doi", &m.source_doi);
    s("general.source.uuid", &m.source_uuid);
    s("general.source.repo_url", &m.source_repo_url);
    for (what, list) in [("base_model", &m.base_models), ("dataset", &m.datasets)] {
        let Some(list) = list else { continue };
        md.push((format!("general.{what}.count"), Value::U32(list.len() as u32)));
        for (i, e) in list.iter().enumerate() {
            for (f, v) in [("name", &e.name), ("version", &e.version), ("organization", &e.organization), ("repo_url", &e.repo_url)] {
                if let Some(v) = v.as_ref().filter(|v| !v.is_empty()) {
                    md.push((format!("general.{what}.{i}.{f}"), Value::String(v.clone())));
                }
            }
        }
    }
    for (k, v) in [("general.tags", &m.tags), ("general.languages", &m.languages)] {
        if let Some(v) = v.as_ref().filter(|v| !v.is_empty()) {
            md.push((k.to_string(), Value::Array(ArrayValue::String(v.clone()))));
        }
    }
    Ok(md)
}
