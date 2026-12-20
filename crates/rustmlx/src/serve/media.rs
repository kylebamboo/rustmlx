//! Image input for chat requests (docs/VISION.md §5.1): image references to file bytes, and the
//! expansion of each rendered image placeholder token into the image's media token ids.

use crate::json::Json;
use crate::vision::media::{MediaStore, PendingImage};
use crate::{Error, Result};

/// The bytes of an image reference: a `data:image/...;base64,` URI or bare base64. Remote
/// (`http(s)://`) and `file://` URLs are refused (the server does not fetch).
pub fn image_bytes_from_url(url: &str) -> Result<Vec<u8>> {
    let url = url.trim();
    if url.is_empty() {
        return Err(Error::InvalidArgument("image_url without a url".into()));
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(Error::Unsupported("remote image URLs are not supported: send the image as a data: URI (data:image/png;base64,...)".into()));
    }
    if url.starts_with("file://") {
        return Err(Error::Unsupported("file:// image URLs are not supported: send the image as a data: URI".into()));
    }
    let b64 = if let Some(rest) = url.strip_prefix("data:") {
        let (head, data) = rest.split_once(',').ok_or_else(|| Error::InvalidArgument("Invalid uri-encoded base64 value".into()))?;
        if !head.starts_with("image/") {
            return Err(Error::InvalidArgument(format!("Invalid uri format: data:{head}")));
        }
        if !head.ends_with("base64") {
            return Err(Error::InvalidArgument("uri must be base64 encoded".into()));
        }
        data
    } else {
        url
    };
    let bytes = crate::tokenizer::decode_base64(b64).map_err(|e| Error::InvalidArgument(format!("Invalid base64 value: {e}")))?;
    if bytes.is_empty() {
        return Err(Error::InvalidArgument("Invalid base64 value".into()));
    }
    Ok(bytes)
}

/// The images of one request and their media token ids, prepared on the request thread.
pub struct PreparedImages {
    pub images: Vec<PendingImage>,
    pub ids: Vec<Vec<u32>>,
}

/// Most images one request may carry.
pub const MAX_IMAGES_PER_REQUEST: usize = 16;

/// Prepare a request's images: at most [`MAX_IMAGES_PER_REQUEST`], their tokens (read from the
/// headers, before any pixel is decoded) at most `max_tokens` together; each image is decoded and
/// resized one at a time and only its projector-size copy is kept.
pub fn prepare(store: &MediaStore, files: &[Vec<u8>], max_tokens: usize) -> Result<PreparedImages> {
    if files.len() > MAX_IMAGES_PER_REQUEST {
        return Err(Error::InvalidArgument(format!("{} images in one request (at most {MAX_IMAGES_PER_REQUEST})", files.len())));
    }
    let mut total = 0usize;
    for f in files {
        total += store.plan(f)?;
        if total > max_tokens {
            return Err(Error::InvalidArgument(format!("the request's images need more than {max_tokens} tokens (the context size)")));
        }
    }
    let mut images = Vec::with_capacity(files.len());
    let mut ids = Vec::with_capacity(files.len());
    for f in files {
        let (p, t) = store.prepare(f)?;
        images.push(p);
        ids.push(t);
    }
    Ok(PreparedImages { images, ids })
}

/// Replace the `i`-th occurrence of `pad` in `tokens` by `ids[i]`, moving every prefix boundary
/// in `marks` past the rows it covered. The number of `pad` tokens must equal the image count.
pub fn splice(tokens: &mut Vec<u32>, pad: u32, ids: &[Vec<u32>], marks: &mut [&mut usize]) -> Result<()> {
    let at: Vec<usize> = tokens.iter().enumerate().filter(|&(_, &t)| t == pad).map(|(i, _)| i).collect();
    if at.len() != ids.len() {
        return Err(Error::InvalidArgument(format!(
            "the prompt holds {} image placeholder tokens for {} images (is the placeholder text in the message?)",
            at.len(),
            ids.len()
        )));
    }
    let extra: usize = ids.iter().map(|v| v.len().saturating_sub(1)).sum();
    let mut out = Vec::with_capacity(tokens.len() + extra);
    let mut prev = 0;
    for (&i, img) in at.iter().zip(ids) {
        out.extend_from_slice(&tokens[prev..i]);
        out.extend_from_slice(img);
        prev = i + 1;
    }
    out.extend_from_slice(&tokens[prev..]);
    for m in marks.iter_mut() {
        let before: usize = at.iter().zip(ids).filter(|&(&i, _)| i < **m).map(|(_, v)| v.len().saturating_sub(1)).sum();
        **m += before;
    }
    *tokens = out;
    Ok(())
}

/// Turn the image placeholders of an encoded chat prompt into the images' media token ids
/// (moving the reusable prefix boundaries) and return the images to encode at admission.
pub(crate) fn apply_images(sched: &super::engine::SharedScheduler, files: &[Vec<u8>], enc: &mut super::chat::EncodedChat) -> Result<Vec<PendingImage>> {
    let Some(v) = sched.vision().filter(|_| !files.is_empty()) else { return Ok(Vec::new()) };
    let p = prepare(&v.store, files, sched.ctx_size)?;
    let mut sys = enc.system_prefix_len;
    let mut cc = enc.cache_control_prefix_len.unwrap_or(0);
    splice(&mut enc.tokens, v.pad_id, &p.ids, &mut [&mut sys, &mut cc])?;
    enc.system_prefix_len = sys;
    enc.cache_control_prefix_len = enc.cache_control_prefix_len.map(|_| cc);
    Ok(p.images)
}

/// `root` with every message that carries images rewritten to one text content in which each
/// image is `marker`, flattened as the reference flattens it (text parts joined by `\n` except
/// next to an image): OpenAI `image_url` / `input_image` parts, Anthropic `image` blocks, Ollama
/// `images` (before the message text). The chat template then renders the marker as text.
pub fn flatten_media(root: &Json, marker: &str) -> Json {
    let Json::Object(fields) = root else { return root.clone() };
    let msgs = |v: &Json| -> Json {
        let Json::Array(items) = v else { return v.clone() };
        Json::Array(items.iter().map(|m| flatten_message(m, marker)).collect())
    };
    Json::Object(fields.iter().map(|(k, v)| (k.clone(), if k == "messages" { msgs(v) } else { v.clone() })).collect())
}

fn ptype(p: &Json) -> &str {
    p.get("type").and_then(Json::as_str).unwrap_or("")
}

fn is_image_part(p: &Json) -> bool {
    matches!(ptype(p), "image_url" | "input_image" | "image")
}

fn is_text_part(p: &Json) -> bool {
    matches!(ptype(p), "text" | "input_text" | "output_text")
}

fn has_image(parts: &[Json]) -> bool {
    parts.iter().any(|p| is_image_part(p) || (ptype(p) == "tool_result" && p.get("content").and_then(Json::as_array).is_some_and(has_image)))
}

fn text_block(t: String) -> Json {
    Json::Object(vec![("type".into(), Json::String("text".into())), ("text".into(), Json::String(t))])
}

/// Each run of text / image parts becomes one text part (images as `marker`, texts joined by `\n`
/// except next to an image); other blocks (tool use / results, thinking) stay in place, a
/// `tool_result`'s own images becoming `marker` text inside it.
fn flatten_parts(parts: &[Json], marker: &str) -> Vec<Json> {
    let mut out = Vec::new();
    let mut group: Option<(String, bool)> = None;
    let flush = |g: &mut Option<(String, bool)>, out: &mut Vec<Json>| {
        if let Some((t, _)) = g.take() {
            out.push(text_block(t));
        }
    };
    for p in parts {
        if is_image_part(p) || is_text_part(p) {
            let (t, last_media) = group.get_or_insert((String::new(), false));
            if is_image_part(p) {
                t.push_str(marker);
                *last_media = true;
            } else {
                if !*last_media && !t.is_empty() {
                    t.push('\n');
                }
                t.push_str(p.get("text").and_then(Json::as_str).unwrap_or(""));
                *last_media = false;
            }
            continue;
        }
        flush(&mut group, &mut out);
        match (ptype(p), p) {
            ("tool_result", Json::Object(f)) if p.get("content").and_then(Json::as_array).is_some_and(has_image) => {
                let sub = p.get("content").and_then(Json::as_array).unwrap_or(&[]);
                let sub: Vec<Json> = sub.iter().map(|q| if is_image_part(q) { text_block(marker.to_string()) } else { q.clone() }).collect();
                out.push(Json::Object(f.iter().map(|(k, v)| (k.clone(), if k == "content" { Json::Array(sub.clone()) } else { v.clone() })).collect()));
            }
            _ => out.push(p.clone()),
        }
    }
    flush(&mut group, &mut out);
    out
}

fn flatten_message(m: &Json, marker: &str) -> Json {
    let Json::Object(fields) = m else { return m.clone() };
    let n_images = m.get("images").and_then(Json::as_array).map_or(0, |a| a.len());
    let prefix = marker.repeat(n_images);
    let content = match m.get("content") {
        Some(Json::Array(parts)) if has_image(parts) => {
            let flat = flatten_parts(parts, marker);
            match flat.as_slice() {
                [only] if ptype(only) == "text" => Json::String(prefix + only.get("text").and_then(Json::as_str).unwrap_or("")),
                _ if n_images == 0 => Json::Array(flat),
                _ => Json::Array([vec![text_block(prefix)], flat].concat()),
            }
        }
        Some(Json::String(t)) if n_images > 0 => Json::String(prefix + t),
        None | Some(Json::Null) if n_images > 0 => Json::String(prefix),
        _ => return m.clone(),
    };
    Json::Object(
        fields
            .iter()
            .filter(|(k, _)| k != "images")
            .map(|(k, v)| (k.clone(), if k == "content" { content.clone() } else { v.clone() }))
            .chain(if m.get("content").is_none() { Some(("content".to_string(), content.clone())) } else { None })
            .collect(),
    )
}

/// Give request threads image input when `model` has a vision projector (`--mmproj`).
pub(crate) fn attach_front(sched: &super::engine::SharedScheduler, model: &crate::nn::LlamaModel, tok: &crate::tokenizer::Tokenizer) -> Result<()> {
    let Some(store) = &model.media else { return Ok(()) };
    let cfg = store.config().ok_or_else(|| Error::Internal("media store without a projector".into()))?;
    let (_, pad, _) = cfg.kind.marker_parts();
    let pad_id = tok.token_to_id(pad).ok_or_else(|| Error::Format(format!("the tokenizer has no {pad} token")))?;
    sched.set_vision(super::engine::VisionFront { store: store.clone(), marker: cfg.kind.prompt_marker(), pad_id });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{image_bytes_from_url, splice};
    use crate::json::parse;
    use crate::serve::chat::{parse_messages, parse_messages_media, MediaParts};

    #[test]
    fn data_uris_and_bare_base64_decode_remote_urls_are_refused() {
        assert_eq!(image_bytes_from_url("data:image/png;base64,aGk=").ok(), Some(b"hi".to_vec()));
        assert_eq!(image_bytes_from_url("aGk=").ok(), Some(b"hi".to_vec()));
        for (u, want) in [
            ("https://example.com/a.png", "remote image URLs"),
            ("file:///tmp/a.png", "file://"),
            ("data:text/plain;base64,aGk=", "Invalid uri format"),
            ("data:image/png,hi", "base64"),
            ("data:image/png;base64", "Invalid uri-encoded"),
            ("", "without a url"),
            ("%%%", "Invalid base64"),
        ] {
            let e = image_bytes_from_url(u).err().map(|e| e.to_string()).unwrap_or_default();
            assert!(e.contains(want), "{u}: {e}");
        }
    }

    #[test]
    fn image_parts_become_markers_joined_as_the_reference_does() {
        let body = r#"{"messages":[{"role":"user","content":[
            {"type":"text","text":"first"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,aGk="}},
            {"type":"text","text":"after image"},
            {"type":"text","text":"next"}]}]}"#;
        let root = parse(body).unwrap_or(crate::json::Json::Null);
        let mut m = MediaParts { marker: "<IMG>".into(), files: Vec::new() };
        let msgs = parse_messages_media(&root, Some(&mut m)).unwrap_or_default();
        assert_eq!(msgs[0].content, "first<IMG>after image\nnext");
        assert_eq!(m.files, vec![b"hi".to_vec()]);
        // without a projector: the reference's error
        let e = parse_messages(&root).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("image input is not supported"), "{e}");
    }

    #[test]
    fn flatten_media_rewrites_openai_anthropic_and_ollama_messages() {
        let root = parse(
            r#"{"model":"m","messages":[
            {"role":"system","content":"sys"},
            {"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"x"}},{"type":"text","text":"b"},{"type":"text","text":"c"}]},
            {"role":"user","content":[{"type":"image","source":{"type":"base64","data":"x"}},{"type":"text","text":"q"}]},
            {"role":"user","content":"hello","images":["x","y"]},
            {"role":"user","content":[{"type":"text","text":"only text"}]}]}"#,
        )
        .unwrap_or(crate::json::Json::Null);
        let out = super::flatten_media(&root, "<M>");
        let msgs = out.get("messages").and_then(crate::json::Json::as_array).map(<[_]>::to_vec).unwrap_or_default();
        let content = |i: usize| msgs[i].get("content").and_then(crate::json::Json::as_str).map(str::to_string);
        assert_eq!(content(0).as_deref(), Some("sys"));
        assert_eq!(content(1).as_deref(), Some("a<M>b\nc"));
        assert_eq!(content(2).as_deref(), Some("<M>q"));
        assert_eq!(content(3).as_deref(), Some("<M><M>hello"));
        assert!(msgs[3].get("images").is_none());
        assert_eq!(content(4), None, "text-only arrays are left to the template");
        assert_eq!(out.get("model").and_then(crate::json::Json::as_str), Some("m"));
    }

    /// Images next to tool calls / results and in assistant `output_text` messages keep their
    /// markers, and the other blocks stay (the template would otherwise drop the image).
    #[test]
    fn flatten_keeps_tool_blocks_and_images_inside_tool_results() {
        let root = parse(
            r#"{"messages":[
            {"role":"assistant","content":[{"type":"output_text","text":"seen"},{"type":"image_url","image_url":{"url":"x"}}]},
            {"role":"user","content":[
                {"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"shot:"},{"type":"image","source":{"type":"base64","data":"x"}}]},
                {"type":"text","text":"and"},{"type":"image","source":{"type":"base64","data":"x"}},
                {"type":"tool_use","id":"t2","name":"f","input":{}}]}]}"#,
        )
        .unwrap_or(crate::json::Json::Null);
        let out = super::flatten_media(&root, "<M>").to_json();
        assert!(out.contains(r#""content":"seen<M>""#), "{out}");
        assert!(out.contains(r#"{"type":"text","text":"shot:"},{"type":"text","text":"<M>"}"#), "{out}");
        assert!(out.contains(r#"{"type":"text","text":"and<M>"}"#), "{out}");
        assert!(out.contains(r#""type":"tool_use""#) && out.contains(r#""tool_use_id":"t1""#), "{out}");
        assert_eq!(out.matches("<M>").count(), 3);
    }

    #[test]
    fn splice_expands_placeholders_and_moves_boundaries() {
        let mut t = vec![1, 9, 2, 3, 9, 4];
        let (mut a, mut b, mut c) = (2usize, 5usize, 0usize);
        splice(&mut t, 9, &[vec![100, 101, 102], vec![200, 201]], &mut [&mut a, &mut b, &mut c]).unwrap_or(());
        assert_eq!(t, vec![1, 100, 101, 102, 2, 3, 200, 201, 4]);
        assert_eq!((a, b, c), (4, 8, 0));
        let mut u = vec![9, 9];
        assert!(splice(&mut u, 9, &[vec![1]], &mut []).is_err(), "placeholder count must match");
    }
}
