//! Vision projectors (`--mmproj`): load a GGUF multimodal projector, preprocess an image and
//! encode it into rows of the language model's embedding space (docs/VISION.md).
//!
//! Supported projector types: `qwen3vl_merger` (Qwen3-VL / Qwen4 ViT + 2x2 patch merger),
//! `gemma4v` (Gemma 4 ViT + 3x3 average-pool embedder) and `muse-glimmer-1.5` (Muse Glimmer 1.5
//! windowed ViT + 2x2 pixel shuffle + GELU adapter). The encoders are built from the T2
//! array primitives, so under [`ExecMode::Exact`] the GPU and CPU streams agree bit for bit;
//! under [`ExecMode::Fast`] the matmuls and attention take the T1 paths.

mod gemma;
mod glimmer;
mod pixtral;
pub mod media;
pub mod preprocess;
mod qwen;
mod weights;

use crate::gguf::Gguf;
use crate::image::RgbImage;
use crate::{Array, Device, Error, ExecMode, Result};
use preprocess::{Filter, SizeRule};
use std::path::Path;

/// The projector architecture of an mmproj file (`clip.projector_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectorKind {
    /// `qwen3vl_merger`
    Qwen3Vl,
    /// `gemma4v`
    Gemma4V,
    /// `muse-glimmer-1.5`
    MuseGlimmer15,
    /// `pixtral` (Mistral Small 4)
    Pixtral,
}

/// The text standing for an image in a Muse Glimmer 1.5 prompt: `<__media_` + 128 random bits + `__>`,
/// drawn once per process (the reference server does the same), so no text a user, system prompt or tool
/// result carries can equal it. The chat template neutralises `<|` in message text, so the special tokens
/// cannot be written there: the marker is expanded to the image tokens after the template ran
/// ([`expand_media_marker`]).
pub fn media_marker() -> &'static str {
    use std::hash::{BuildHasher, Hasher};
    static MARKER: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    MARKER.get_or_init(|| {
        let word = || std::collections::hash_map::RandomState::new().build_hasher().finish();
        format!("<__media_{:016x}{:016x}__>", word(), word())
    })
}

/// `rendered` with [`media_marker`] written as the image start, placeholder and end tokens, when `tok` is
/// a Muse Glimmer vocabulary; any other text (a literal `<__media__>` included) is returned unchanged.
pub fn expand_media_marker<'a>(tok: &crate::tokenizer::Tokenizer, rendered: &'a str) -> std::borrow::Cow<'a, str> {
    let (b, p, e) = ProjectorKind::MuseGlimmer15.marker_parts();
    let marker = media_marker();
    if !rendered.contains(marker) || [b, p, e].iter().any(|t| tok.added_token_id(t).is_none()) {
        return std::borrow::Cow::Borrowed(rendered);
    }
    std::borrow::Cow::Owned(rendered.replace(marker, &format!("{b}{p}{e}")))
}

/// `clip.projector_type` values and their encoders (projector names, not text `model_type`s).
const PROJECTORS: [(&str, ProjectorKind); 4] = [
    ("qwen3vl_merger", ProjectorKind::Qwen3Vl),
    ("gemma4v", ProjectorKind::Gemma4V),
    ("muse-glimmer-1.5", ProjectorKind::MuseGlimmer15),
    ("pixtral", ProjectorKind::Pixtral),
];

impl ProjectorKind {
    /// The text an image becomes in a prompt before the chat template renders it.
    pub fn prompt_marker(self) -> String {
        match self {
            ProjectorKind::MuseGlimmer15 => media_marker().to_string(),
            _ => {
                let (b, p, e) = self.marker_parts();
                format!("{b}{p}{e}")
            }
        }
    }

    /// The text an image part of a message becomes before the chat template renders it: the
    /// image start token, the image placeholder (expanded into the image's media token ids
    /// after tokenisation) and the image end token.
    pub fn marker_parts(self) -> (&'static str, &'static str, &'static str) {
        match self {
            ProjectorKind::Qwen3Vl => ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"),
            ProjectorKind::Gemma4V => ("<|image>", "<|image|>", "<image|>"),
            ProjectorKind::MuseGlimmer15 => ("<|image_start|>", "<|patch|>", "<|image_end|>"),
            ProjectorKind::Pixtral => ("", "[IMG]", "[IMG_END]"),
        }
    }
}

/// Projector rows kept for reuse across requests (bytes). The router and the post-load memory check
/// charge this per vision model. It bounds the rows kept for reuse (idle entries are evicted past
/// it); rows held by in-flight requests stay until they end, so a burst of concurrent images can
/// exceed it briefly. One image of the most tokens (8192 at width 2560, f32) is 84 MiB, so 256 MiB
/// keeps a few large images (typical ones are about 10 MiB); a much wider projector keeps fewer.
pub const DEFAULT_MEDIA_BUDGET: usize = 256 << 20;

/// Load the mmproj at `path` and give `model` image input (`model.media`): checks that the
/// projector fits the language model (kind and width) and that the tokenizer has its tokens.
pub fn attach(
    model: &mut crate::nn::LlamaModel,
    tok: &crate::tokenizer::Tokenizer,
    path: &Path,
    exec: ExecMode,
    limits: (Option<usize>, Option<usize>),
) -> Result<std::sync::Arc<media::MediaStore>> {
    let mut vm = VisionModel::load(path, model.device)?;
    vm.set_exec_mode(exec);
    vm.set_token_limits(limits.0, limits.1)?;
    let c = &vm.config;
    let fits = match c.kind {
        ProjectorKind::Qwen3Vl => model.qwen4.is_some(),
        ProjectorKind::Gemma4V => model.gemma4.is_some(),
        ProjectorKind::MuseGlimmer15 => model.muse.is_some(),
        ProjectorKind::Pixtral => model.deepseek2.as_ref().is_some_and(|d| d.config.mistral4),
    };
    if !fits {
        return Err(Error::Unsupported(format!("--mmproj: a {:?} projector does not belong to this model architecture", c.kind)));
    }
    if c.kind == ProjectorKind::Qwen3Vl {
        crate::qwen4::mm::check_sections(model).map_err(|e| Error::Unsupported(format!("--mmproj: {e}")))?;
    }
    if c.projection_dim != model.config.hidden_size {
        return Err(Error::InvalidArgument(format!(
            "--mmproj: projector output width {} != model hidden size {}",
            c.projection_dim, model.config.hidden_size
        )));
    }
    let (beg, pad, end) = c.kind.marker_parts();
    let mut ids = [0u32; 3];
    for (slot, t) in ids.iter_mut().zip([beg, pad, end]) {
        if t.is_empty() {
            continue;
        }
        *slot = tok.token_to_id(t).ok_or_else(|| Error::Format(format!("--mmproj: the tokenizer has no {t} token")))?;
    }
    let store = std::sync::Arc::new(media::MediaStore::with_encoder(ids[1], DEFAULT_MEDIA_BUDGET, vm));
    model.media = Some(store.clone());
    Ok(store)
}

/// Vision hyper-parameters read from the `clip.vision.*` keys plus the projector defaults.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub kind: ProjectorKind,
    pub patch_size: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub eps: f32,
    pub projection_dim: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// patches merged per output token along each axis (2 for Qwen, 3 for Gemma 4)
    pub n_merge: usize,
    /// Vision RoPE base (`clip.vision.rope_theta`, default 10000; Pixtral).
    pub rope_theta: f64,
    pub size: SizeRule,
    pub filter: Filter,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Media tokens of a resized `tw x th` image: one per merged patch, plus (Pixtral) an
    /// `[IMG_BREAK]` after every row but the last. `--image-min-tokens` / `--image-max-tokens` count
    /// the merged patches only, so a Pixtral image can have up to `rows - 1` more tokens than the cap.
    pub fn tokens_for(&self, tw: usize, th: usize) -> usize {
        let a = self.patch_size * self.n_merge;
        let (nx, ny) = (tw / a, th / a);
        if self.kind == ProjectorKind::Pixtral { (nx * ny + ny).saturating_sub(1) } else { nx * ny }
    }

    /// The resized pixel size `(width, height)` of a `w x h` image: the projector's sizing rule.
    pub fn target(&self, w: usize, h: usize) -> Result<(usize, usize)> {
        match self.kind {
            ProjectorKind::MuseGlimmer15 => {
                if w == 0 || h == 0 {
                    return Err(Error::InvalidArgument(format!("cannot size a {w}x{h} image")));
                }
                let a = self.size.align;
                let max_tokens = (self.size.max_pixels / (a * a)).max(1);
                let (tw, th) = glimmer::target_pixels(w, h, a, max_tokens)
                    .ok_or_else(|| Error::InvalidArgument(format!("a {w}x{h} image cannot fit the {max_tokens}-token cap at its aspect ratio (--image-max-tokens)")))?;
                if tw > 65536 || th > 65536 {
                    return Err(Error::InvalidArgument(format!("resize target {tw}x{th} is out of range")));
                }
                Ok((tw, th))
            }
            _ => preprocess::target_size(w, h, &self.size),
        }
    }
}

/// An encoded image: `embeds` is F32 `[nx * ny, projection_dim]`, row-major over the token grid.
/// A Pixtral image has no grid in its tokens (break rows sit between the rows of merged patches), so
/// it is `nx = tokens, ny = 1` ([`VisionConfig::tokens_for`]).
pub struct ImageEmbedding {
    pub embeds: Array,
    pub nx: usize,
    pub ny: usize,
}

impl ImageEmbedding {
    pub fn n_tokens(&self) -> usize {
        self.nx * self.ny
    }
}

/// A loaded projector.
pub struct VisionModel {
    pub config: VisionConfig,
    device: Device,
    exec: ExecMode,
    enc: Encoder,
}

enum Encoder {
    Qwen(qwen::QwenVit),
    Gemma(gemma::GemmaVit),
    Glimmer(glimmer::GlimmerVit),
    Pixtral(pixtral::PixtralVit),
}

fn md(g: &Gguf, key: &str) -> Option<f64> {
    g.get(key).and_then(|v| v.as_f64())
}

fn md_usize(g: &Gguf, key: &str) -> Result<usize> {
    g.get(key)
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| Error::Format(format!("mmproj: missing or non-integer {key}")))
}

fn md_vec3(g: &Gguf, key: &str) -> Result<[f32; 3]> {
    let a = g.get(key).and_then(|v| v.as_array()).and_then(|a| a.as_f32s()).ok_or_else(|| Error::Format(format!("mmproj: missing {key}")))?;
    match a {
        [x, y, z] => Ok([*x, *y, *z]),
        _ => Err(Error::Format(format!("mmproj: {key} must have 3 values"))),
    }
}

impl VisionModel {
    /// Load an mmproj GGUF onto `device` (Exact execution until [`VisionModel::set_exec_mode`]).
    pub fn load(path: impl AsRef<Path>, device: Device) -> Result<VisionModel> {
        let g = Gguf::open(path.as_ref(), device)?;
        let config = Self::read_config(&g)?;
        let enc = match config.kind {
            ProjectorKind::Qwen3Vl => Encoder::Qwen(qwen::QwenVit::load(&g, &config)?),
            ProjectorKind::Gemma4V => Encoder::Gemma(gemma::GemmaVit::load(&g, &config)?),
            ProjectorKind::MuseGlimmer15 => Encoder::Glimmer(glimmer::GlimmerVit::load(&g, &config)?),
            ProjectorKind::Pixtral => Encoder::Pixtral(pixtral::PixtralVit::load(&g, &config)?),
        };
        Ok(VisionModel { config, device, exec: ExecMode::Exact, enc })
    }

    fn read_config(g: &Gguf) -> Result<VisionConfig> {
        let arch = g.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        if arch != "clip" {
            return Err(Error::Format(format!("mmproj: general.architecture is {arch:?}, expected \"clip\"")));
        }
        if !g.get("clip.has_vision_encoder").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Err(Error::Unsupported("mmproj has no vision encoder (audio-only projectors are not supported)".into()));
        }
        let ptype = g
            .get("clip.vision.projector_type")
            .or_else(|| g.get("clip.projector_type"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::Format("mmproj: missing clip.projector_type".into()))?;
        let kind = PROJECTORS
            .iter()
            .find(|(name, _)| *name == ptype)
            .map(|&(_, k)| k)
            .ok_or_else(|| Error::Unsupported(format!("mmproj projector type {ptype:?} is not supported (supported: qwen3vl_merger, gemma4v, muse-glimmer-1.5, pixtral)")))?;
        let patch_size = md_usize(g, "clip.vision.patch_size")?;
        let n_embd = md_usize(g, "clip.vision.embedding_length")?;
        let n_head = md_usize(g, "clip.vision.attention.head_count")?;
        let n_ff = md_usize(g, "clip.vision.feed_forward_length")?;
        let n_layer = md_usize(g, "clip.vision.block_count")?;
        let projection_dim = md_usize(g, "clip.vision.projection_dim")?;
        let eps = md(g, "clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6) as f32;
        if patch_size == 0 || n_head == 0 || n_embd % n_head != 0 || n_layer == 0 || n_layer > 256 || n_embd > 16384 {
            return Err(Error::Format("mmproj: inconsistent vision hyper-parameters".into()));
        }
        let (mean, std) = (md_vec3(g, "clip.vision.image_mean")?, md_vec3(g, "clip.vision.image_std")?);
        let (n_merge, min_tok, max_tok, round_half_even) = match kind {
            ProjectorKind::Qwen3Vl => {
                let m = g.get("clip.vision.spatial_merge_size").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
                if m != 2 {
                    return Err(Error::Format(format!("mmproj: spatial_merge_size {m} must be 2")));
                }
                // 8..4096 tokens, capped by default at 46 x 46 merged tokens
                (m, 8, 46 * 46, true)
            }
            ProjectorKind::Gemma4V => {
                let m = g.get("clip.vision.projector.scale_factor").and_then(|v| v.as_u64()).unwrap_or(3) as usize;
                (m, 70, 280, false)
            }
            ProjectorKind::MuseGlimmer15 => {
                let m = g.get("clip.vision.spatial_merge_size").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
                if m != 2 {
                    return Err(Error::Format(format!("mmproj: spatial_merge_size {m} must be 2")));
                }
                // 1..4096 tokens, capped by default at 32 x 32 merged tokens
                (m, 1, 32 * 32, false)
            }
            // the reference reads the merge size (default 1) and limits an image to 8..1024 merged patches
            ProjectorKind::Pixtral => (g.get("clip.vision.spatial_merge_size").and_then(|v| v.as_u64()).unwrap_or(1).max(1) as usize, 8, 1024, false),
        };
        let area = patch_size * patch_size * n_merge * n_merge;
        let size = SizeRule { align: patch_size * n_merge, min_pixels: min_tok * area, max_pixels: max_tok * area, round_half_even };
        let filter = match kind {
            ProjectorKind::MuseGlimmer15 => Filter::Lanczos,
            ProjectorKind::Pixtral => Filter::Bilinear,
            _ => Filter::Bicubic,
        };
        let rope_theta = md(g, "clip.vision.rope_theta").filter(|t| t.is_finite() && *t > 0.0).unwrap_or(10_000.0);
        Ok(VisionConfig { kind, patch_size, n_embd, n_head, n_ff, n_layer, eps, projection_dim, mean, std, n_merge, rope_theta, size, filter })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn exec_mode(&self) -> ExecMode {
        self.exec
    }

    /// Select Exact (T2, the default) or Fast (T1 matmuls and attention).
    pub fn set_exec_mode(&mut self, mode: ExecMode) {
        self.exec = mode;
    }

    /// Override the token budget per image (`--image-min-tokens` / `--image-max-tokens`).
    /// Refused for `muse-glimmer-1.5`, whose sizing rule has no minimum.
    pub fn set_token_limits(&mut self, min_tokens: Option<usize>, max_tokens: Option<usize>) -> Result<()> {
        let c = &mut self.config;
        if c.kind == ProjectorKind::MuseGlimmer15 && min_tokens.is_some_and(|n| n > 1) {
            return Err(Error::Unsupported(
                "--image-min-tokens is not supported by the muse-glimmer-1.5 projector (its sizing rule has no minimum; use --image-max-tokens)".into(),
            ));
        }
        let area = c.patch_size * c.patch_size * c.n_merge * c.n_merge;
        if let Some(n) = max_tokens.filter(|&n| n > 0) {
            c.size.max_pixels = n * area;
        }
        if let Some(n) = min_tokens.filter(|&n| n > 0) {
            c.size.min_pixels = n * area;
        }
        c.size.min_pixels = c.size.min_pixels.min(c.size.max_pixels);
        Ok(())
    }

    /// The resized pixel size and token grid `(nx, ny)` of a `w x h` image.
    pub fn grid(&self, w: usize, h: usize) -> Result<((usize, usize), (usize, usize))> {
        let (tw, th) = self.config.target(w, h)?;
        let a = self.config.patch_size * self.config.n_merge;
        Ok(((tw, th), (tw / a, th / a)))
    }

    /// Preprocess and encode one image.
    pub fn encode(&self, img: &RgbImage) -> Result<ImageEmbedding> {
        let c = &self.config;
        let ((tw, th), _) = self.grid(img.width as usize, img.height as usize)?;
        let resized = if (tw, th) == (img.width as usize, img.height as usize) { img.clone() } else { preprocess::resize(img, tw, th, c.filter)? };
        self.encode_sized(&resized)
    }

    /// Encode an image already resized to its projector input size (`MediaStore::prepare`): its
    /// own size is the grid, no sizing rule runs again (the rule is not idempotent at the
    /// max-pixels clamp, so re-sizing a resized image could change its token count).
    pub fn encode_sized(&self, img: &RgbImage) -> Result<ImageEmbedding> {
        let c = &self.config;
        let (tw, th) = (img.width as usize, img.height as usize);
        let a = c.patch_size * c.n_merge;
        if tw == 0 || th == 0 || tw % a != 0 || th % a != 0 {
            return Err(Error::InvalidArgument(format!("a pre-sized image must be a multiple of {a} pixels per edge, got {tw}x{th}")));
        }
        let planar = preprocess::normalize_planar(img, c.mean, c.std);
        let embeds = match &self.enc {
            Encoder::Qwen(m) => m.forward(c, &planar, tw, th, self.device, self.exec)?,
            Encoder::Gemma(m) => m.forward(c, &planar, tw, th, self.device, self.exec)?,
            Encoder::Glimmer(m) => m.forward(c, &planar, tw, th, self.device, self.exec)?,
            Encoder::Pixtral(m) => m.forward(c, &planar, tw, th, self.device, self.exec)?,
        };
        Ok(if c.kind == ProjectorKind::Pixtral { ImageEmbedding { embeds, nx: c.tokens_for(tw, th), ny: 1 } } else { ImageEmbedding { embeds, nx: tw / a, ny: th / a } })
    }
}
