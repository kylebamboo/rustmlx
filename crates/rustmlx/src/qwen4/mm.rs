//! Image tokens in Qwen4 forwards (docs/VISION.md §5.2): media token ids become the image's
//! projector rows (and the image placeholder id for N-gram PLE hashing), and positions follow
//! interleaved M-RoPE: an image of `nx x ny` tokens starting at position `p0` places token `k`
//! at `(t, h, w) = (p0, p0 + k / nx, p0 + k % nx)` and advances the position by `max(nx, ny)`.
//! A forward whose tokens and cache hold no image takes none of these paths.

use crate::nn::{KvCache, LlamaModel};
use crate::vision::media::{self, MediaEntry};
use crate::{Array, Device, Error, Result};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

fn store(model: &LlamaModel) -> Result<&crate::vision::media::MediaStore> {
    model.media.as_deref().ok_or_else(|| Error::InvalidArgument("image tokens in the prompt, but no vision projector (--mmproj) is loaded".into()))
}

/// `toks` with every media id replaced by the image placeholder token.
pub(crate) fn model_tokens<'a>(model: &LlamaModel, toks: &'a [u32]) -> Result<Cow<'a, [u32]>> {
    if !toks.iter().any(|&t| media::is_media(t)) {
        return Ok(Cow::Borrowed(toks));
    }
    let ph = store(model)?.placeholder();
    Ok(Cow::Owned(toks.iter().map(|&t| if media::is_media(t) { ph } else { t }).collect()))
}

struct Entries<'m>(&'m LlamaModel, HashMap<u32, Arc<MediaEntry>>);

impl Entries<'_> {
    fn get(&mut self, handle: u32) -> Result<Arc<MediaEntry>> {
        if let Some(e) = self.1.get(&handle) {
            return Ok(e.clone());
        }
        let e = store(self.0)?.get(handle)?;
        self.1.insert(handle, e.clone());
        Ok(e)
    }
}

/// Embedding rows `[toks.len(), hidden]` of `toks` (model dtype): vocabulary rows for text,
/// the image's projector rows for media ids.
pub(crate) fn embed(model: &LlamaModel, toks: &[u32], dev: Device) -> Result<Array> {
    let mapped = model_tokens(model, toks)?;
    let base = model.embed.forward(&mapped, dev)?;
    if matches!(mapped, Cow::Borrowed(_)) {
        return Ok(base);
    }
    splice_rows(model, toks, &base.try_reshape(&[toks.len(), model.config.hidden_size])?)
}

/// `base` (`[toks.len(), hidden]`, rows of the text tokens) with the rows of media ids replaced
/// by the images' projector rows (cast to `base`'s dtype, otherwise unchanged). Every image must
/// be whole in `toks`.
pub(crate) fn splice_rows(model: &LlamaModel, toks: &[u32], base: &Array) -> Result<Array> {
    let dt = base.dtype();
    let d = model.config.hidden_size;
    let mut entries = Entries(model, HashMap::new());
    let mut parts: Vec<Array> = Vec::new();
    let mut prev = 0;
    for (a, e_end, h) in media::image_runs(toks)? {
        let e = entries.get(h)?;
        let n = e.n_tokens();
        if e_end - a != n {
            return Err(Error::InvalidArgument(format!("an image of {n} tokens has {} in this call (split or truncated)", e_end - a)));
        }
        if e.embeds.shape() != [n, d] {
            return Err(Error::InvalidArgument(format!(
                "image rows {:?} do not match the model width {d} (wrong --mmproj for this model?)",
                e.embeds.shape()
            )));
        }
        if a > prev {
            parts.push(base.try_slice(0, prev, a)?);
        }
        parts.push(if e.embeds.dtype() == dt { e.embeds.clone() } else { e.embeds.try_astype(dt)? });
        prev = e_end;
    }
    if prev < toks.len() {
        parts.push(base.try_slice(0, prev, toks.len())?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 0)
}

/// `(t, h, w)` positions of `toks` appended to `cache` (or to an empty context), or `None` when
/// neither holds an image: then every position is the row index, as for any text model.
pub(crate) fn positions(model: &LlamaModel, cache: Option<&KvCache>, toks: &[u32]) -> Result<Option<Vec<[u32; 3]>>> {
    let has_media = toks.iter().any(|&t| media::is_media(t));
    if !has_media && !cache.is_some_and(KvCache::has_mm_positions) {
        return Ok(None);
    }
    let next = cache.map_or(0, KvCache::mm_next_pos);
    let mut entries = Entries(model, HashMap::new());
    place(next, toks, |h| entries.get(h).map(|e| (e.nx, e.ny))).map(Some)
}

/// The position rule: text rows advance by one; image token `k` of an `nx x ny` image starting
/// at `p0` sits at `(p0, p0 + k / nx, p0 + k % nx)` and the image advances by `max(nx, ny)`.
/// `next`: the position of the next text row; `grid`: an image's `(nx, ny)`. Images are whole.
pub(crate) fn place(mut next: u32, toks: &[u32], mut grid: impl FnMut(u32) -> Result<(usize, usize)>) -> Result<Vec<[u32; 3]>> {
    let runs = media::image_runs(toks)?;
    let mut out = Vec::with_capacity(toks.len());
    let mut i = 0;
    for (a, e, h) in runs {
        for _ in i..a {
            out.push([next; 3]);
            next += 1;
        }
        let (nx, ny) = grid(h)?;
        if e - a != nx * ny {
            return Err(Error::InvalidArgument(format!("an image of {} tokens has {} in this call (split or truncated)", nx * ny, e - a)));
        }
        let p0 = next;
        for k in 0..(e - a) as u32 {
            out.push([p0, p0 + k / nx as u32, p0 + k % nx as u32]);
        }
        next = p0 + nx.max(ny) as u32;
        i = e;
    }
    for _ in i..toks.len() {
        out.push([next; 3]);
        next += 1;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// QSA pooled keys

/// Multi-axis positions of the rows of the forward in progress, for the pooled keys of blocks
/// that start at or after an image (docs/VISION.md §5.2): a block's pooled key is rotated at the
/// position of its first row. Set for the duration of one sequence's forward by [`MmPoolScope`];
/// unset, a block `b` sits at position `b * kpool` (text only).
pub(crate) struct MmPool {
    /// positions of the cached rows (`[]`: text, position = row), valid below `cached_len`
    pub(crate) cached: std::sync::Arc<Vec<[u32; 3]>>,
    pub(crate) cached_len: usize,
    /// positions of the forward's new rows `cached_len ..`
    pub(crate) new: Vec<[u32; 3]>,
    pub(crate) sections: [usize; 4],
}

impl MmPool {
    fn at(&self, row: usize) -> Option<[u32; 3]> {
        if row < self.cached_len {
            Some(self.cached.get(row).copied().unwrap_or([row as u32; 3]))
        } else {
            self.new.get(row - self.cached_len).copied()
        }
    }
}

thread_local! {
    static MM_POOL: std::cell::RefCell<Option<MmPool>> = const { std::cell::RefCell::new(None) };
}

/// Sets the [`MmPool`] of the current thread until dropped (then restores the previous one).
pub(crate) struct MmPoolScope(Option<MmPool>);

impl MmPoolScope {
    pub(crate) fn new(p: Option<MmPool>) -> MmPoolScope {
        MmPoolScope(MM_POOL.with(|c| c.replace(p)))
    }
}

impl Drop for MmPoolScope {
    fn drop(&mut self) {
        let prev = self.0.take();
        MM_POOL.with(|c| *c.borrow_mut() = prev);
    }
}

/// RoPE tables of the pooled keys of blocks `b0 .. n_pool` (`kpool` rows each) at the position of
/// each block's first row, when an [`MmPool`] is set; `None`: text positions (`b * kpool`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pool_tables(
    b0: usize,
    n_pool: usize,
    kpool: usize,
    rotary: usize,
    theta: f64,
    scaling: &crate::rope::Scaling,
    seq_len: u64,
    dev: Device,
) -> Result<Option<(Array, Array)>> {
    let flat = MM_POOL.with(|c| -> Result<Option<Vec<u32>>> {
        let g = c.borrow();
        let Some(m) = g.as_ref() else { return Ok(None) };
        let half = rotary / 2;
        let mut flat = Vec::with_capacity(n_pool.saturating_sub(b0) * half);
        for blk in b0..n_pool {
            let p = m.at(blk * kpool).ok_or_else(|| Error::Internal("QSA pool block outside the forward's positions".into()))?;
            for j in 0..half {
                flat.push(match imrope_axis(j, &m.sections) {
                    3 => 0,
                    a => p[a],
                });
            }
        }
        Ok(Some(flat))
    })?;
    let Some(flat) = flat else { return Ok(None) };
    crate::rope::check_dims(scaling, rotary)?;
    let inv = reference::rope::inv_freq(rotary, theta, scaling, seq_len);
    crate::rope::position_tables_amp(&flat, &inv, scaling.attention_factor(), dev).map(Some)
}

/// Which position axis (0 = t, 1 = h, 2 = w, 3 = none) drives rotary pair `j` under interleaved
/// M-RoPE with `sections` (pairs cycle t, h, w while each section lasts).
pub(crate) fn imrope_axis(j: usize, sections: &[usize; 4]) -> usize {
    let total: usize = sections.iter().sum();
    let s = if total == 0 { j } else { j % total };
    if s % 3 == 1 && s < 3 * sections[1] {
        1
    } else if s % 3 == 2 && s < 3 * sections[2] {
        2
    } else if s % 3 == 0 && s < 3 * sections[0] {
        0
    } else {
        3
    }
}

/// The model's M-RoPE sections, if image positions can use them: every rotary pair must follow
/// the t, h or w axis (a pair on the fourth axis would rotate text rows unlike the 1-D path).
pub(crate) fn check_sections(model: &LlamaModel) -> Result<[usize; 4]> {
    let sections = model
        .qwen4
        .as_ref()
        .and_then(|q| q.config.rope_sections)
        .ok_or_else(|| Error::Unsupported("image positions need the model's M-RoPE sections (rope.dimension_sections)".into()))?;
    let c = &model.config;
    let half = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim) / 2;
    if sections.iter().try_fold(0usize, |a, &x| a.checked_add(x)).is_none_or(|s| s > half) || (0..half).any(|j| imrope_axis(j, &sections) == 3) {
        return Err(Error::Unsupported(format!(
            "image input: rope.dimension_sections {sections:?} leave some of the {half} rotary pairs without a t / h / w axis (not supported)"
        )));
    }
    Ok(sections)
}

/// RoPE cos/sin `[n, rotary / 2]` for multi-axis positions. A text row `(p, p, p)` gets exactly
/// the bits of the 1-D table at position `p`.
pub(crate) fn tables(model: &LlamaModel, pos: &[[u32; 3]], rotary: usize, seq_len: u64, dev: Device) -> Result<(Array, Array)> {
    let c = &model.config;
    let sections = check_sections(model)?;
    crate::rope::check_dims(&c.rope_scaling, rotary)?;
    let inv = reference::rope::inv_freq(rotary, c.rope_theta, &c.rope_scaling, seq_len);
    let half = inv.len();
    let mut flat = Vec::with_capacity(pos.len() * half);
    for p in pos {
        for j in 0..half {
            flat.push(match imrope_axis(j, &sections) {
                3 => 0,
                a => p[a],
            });
        }
    }
    crate::rope::position_tables_amp(&flat, &inv, c.rope_scaling.attention_factor(), dev)
}

/// Rope tables for `t` new rows at `offset`: the 1-D tables unless `pos` is given.
pub(crate) fn rope_for(model: &LlamaModel, pos: Option<&[[u32; 3]]>, offset: u32, t: usize, rotary: usize, end: u64, dev: Device) -> Result<(Array, Array)> {
    match pos {
        Some(p) => tables(model, p, rotary, end, dev),
        None => {
            let c = &model.config;
            crate::rope::scaled_tables(offset, t, rotary, c.rope_theta, &c.rope_scaling, end, dev)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::imrope_axis;

    #[test]
    fn image_tokens_take_grid_positions_and_advance_by_the_longer_side() {
        use crate::vision::media::token_ids;
        // text 0, 1; a 3 x 2 image (6 tokens) at p0 = 2; text resumes at 2 + 3 = 5
        let toks = [vec![7, 8], token_ids(0, 6), vec![9]].concat();
        let p = super::place(0, &toks, |_| Ok((3, 2))).unwrap_or_default();
        assert_eq!(p, vec![[0; 3], [1; 3], [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4], [5; 3]]);
        // continuing a context at position 40: a tall 1 x 4 image advances by 4
        let r = super::place(40, &[token_ids(1, 4), vec![9]].concat(), |_| Ok((1, 4))).unwrap_or_default();
        assert_eq!(r.first(), Some(&[40; 3]));
        assert_eq!(r.last(), Some(&[44; 3]));
        // two copies of one image back to back
        let two = [token_ids(2, 2), token_ids(2, 2)].concat();
        assert_eq!(super::place(0, &two, |_| Ok((2, 1))).unwrap_or_default(), vec![[0, 0, 0], [0, 0, 1], [2, 2, 2], [2, 2, 3]]);
        let six = token_ids(0, 6);
        assert!(super::place(0, &six[..4], |_| Ok((3, 2))).is_err(), "truncated image");
        assert!(super::place(0, &six[2..], |_| Ok((3, 2))).is_err(), "image without its start");
    }

    #[test]
    fn imrope_sections_cycle_t_h_w() {
        let s = [11, 11, 10, 0];
        let axes: Vec<usize> = (0..32).map(|j| imrope_axis(j, &s)).collect();
        assert_eq!(&axes[..6], &[0, 1, 2, 0, 1, 2]);
        assert_eq!(&axes[27..], &[0, 1, 2, 0, 1]);
        assert!(axes.iter().all(|&a| a < 3));
        assert_eq!(imrope_axis(0, &[0, 1, 1, 0]), 3);
    }
}
