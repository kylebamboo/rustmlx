//! Weight byte accounting of a [`LlamaModel`] (owned vs file-mapped, deduplicated by buffer).

use super::LlamaModel;
use crate::Array;

impl LlamaModel {
    /// Weight bytes held by `self`'s base model (excluding any attached [`LlamaModel::adapter`]), deduplicated
    /// by underlying buffer allocation: [`LlamaModel::weight_bytes`] without the adapter.
    pub fn base_weight_bytes(&self) -> usize {
        let (owned, mapped) = self.count_weight_bytes(false);
        owned.saturating_add(mapped)
    }

    /// Weight bytes held by `self` (including any attached [`LlamaModel::adapter`]), deduplicated by underlying
    /// buffer allocation so multiple views into one mapped `.safetensors` shard or looped weight sharing are
    /// counted once: the buffers this process owns (repacked weights) plus the bytes of the mapped weight files
    /// that arrays view ([`LlamaModel::weight_bytes_split`]).
    pub fn weight_bytes(&self) -> usize {
        let (owned, mapped) = self.count_weight_bytes(true);
        owned.saturating_add(mapped)
    }

    /// [`LlamaModel::weight_bytes`] as `(owned, mapped)`: `owned` is anonymous memory this process holds
    /// (repacked or copied weights); `mapped` is the bytes of tensors viewed in place from a mapped weight file
    /// (Q4_K GGUF weights, safetensors, F16 / BF16 GGUF tensors): clean file pages that are resident on demand,
    /// shared with the page cache and evictable, not part of the process footprint. Only the viewed tensors count,
    /// not the unused rest of a file (tensors that were repacked out of it).
    pub fn weight_bytes_split(&self) -> (usize, usize) {
        self.count_weight_bytes(true)
    }

    fn count_weight_bytes(&self, include_adapter: bool) -> (usize, usize) {
        let mut seen_bufs = std::collections::HashSet::new();
        let mut seen_views = std::collections::HashSet::new();
        let (mut owned, mut mapped) = (0usize, 0usize);
        let orig_map = if !include_adapter {
            self.adapter.as_ref().map_or_else(Vec::new, |ad| ad.saved_installed_originals())
        } else {
            Vec::new()
        };
        let mut add = |mut a: Array| {
            if let Some((_, orig)) = orig_map.iter().find(|(id, _)| *id == a.ptr_id() as usize) {
                a = orig.clone();
            }
            while let Some((crate::array::Prim::View, mut ins)) = a.pending() {
                let Some(src) = ins.pop() else { break };
                a = src;
            }
            if let Some(s) = a.storage() {
                if s.is_mapped_file() {
                    // a file mapping counts what arrays view of it: its other bytes were repacked elsewhere
                    let bytes = crate::alloc::bucket(a.size().saturating_mul(a.dtype().size()));
                    if seen_views.insert((std::sync::Arc::as_ptr(&s) as usize, a.offset(), bytes)) {
                        mapped = mapped.saturating_add(bytes);
                    }
                } else if seen_bufs.insert(std::sync::Arc::as_ptr(&s) as usize) {
                    owned = owned.saturating_add(s.buffer().len());
                }
            } else {
                owned = owned.saturating_add(crate::alloc::bucket(a.size().saturating_mul(a.dtype().size())));
            }
        };
        for a in crate::lora::base_arrays(self) {
            add(a);
        }
        if let Some(q4) = &self.qwen4 {
            add(q4.unit_d.clone());
        }
        if let Some(ik) = &self.inkling2 {
            add(ik.unit_d.clone());
            add(ik.unit_hd.clone());
        }
        if include_adapter && let Some(ad) = &self.adapter {
            for a in ad.resident_arrays() {
                add(a);
            }
        }
        (owned, mapped)
    }
}
