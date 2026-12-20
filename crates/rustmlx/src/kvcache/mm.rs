//! Multi-axis RoPE positions of image rows (docs/VISION.md §5.2).

use super::KvCache;

impl KvCache {
    /// Drop the positions of rows at or past `len` and forget them entirely when every remaining
    /// row is text (`[i; 3]`): call after any rewind, so a cache whose image rows were rewound
    /// away is a text cache again (plain RoPE, persistable, context-shiftable).
    pub(crate) fn mm_trim(&mut self) {
        if self.mm_pos.is_empty() {
            return;
        }
        if self.mm_pos.len() > self.len {
            std::sync::Arc::make_mut(&mut self.mm_pos).truncate(self.len);
        }
        if self.mm_pos.iter().enumerate().all(|(i, p)| *p == [i as u32; 3]) {
            self.mm_pos = Default::default();
        }
    }

    /// The positions of rows `0 .. len` to store with a prefix snapshot of length `len`.
    pub(crate) fn mm_prefix(&self, len: usize) -> std::sync::Arc<Vec<[u32; 3]>> {
        let rows = &self.mm_pos[..self.mm_pos.len().min(len)];
        if rows.iter().enumerate().all(|(i, p)| *p == [i as u32; 3]) {
            Default::default()
        } else if rows.len() == self.mm_pos.len() {
            self.mm_pos.clone()
        } else {
            std::sync::Arc::new(rows.to_vec())
        }
    }

    /// The `(t, h, w)` RoPE position of row `i < len`.
    pub(crate) fn mm_pos_at(&self, i: usize) -> [u32; 3] {
        match self.mm_pos.get(i) {
            Some(&p) if !self.mm_pos.is_empty() => p,
            _ => [i as u32; 3],
        }
    }

    /// Whether any row of this cache was placed by multi-axis positions (an image).
    pub(crate) fn has_mm_positions(&self) -> bool {
        !self.mm_pos.is_empty()
    }

    /// The position the next text row takes: `len` for text-only caches, else one past the
    /// largest component of the last row (an image advances by `max(nx, ny)`).
    pub(crate) fn mm_next_pos(&self) -> u32 {
        if self.mm_pos.is_empty() || self.len == 0 {
            return self.len as u32;
        }
        let p = self.mm_pos_at(self.len - 1);
        p[0].max(p[1]).max(p[2]) + 1
    }

    /// Record the positions of `new` rows about to be committed at `len ..` (call before the
    /// commit that advances `len`).
    pub(crate) fn mm_record(&mut self, new: &[[u32; 3]]) {
        if self.mm_pos.is_empty() {
            if new.iter().enumerate().all(|(i, p)| *p == [(self.len + i) as u32; 3]) {
                return;
            }
            self.mm_pos = std::sync::Arc::new((0..self.len as u32).map(|i| [i; 3]).collect());
        }
        let v = std::sync::Arc::make_mut(&mut self.mm_pos);
        v.truncate(self.len);
        v.extend_from_slice(new);
    }
}
