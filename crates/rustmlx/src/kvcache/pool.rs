//! Refcounted block-table paged KV cache pool (Plan E).
//!
//! Allocates fixed-size physical blocks (`default = 256` tokens) per layer in unified memory
//! (`[num_blocks, Hkv, block_size, D]`) with Copy-on-Write reference counting for prefix sharing
//! across concurrent serving slots. Every op is built from contracted primitives (`WriteSlice`,
//! `TakeRows`, `Slice`, `Concat`), so single-sequence reads match contiguous [`super::KvCache`]
//! `0-ULP` on GPU and CPU.

use crate::{Array, Device, Dtype, Error, Result};

/// Default logical tokens per physical KV block (`256`).
pub const KV_BLOCK_SIZE: usize = 256;

/// Reference-counted physical block allocator for a [`PagedKvPool`].
#[derive(Clone, Debug)]
pub struct BlockAllocator {
    free: Vec<u32>,
    refs: Vec<u32>,
}

impl BlockAllocator {
    /// Create an allocator managing `num_blocks` physical blocks (`0..num_blocks`).
    pub fn new(num_blocks: usize) -> Result<Self> {
        let n = u32::try_from(num_blocks)
            .map_err(|_| Error::InvalidArgument(format!("num_blocks {num_blocks} exceeds u32::MAX")))?;
        // Push in reverse so block 0 is allocated first (deterministic).
        let free: Vec<u32> = (0..n).rev().collect();
        Ok(BlockAllocator { free, refs: vec![0; num_blocks] })
    }

    pub fn capacity(&self) -> usize {
        self.refs.len()
    }

    pub fn num_free(&self) -> usize {
        self.free.len()
    }

    pub fn refcount(&self, block_id: u32) -> u32 {
        self.refs.get(block_id as usize).copied().unwrap_or(0)
    }

    /// Allocate one free block with `refcount = 1`.
    pub fn alloc(&mut self) -> Result<u32> {
        let Some(id) = self.free.pop() else {
            return Err(Error::Unsupported(format!(
                "PagedKvPool exhausted ({} blocks in use)",
                self.refs.len()
            )));
        };
        self.refs[id as usize] = 1;
        Ok(id)
    }

    /// Increment the reference count of an allocated block (for CoW prefix sharing).
    pub fn retain(&mut self, block_id: u32) -> Result<()> {
        let slot = self
            .refs
            .get_mut(block_id as usize)
            .ok_or_else(|| Error::InvalidArgument(format!("invalid block_id {block_id}")))?;
        if *slot == 0 {
            return Err(Error::Internal(format!("retain on freed block {block_id}")));
        }
        *slot = slot
            .checked_add(1)
            .ok_or_else(|| Error::Internal(format!("refcount overflow on block {block_id}")))?;
        Ok(())
    }

    /// Decrement the reference count of `block_id`, returning it to the free list at 0.
    pub fn release(&mut self, block_id: u32) -> Result<()> {
        let slot = self
            .refs
            .get_mut(block_id as usize)
            .ok_or_else(|| Error::InvalidArgument(format!("invalid block_id {block_id}")))?;
        if *slot == 0 {
            return Err(Error::Internal(format!("double-free of block {block_id}")));
        }
        *slot -= 1;
        if *slot == 0 {
            self.free.push(block_id);
        }
        Ok(())
    }

    /// Copy-on-Write check before mutating `block_id`:
    /// - Returns `Ok(None)` if `refcount == 1` (caller may write in place).
    /// - Returns `Ok(Some(new_id))` if `refcount > 1` (decrements old refcount and allocates
    ///   a unique `new_id`; caller must copy old block contents into `new_id` before writing).
    pub fn cow_fork(&mut self, block_id: u32) -> Result<Option<u32>> {
        let rc = *self
            .refs
            .get(block_id as usize)
            .ok_or_else(|| Error::InvalidArgument(format!("invalid block_id {block_id}")))?;
        if rc == 0 {
            return Err(Error::Internal(format!("cow_fork on freed block {block_id}")));
        }
        if rc == 1 {
            return Ok(None);
        }
        let new_id = self.alloc()?;
        self.release(block_id)?;
        Ok(Some(new_id))
    }
}

/// Per-sequence logical-to-physical block table.
#[derive(Clone, Debug, Default)]
pub struct SeqBlocks {
    pub blocks: Vec<u32>,
    pub len: usize,
}

impl SeqBlocks {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a CoW-shared fork of `self`, retaining every physical block in `alloc`.
    pub fn fork(&self, alloc: &mut BlockAllocator) -> Result<Self> {
        let mut retained = Vec::with_capacity(self.blocks.len());
        for &b in &self.blocks {
            if let Err(e) = alloc.retain(b) {
                for prev in retained {
                    let _ = alloc.release(prev);
                }
                return Err(e);
            }
            retained.push(b);
        }
        Ok(SeqBlocks { blocks: retained, len: self.len })
    }

    /// Release all blocks owned by `self` back to `alloc` without leaking remaining blocks on error.
    pub fn release(&mut self, alloc: &mut BlockAllocator) -> Result<()> {
        let mut first_err = None;
        for b in self.blocks.drain(..) {
            if let Err(e) = alloc.release(b)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        self.len = 0;
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// Multi-layer paged KV pool (`[num_blocks, Hkv, block_size, D]` per layer).
pub struct PagedKvPool {
    layers: usize,
    hkv: usize,
    head_dim: usize,
    block_size: usize,
    dtype: Dtype,
    device: Device,
    pub alloc: BlockAllocator,
    k_pool: Vec<Array>,
    v_pool: Vec<Array>,
}

impl PagedKvPool {
    /// Allocate a zero-initialized `PagedKvPool` on `device`.
    pub fn new(
        layers: usize,
        num_blocks: usize,
        hkv: usize,
        block_size: usize,
        head_dim: usize,
        dtype: Dtype,
        device: Device,
    ) -> Result<Self> {
        if layers == 0 || num_blocks == 0 || hkv == 0 || block_size == 0 || head_dim == 0 {
            return Err(Error::InvalidArgument("PagedKvPool dimensions must be non-zero".into()));
        }
        let alloc = BlockAllocator::new(num_blocks)?;
        let zero = Array::from_slice(&[0.0f32], &[1], device)?.try_astype(dtype)?;
        let shape = [num_blocks, hkv, block_size, head_dim];
        let mut k_pool = Vec::with_capacity(layers);
        let mut v_pool = Vec::with_capacity(layers);
        for _ in 0..layers {
            let kb = zero.try_broadcast_to(&shape)?.try_contiguous()?;
            let vb = zero.try_broadcast_to(&shape)?.try_contiguous()?;
            crate::eval(&[&kb, &vb])?;
            k_pool.push(kb);
            v_pool.push(vb);
        }
        Ok(PagedKvPool { layers, hkv, head_dim, block_size, dtype, device, alloc, k_pool, v_pool })
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    /// Ensure `seq` has enough unique physical blocks for `seq.len + t` tokens, performing atomic
    /// CoW fork on any shared existing blocks in `[seq.len / bs .. need_blocks)` before any write.
    pub fn prepare_append(&mut self, seq: &mut SeqBlocks, t: usize) -> Result<()> {
        if t == 0 {
            return Ok(());
        }
        let bs = self.block_size;
        let off = seq.len;
        let end = off
            .checked_add(t)
            .ok_or_else(|| Error::InvalidArgument("prepare_append: token length overflow".into()))?;
        let first_blk = off / bs;
        let need_blocks = end.div_ceil(bs);

        // Identify all existing blocks in the write range that are shared (refcount > 1).
        let mut cow_targets: Vec<(usize, u32)> = Vec::new();
        for blk_idx in first_blk..need_blocks.min(seq.blocks.len()) {
            let id = seq.blocks[blk_idx];
            let rc = self.alloc.refcount(id);
            if rc == 0 {
                return Err(Error::Internal(format!("prepare_append: unallocated block {id}")));
            }
            if rc > 1 {
                cow_targets.push((blk_idx, id));
            }
        }
        let extra_blocks = need_blocks.saturating_sub(seq.blocks.len());
        let total_needed = cow_targets.len().saturating_add(extra_blocks);
        if total_needed > self.alloc.num_free() {
            return Err(Error::Unsupported(format!(
                "PagedKvPool exhausted (need {total_needed} blocks, {} free)",
                self.alloc.num_free()
            )));
        }

        // Allocate fresh blocks for CoW copies and extra tail blocks (rollback all on any error).
        let mut cow_new: Vec<(usize, u32, u32)> = Vec::with_capacity(cow_targets.len());
        let mut new_tail: Vec<u32> = Vec::with_capacity(extra_blocks);
        let rollback_allocs = |alloc: &mut BlockAllocator, cow: &[(usize, u32, u32)], tail: &[u32]| {
            for &(_, _, nid) in cow {
                let _ = alloc.release(nid);
            }
            for &nid in tail {
                let _ = alloc.release(nid);
            }
        };
        for &(blk_idx, old_id) in &cow_targets {
            match self.alloc.alloc() {
                Ok(new_id) => cow_new.push((blk_idx, old_id, new_id)),
                Err(e) => {
                    rollback_allocs(&mut self.alloc, &cow_new, &new_tail);
                    return Err(e);
                }
            }
        }
        for _ in 0..extra_blocks {
            match self.alloc.alloc() {
                Ok(new_id) => new_tail.push(new_id),
                Err(e) => {
                    rollback_allocs(&mut self.alloc, &cow_new, &new_tail);
                    return Err(e);
                }
            }
        }

        // Build all layer CoW copies before committing any pool or refcount mutation.
        if !cow_new.is_empty() {
            let mut next_k = self.k_pool.clone();
            let mut next_v = self.v_pool.clone();
            for &(_, old_id, new_id) in &cow_new {
                let (old_i, new_i) = (old_id as usize, new_id as usize);
                for l in 0..self.layers {
                    let res = (|| -> Result<()> {
                        let k_old = next_k[l].try_slice(0, old_i, old_i + 1)?;
                        let v_old = next_v[l].try_slice(0, old_i, old_i + 1)?;
                        next_k[l] = Array::try_write_slice(&next_k[l], &k_old, 0, new_i)?;
                        next_v[l] = Array::try_write_slice(&next_v[l], &v_old, 0, new_i)?;
                        Ok(())
                    })();
                    if let Err(e) = res {
                        rollback_allocs(&mut self.alloc, &cow_new, &new_tail);
                        return Err(e);
                    }
                }
            }
            self.k_pool = next_k;
            self.v_pool = next_v;
            for &(blk_idx, old_id, new_id) in &cow_new {
                let _ = self.alloc.release(old_id);
                seq.blocks[blk_idx] = new_id;
            }
        }
        seq.blocks.extend(new_tail);
        Ok(())
    }

    /// Write `k_new`, `v_new` (`[1, Hkv, T, D]`) into `layer`'s physical blocks for `seq` starting
    /// at `seq.len` (caller must call [`PagedKvPool::prepare_append`] once before writing layers,
    /// and advance `seq.len += t` after all layers are written).
    pub fn write_layer(&mut self, layer: usize, seq: &SeqBlocks, k_new: &Array, v_new: &Array) -> Result<()> {
        if layer >= self.layers {
            return Err(Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.layers)));
        }
        let &[b, h, t, d] = k_new.shape() else {
            return Err(Error::InvalidArgument(format!("write_layer: k_new {:?} not 4-D", k_new.shape())));
        };
        if b != 1 || h != self.hkv || d != self.head_dim || v_new.shape() != k_new.shape() {
            return Err(Error::InvalidArgument("write_layer: k_new/v_new shape mismatch".into()));
        }
        if t == 0 {
            return Ok(());
        }
        let bs = self.block_size;
        let end = seq
            .len
            .checked_add(t)
            .ok_or_else(|| Error::InvalidArgument("write_layer: token length overflow".into()))?;
        let first_blk = seq.len / bs;
        let need_blocks = end.div_ceil(bs);
        if seq.blocks.len() < need_blocks {
            return Err(Error::InvalidArgument(format!(
                "write_layer: seq has {} blocks, need {} (call prepare_append first)",
                seq.blocks.len(),
                need_blocks
            )));
        }
        for &phys_id in &seq.blocks[first_blk..need_blocks] {
            if (phys_id as usize) >= self.alloc.capacity() || self.alloc.refcount(phys_id) != 1 {
                return Err(Error::InvalidArgument(format!(
                    "write_layer: block {phys_id} is invalid or shared (refcount={}); call prepare_append first",
                    self.alloc.refcount(phys_id)
                )));
            }
        }
        let k_dt = if k_new.dtype() != self.dtype { k_new.try_astype(self.dtype)? } else { k_new.clone() };
        let v_dt = if v_new.dtype() != self.dtype { v_new.try_astype(self.dtype)? } else { v_new.clone() };
        let mut next_k = self.k_pool[layer].clone();
        let mut next_v = self.v_pool[layer].clone();
        let mut written = 0usize;
        while written < t {
            let pos = seq.len + written;
            let blk_idx = pos / bs;
            let in_blk = pos % bs;
            let take = (t - written).min(bs - in_blk);
            let phys = seq.blocks[blk_idx] as usize;
            let ks = k_dt.try_slice(2, written, written + take)?;
            let vs = v_dt.try_slice(2, written, written + take)?;
            let k_blk = next_k.try_slice(0, phys, phys + 1)?;
            let v_blk = next_v.try_slice(0, phys, phys + 1)?;
            let k_upd = Array::try_write_slice(&k_blk, &ks, 2, in_blk)?;
            let v_upd = Array::try_write_slice(&v_blk, &vs, 2, in_blk)?;
            next_k = Array::try_write_slice(&next_k, &k_upd, 0, phys)?;
            next_v = Array::try_write_slice(&next_v, &v_upd, 0, phys)?;
            written += take;
        }
        self.k_pool[layer] = next_k;
        self.v_pool[layer] = next_v;
        Ok(())
    }

    /// Gather `seq`'s active K and V tensors (`[1, Hkv, seq.len, D]`) from physical blocks (`0-ULP` GPU == CPU).
    pub fn gather_layer(&self, layer: usize, seq: &SeqBlocks) -> Result<(Array, Array)> {
        if layer >= self.layers {
            return Err(Error::InvalidArgument(format!("layer {layer} out of bounds ({})", self.layers)));
        }
        if seq.len == 0 {
            return Err(Error::InvalidArgument("gather_layer: empty sequence".into()));
        }
        let bs = self.block_size;
        let n_blks = seq.len.div_ceil(bs);
        if seq.blocks.len() < n_blks {
            return Err(Error::InvalidArgument(format!(
                "gather_layer: seq has {} blocks for len {} (need {n_blks})",
                seq.blocks.len(),
                seq.len
            )));
        }
        for &phys_id in &seq.blocks[..n_blks] {
            if (phys_id as usize) >= self.alloc.capacity() || self.alloc.refcount(phys_id) == 0 {
                return Err(Error::InvalidArgument(format!(
                    "gather_layer: invalid or freed block_id {phys_id}"
                )));
            }
        }
        let idx = Array::from_indices(&seq.blocks[..n_blks], &[n_blks], self.device)?;
        let num_blocks = self.alloc.capacity();
        let row_elems = self.hkv * bs * self.head_dim;
        // [num_blocks, Hkv * bs * D] -> take_rows -> [n_blks, Hkv, bs, D] -> [1, Hkv, seq.len, D]
        let kg = self.k_pool[layer]
            .try_reshape(&[num_blocks, row_elems])?
            .try_take_rows(&idx)?
            .try_reshape(&[n_blks, self.hkv, bs, self.head_dim])?
            .try_transpose(&[1, 0, 2, 3])?
            .try_contiguous()?
            .try_reshape(&[1, self.hkv, n_blks * bs, self.head_dim])?
            .try_slice(2, 0, seq.len)?;
        let vg = self.v_pool[layer]
            .try_reshape(&[num_blocks, row_elems])?
            .try_take_rows(&idx)?
            .try_reshape(&[n_blks, self.hkv, bs, self.head_dim])?
            .try_transpose(&[1, 0, 2, 3])?
            .try_contiguous()?
            .try_reshape(&[1, self.hkv, n_blks * bs, self.head_dim])?
            .try_slice(2, 0, seq.len)?;
        Ok((kg, vg))
    }

    /// Materialize all pending pool updates so physical block buffers donate cleanly on the next step.
    pub fn eval(&self) -> Result<()> {
        let mut refs: Vec<&Array> = Vec::with_capacity(self.layers * 2);
        for l in 0..self.layers {
            refs.push(&self.k_pool[l]);
            refs.push(&self.v_pool[l]);
        }
        crate::eval(&refs)
    }
}
