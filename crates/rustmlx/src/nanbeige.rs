//! Nanbeige (`general.architecture = "nanbeige"`, e.g. Nanbeige4.3-3B): a Llama decoder whose
//! `phys_layers` blocks run `loops` times with the same weights (`docs/FP_CONTRACT_NANBEIGE.md`).
//!
//! The model holds the physical blocks once. Logical layer `il` runs block `il % phys_layers` and
//! owns KV slot `il`; after every loop but the last the residual passes through the final RMSNorm
//! again unless `skip_loop_final_norm` (the Hugging Face and GGUF references agree on this).

use crate::{Error, Result};

/// `nanbeige.num_loops` / `nanbeige.skip_loop_final_norm` and the physical layer count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NanbeigeLoop {
    /// Distinct decoder blocks (`{arch}.block_count`).
    pub phys_layers: usize,
    /// Passes over the blocks (`{arch}.num_loops`, at least 1).
    pub loops: usize,
    /// No final-norm between loops (`{arch}.skip_loop_final_norm`).
    pub skip_loop_final_norm: bool,
}

impl NanbeigeLoop {
    /// Validated loop schedule: at least one loop and a logical layer count that does not overflow.
    pub fn new(phys_layers: usize, loops: usize, skip_loop_final_norm: bool) -> Result<Self> {
        if loops == 0 || phys_layers.checked_mul(loops).is_none_or(|n| n > 1 << 16) {
            return Err(Error::Format(format!("GGUF metadata: nanbeige.num_loops {loops} with {phys_layers} blocks is out of range")));
        }
        Ok(NanbeigeLoop { phys_layers, loops, skip_loop_final_norm })
    }

    /// Logical layers = KV cache slots.
    pub fn logical_layers(&self) -> usize {
        self.phys_layers * self.loops
    }

    /// Whether the residual passes through the final norm after logical layer `il`.
    pub fn norm_after(&self, il: usize) -> bool {
        !self.skip_loop_final_norm && (il + 1).is_multiple_of(self.phys_layers) && il + 1 < self.logical_layers()
    }
}

#[cfg(test)]
mod tests {
    use super::NanbeigeLoop;

    #[test]
    fn loop_norm_sits_between_loops_only() {
        let l = NanbeigeLoop::new(3, 3, false).unwrap();
        assert_eq!((0..9).filter(|&i| l.norm_after(i)).collect::<Vec<_>>(), [2, 5]);
        let s = NanbeigeLoop::new(3, 3, true).unwrap();
        assert!((0..9).all(|i| !s.norm_after(i)));
        assert!((0..4).all(|i| !NanbeigeLoop::new(4, 1, false).unwrap().norm_after(i)));
        assert!(NanbeigeLoop::new(3, 0, false).is_err() && NanbeigeLoop::new(1 << 15, 4, false).is_err());
    }
}
