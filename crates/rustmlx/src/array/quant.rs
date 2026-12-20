//! MLX affine quantised array operations and transposed quantised matmul VJP constructors
//! (docs/FP_CONTRACT.md "Quantised matmul family", docs/FP_CONTRACT_QMATMUL_T.md).

use super::{Array, Prim, invalid, or_panic};
use crate::layout::collapse_batch;
use crate::{Dtype, Result};

impl Array {
    pub(super) fn check_quant(wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Result<(usize, usize)> {
        let n = wq.shape().first().copied().unwrap_or(0);
        // validate group/bits before using group in arithmetic
        reference::quant::check(group, group, bits).map_err(invalid)?;
        let k = scales.shape().get(1).copied().unwrap_or(0).checked_mul(group).ok_or_else(|| invalid("quantised K overflows".to_string()))?;
        reference::quant::check(k, group, bits).map_err(invalid)?;
        let ok = wq.dtype() == Dtype::U32
            && wq.shape() == [n, reference::quant::words_per_row(k, bits)]
            && scales.dtype().is_float()
            && scales.ndim() == 2
            && scales.shape()[0] == n
            && biases.shape() == scales.shape()
            && biases.dtype() == scales.dtype()
            && wq.device() == scales.device()
            && biases.device() == scales.device();
        if !ok {
            return Err(invalid(format!(
                "quantised weight: wq {:?} {:?}, scales {:?} {:?}, biases {:?} {:?} do not form an MLX-format [N, K] matrix (group {group}, bits {bits})",
                wq.shape(),
                wq.dtype(),
                scales.shape(),
                scales.dtype(),
                biases.shape(),
                biases.dtype()
            )));
        }
        Ok((n, k))
    }

    /// Dequantise an MLX-format affine-quantised matrix to [N, K] in the scales' dtype:
    /// `w = R(fma(scale, q, bias))` (see `reference::quant`).
    pub fn try_dequantize(wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Result<Array> {
        let (n, k) = Array::check_quant(wq, scales, biases, group, bits)?;
        let ins = vec![wq.try_contiguous()?, scales.try_contiguous()?, biases.try_contiguous()?];
        Array::op(Prim::Dequantize { group: group as u32, bits }, scales.dtype(), vec![n, k], scales.device(), ins)
    }

    /// # Panics
    /// As [`Array::try_dequantize`].
    pub fn dequantize(wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Array {
        or_panic(Array::try_dequantize(wq, scales, biases, group, bits))
    }

    /// `self [..., M, K] @ W.T -> [..., M, N]`, FP_CONTRACT "Quantised matmul family": f32
    /// weights, 256-element K chains folded in order; not `matmul(self, dequantize(w).t())`.
    pub fn try_quantized_matmul(&self, wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Result<Array> {
        self.require_float("quantized_matmul")?;
        let (n, k) = Array::check_quant(wq, scales, biases, group, bits)?;
        let nd = self.ndim();
        if nd < 2 || self.shape()[nd - 1] != k || self.dtype() != scales.dtype() || self.device() != scales.device() {
            return Err(invalid(format!(
                "quantized_matmul: x {:?} {:?} on {:?} vs weight [N={n}, K={k}] {:?} on {:?}",
                self.shape(),
                self.dtype(),
                self.device(),
                scales.dtype(),
                scales.device()
            )));
        }
        let nb = nd - 2;
        let x = if collapse_batch(&self.shape()[..nb], &self.strides()[..nb]).is_some() { self.clone() } else { self.try_contiguous()? };
        let mut shape = self.shape().to_vec();
        shape[nd - 1] = n;
        let ins = vec![x, wq.try_contiguous()?, scales.try_contiguous()?, biases.try_contiguous()?];
        Array::op(Prim::QMatmul { group: group as u32, bits }, self.dtype(), shape, self.device(), ins)
    }

    /// # Panics
    /// As [`Array::try_quantized_matmul`].
    pub fn quantized_matmul(&self, wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Array {
        or_panic(self.try_quantized_matmul(wq, scales, biases, group, bits))
    }

    /// `self [..., M, N] @ dequantize(W [N, K]) -> [..., M, K]` (docs/FP_CONTRACT_QMATMUL_T.md):
    /// reads packed MLX affine weights directly, rounding each weight to `self.dtype()` and
    /// accumulating one unsegmented FMA chain over `N` (`SEG = 0`), bit-identical to
    /// `self.try_matmul(&Array::try_dequantize(wq, scales, biases, group, bits)?)`.
    pub(crate) fn try_quantized_matmul_t(&self, wq: &Array, scales: &Array, biases: &Array, group: usize, bits: u32) -> Result<Array> {
        self.require_float("quantized_matmul_t")?;
        let (n, k) = Array::check_quant(wq, scales, biases, group, bits)?;
        let nd = self.ndim();
        if nd < 2 || self.shape()[nd - 1] != n || self.dtype() != scales.dtype() || self.device() != scales.device() {
            return Err(invalid(format!(
                "quantized_matmul_t: g {:?} {:?} on {:?} vs weight [N={n}, K={k}] {:?} on {:?}",
                self.shape(),
                self.dtype(),
                self.device(),
                scales.dtype(),
                scales.device()
            )));
        }
        let nb = nd - 2;
        let g = if collapse_batch(&self.shape()[..nb], &self.strides()[..nb]).is_some() { self.clone() } else { self.try_contiguous()? };
        let mut shape = self.shape().to_vec();
        shape[nd - 1] = k;
        let ins = vec![g, wq.try_contiguous()?, scales.try_contiguous()?, biases.try_contiguous()?];
        Array::op(Prim::QMatmulT { group: group as u32, bits }, self.dtype(), shape, self.device(), ins)
    }

    /// `self [..., M, N] @ gguf_dequantize(W [N, K]) -> [..., M, K]` (docs/FP_CONTRACT_QMATMUL_T.md):
    /// reads repacked GGUF planes directly, rounding each weight to `self.dtype()` and accumulating
    /// one unsegmented FMA chain over `N` (`SEG = 0`).
    pub(crate) fn try_gguf_matmul_t(&self, fmt: reference::gguf::GgufFormat, qs: &Array, meta: &Array) -> Result<Array> {
        self.require_float("gguf_matmul_t")?;
        let nd = self.ndim();
        let n = qs.shape().first().copied().unwrap_or(0);
        let k = fmt.k_of_qs_row(qs.shape().get(1).copied().unwrap_or(0)).ok_or_else(|| invalid(format!("gguf_matmul_t: {fmt:?} qs {:?} is not a whole number of blocks per row", qs.shape())))?;
        if fmt.interleaved() && (qs.ptr_id() != meta.ptr_id() || qs.offset() != meta.offset() || qs.shape() != meta.shape()) {
            return Err(invalid(format!("gguf_matmul_t: interleaved {fmt:?} binds one array as qs and meta, got qs {:?} and meta {:?}", qs.shape(), meta.shape())));
        }
        if nd < 2 || qs.ndim() != 2 || meta.ndim() != 2 || self.shape()[nd - 1] != n || qs.device() != self.device() || meta.device() != self.device() {
            return Err(invalid(format!("gguf_matmul_t: g {:?} vs planes qs {:?} meta {:?}", self.shape(), qs.shape(), meta.shape())));
        }
        let nb = nd - 2;
        let g = if collapse_batch(&self.shape()[..nb], &self.strides()[..nb]).is_some() { self.clone() } else { self.try_contiguous()? };
        let mut shape = self.shape().to_vec();
        shape[nd - 1] = k;
        let ins = vec![g, qs.try_contiguous()?, meta.try_contiguous()?];
        Array::op(Prim::GgufMatmulT(fmt), self.dtype(), shape, self.device(), ins)
    }
}
