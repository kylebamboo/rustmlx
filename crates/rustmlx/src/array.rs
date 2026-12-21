//! Lazy arrays: ops build a graph; `eval` materialises it on the GPU or CPU stream.
//!
//! Devices are explicit: constructors take a [`Device`], ops run on the device of their
//! inputs (which must agree), and [`Array::on`] moves a value to another stream without
//! copying (unified memory). There is no hidden default-device state.

use crate::alloc::Storage;
use crate::layout::*;
use kernels::metal::{Error, HostMem, Result};
pub use reference::attention::Mask as AttnMask;
pub use reference::dtype::Dtype;
use reference::elementwise::{BinaryOp, CompareOp, UnaryOp};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

mod elementwise;
mod index;
pub use layers::{ExecMode, MatmulImpl};
mod layers;
pub(crate) use layers::FAST_NORM_PAIR_MAX_ROWS;
mod quant;
mod reduce;
mod views;

/// Where a node's primitive runs. Both streams read/write the same unified-memory buffers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    /// Metal kernels.
    Gpu,
    /// `reference` crate: the spec, executed directly. Bit-identical to `Gpu` by contract.
    Cpu,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Prim {
    Binary(BinaryOp),
    Unary(UnaryOp),
    /// Materialise a strided input as a contiguous array (bit copy).
    Copy,
    /// Convert the input to the node's dtype (exact widen, RNE narrow).
    Cast,
    /// Reduce the last axis of a row-major input (fixed reduction tree).
    Reduce(ReduceOp),
    /// Softmax over the last axis of a row-major input.
    Softmax,
    /// RMSNorm over the last axis; inputs [x, weight].
    RmsNorm { eps_bits: u32 },
    /// LayerNorm over the last axis; inputs [x, weight, bias].
    LayerNorm { eps_bits: u32 },
    /// Comparison of two float inputs (broadcast) -> u32 0/1.
    Compare(CompareOp),
    /// Selection; inputs [cond u32, a, b] (broadcast); bit move.
    Where,
    /// Gather along the last axis; inputs [x [rows, v] row-major, idx u32 [rows] row-major].
    TakeAlongLast,
    /// Row scatter-add; inputs [base [v, d], idx u32 [n], src [n, d]], all row-major.
    ScatterAddRows,
    /// VJP placement of take_along_last; inputs [g [rows], idx u32 [rows]] -> [rows, v].
    ScatterAlongLast { v: usize },
    /// Fused SwiGLU; inputs [gate, up], same shape and dtype, row-major.
    SwiGlu,
    /// `dest` with `src` written at `at` along `axis`; inputs [dest, src]. May reuse dest's
    /// buffer in place when nothing else can observe it (see `Array::write_slice`).
    WriteSlice { axis: usize, at: usize },
    /// Concatenate inputs along `axis` (bit copies into one contiguous output).
    Concat { axis: usize },
    /// Row gather; inputs [table [V, D] row-major, indices (u32, row-major)].
    TakeRows,
    /// Rotary embedding; inputs [x row-major [.., T, D], cos [T, dims/2] f32, sin [T, dims/2] f32].
    Rope { traditional: bool },
    /// Fused attention; inputs [q [B,H,Tq,D], k [B,Hkv,Tk,D], v [B,Hkv,Tk,D]], row-major.
    Attention { scale_bits: u32, mask: reference::attention::Mask },
    /// Opt-in flash attention (`crate::flash`); inputs as `Attention`.
    FlashAttention { scale_bits: u32, mask: reference::attention::Mask },
    /// Dequantise; inputs [wq U32 [N, K*bits/32], scales [N, K/G], biases [N, K/G]] -> [N, K].
    Dequantize { group: u32, bits: u32 },
    /// x [.., M, K] @ W.T (quantised matmul family); inputs [x view, wq, scales, biases].
    QMatmul { group: u32, bits: u32 },
    /// g [.., M, N] @ dequantize(W [N, K]) (`SEG = 0` VJP); inputs [g view, wq, scales, biases].
    QMatmulT { group: u32, bits: u32 },
    /// GGUF dequantise; inputs [qs U32 [N, K/per_word], meta [N, ..]] -> [N, K] (node dtype).
    GgufDequantize(reference::gguf::GgufFormat),
    /// x [.., M, K] @ W.T (quantised matmul family); inputs [x view, qs, meta].
    GgufMatmul(reference::gguf::GgufFormat),
    /// Tier T1 fast GGUF matmul (`ExecMode::Fast`, `simdgroup_matrix`); inputs [x view, qs, meta].
    FastGgufMatmul(reference::gguf::GgufFormat),
    /// Tier T1 fused dense GGUF `[gate; up]` + SwiGLU|GeGLU for T=1 decode (`ExecMode::Fast`).
    FastGgufAct { fmt: reference::gguf::GgufFormat, is_geglu: bool },
    /// g [.., M, N] @ gguf_dequantize(W [N, K]) (`SEG = 0` VJP); inputs [g view, qs, meta].
    GgufMatmulT(reference::gguf::GgufFormat),
    /// Batched matmul; inputs are views [batch.., M, K] and [batch.., K, N] whose batch dims
    /// collapse to one stride. Output [batch.., M, N].
    Matmul,
    /// Tier T1 fast dense matmul (`ExecMode::Fast`, `simdgroup_matrix`).
    FastMatmul,
    /// Opt-in segmented split-K dense matmul (`QSEG = 256` segments folded left-to-right,
    /// `docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    SegMatmul,
    /// Philox-4x32-10 words (U32) or uniforms in (0, 1) (F32); no inputs.
    Random { key: [u32; 2], uniform: bool },
    /// Stable ascending argsort of the last axis of a row-major float input -> U32.
    Argsort,
    /// Inverse of a row-wise permutation -> U32. Its input is always an `Argsort` node
    /// (built only by `try_argsort_ranks`), so it is a permutation and the scatter is exact.
    InvertPermutation,
    /// Gather along the last axis; inputs [x [.., n], idx U32 [.., m]], both row-major.
    GatherLast,
    /// Sequential prefix sum over the last axis of a row-major input.
    Cumsum,
    /// Mixture of experts: the k largest of each row's last axis (selection order, ties to
    /// the lower index), as U32 indices in ascending order; input row-major float.
    TopK { k: u32 },
    /// MoE routing, fused (`moe::route`): `top_k(softmax(f32(l)), k)`; input logits [T, E].
    RouteTopK { k: u32 },
    /// MoE routing, fused: the combine weights; inputs [logits, idx (a `RouteTopK` node)].
    RouteWeights { norm: bool },
    /// Mixture of experts: x [T, s, K] (strided view) @ W[idx]^T; inputs [x, idx U32 [T, s],
    /// w [E, N, K] (strided view)] -> [T, s, N].
    GatherMatmul,
    /// Tier T1 fast gathered dense matmul (`ExecMode::Fast`, `simdgroup_matrix`).
    FastGatherMatmul,
    /// Bucketed MoE weight gradient: `dW[e, n, k] = sum_{idx[m] == e} R_T(g[m, n] * x[m, k])`
    /// in ascending routed-row `m` order; inputs [x [T, s, K], idx U32 [T, s], g [T, s, N]] -> [E, N, K].
    GatherMatmulDw { e: u32 },
    /// Opt-in segmented split-K gathered matmul over dense experts (`docs/FP_CONTRACT_DENSE_SPLIT_K.md`).
    GatherSegMatmul,
    /// As `GatherMatmul` over MLX-quantised experts; inputs [x, idx, wq [E, N, K*bits/32],
    /// scales [E, N, K/G], biases [E, N, K/G]].
    GatherQMatmul { group: u32, bits: u32 },
    /// g [T, s, N] @ dequantize(W[idx]) (`SEG = 0` VJP); inputs [g, idx, wq, scales, biases].
    GatherQMatmulT { group: u32, bits: u32 },
    /// `swiglu(GatherQMatmul(gate), GatherQMatmul(up))`, decode rows only (`moe`);
    /// inputs [x, idx, gate wq, gate scales, gate biases, up wq, up scales, up biases].
    GatherQSwiGlu { group: u32, bits: u32 },
    /// As `GatherMatmul` over GGUF experts; inputs [x, idx, qs [E, N, K/per_word], meta [E, N, ..]].
    GatherGgufMatmul(reference::gguf::GgufFormat),
    /// Tier T1 fast gathered GGUF matmul (`ExecMode::Fast`, `simdgroup_matrix`).
    FastGatherGgufMatmul(reference::gguf::GgufFormat),
    /// Tier T1 fast `simdgroup_matrix` flash attention (`ExecMode::Fast`, prefill `Tq >= 16`).
    FastFlashAttention { scale_bits: u32, mask: reference::attention::Mask },
    /// Tier T1 pointer-array batched Split-K FlashDecoding across `B` slots (`[1, M_tot, H * D]`).
    FastFlashDecodeBatch { scale_bits: u32, num_slots: u16, max_vis: u32 },
    /// g [T, s, N] @ gguf_dequantize(W[idx]) (`SEG = 0` VJP); inputs [g, idx, qs, meta].
    GatherGgufMatmulT(reference::gguf::GgufFormat),
    /// `swiglu(GatherGgufMatmul(gate), GatherGgufMatmul(up))`, decode rows only (`moe`);
    /// inputs [x, idx, gate qs, gate meta, up qs, up meta].
    GatherGgufSwiGlu(reference::gguf::GgufFormat),
    /// `geglu(GatherGgufMatmul(gate), GatherGgufMatmul(up))` (Gemma 4 MoE, 0-ULP), decode rows only;
    /// inputs [x, idx, gate qs, gate meta, up qs, up meta].
    GatherGgufGeglu(reference::gguf::GgufFormat),
    /// Tier T1 coalesced K-parallel fused MoE `gate + up + SwiGLU|GeGLU` (`ExecMode::Fast`, decode).
    FastGatherGgufAct { fmt: reference::gguf::GgufFormat, is_geglu: bool },
    /// Tier T1 coalesced K-parallel fused MoE `gate + gate_bias + up + up_bias + swiglu_oai`
    /// (`ExecMode::Fast`, gpt-oss decode); inputs `[x, idx, g_qs, g_meta, u_qs, u_meta, g_bias, u_bias]`.
    FastGatherGgufSwiGluOai { fmt: reference::gguf::GgufFormat, alpha_bits: u32, limit_bits: u32 },
    /// Tier T1 coalesced K-parallel fused MoE `gather_gguf_matmul + expert bias`
    /// (`ExecMode::Fast`, gpt-oss decode); inputs `[x, idx, qs, meta, bias]`.
    FastGatherGgufMatmulBias(reference::gguf::GgufFormat),
    /// Multi-token MoE slot combine: `out[t, d] = sum_{j=0..k-1} w[t, j] * y[t, j, d]`;
    /// inputs `[w [T, k], y [T, k, D]] -> [T, D]` (0-ULP identical to `matmul(w [T, 1, k], y)`).
    MoeCombine,
    /// Gated delta rule (`crate::linear`); inputs [q, k, v, alpha, beta, state] (f32,
    /// row-major) -> f32 [state | y]. Never updates its state input in place.
    GatedDeltaRule,
    /// Mamba2 selective-state-space scan (`crate::mamba2`); inputs [x, dt, da, B, C, state] (f32,
    /// row-major) -> f32 [state | y]. Never updates its state input in place.
    Mamba2Scan,
    /// Single-token (B=1, T=1) fused GatedDeltaNet pre-GDR (0-ULP T2): causal conv +
    /// SiLU + q/k L2 norm & q_scale + v cast + beta sigmoid + alpha exp.
    GdnPreT1 { hk: u32, hv: u32, dk: u32, dv: u32, kk: u32 },
    /// Single-token (B=1, T=1) fused GatedDeltaNet post-GDR (0-ULP T2): R_dt + RmsNorm(ones, eps)
    /// + norm_w * (sigmoid|silu)(z) + out_tiled head reorder.
    GdnPostNormT1 { hv: u32, dv: u32, out_tiled_hk: u32, sigmoid_gate: bool, eps_bits: u32 },
    /// Pointer-array batched GDN conv-window shift across `B` slots (`T=1` per slot, 0-ULP T2).
    GdnConvShiftBatch { kk: u32 },
    /// Pointer-array batched GDN pre-GDR across `B` slots (`T=1` per slot, 0-ULP T2).
    GdnPreBatch1 { hk: u32, hv: u32, dk: u32, dv: u32, kk: u32 },
    /// Pointer-array batched GDN GDR recurrence across `B` slots (`T>=1` per slot, 0-ULP T2).
    GdnGdrBatch1,
    /// Fused Qwen4 Hyper-Connection stream reduce (`0-ULP` T2): `inv_hc * sum_s(xn * sigmoid(gate))`.
    HcReduce { hc: u32 },
    /// Fused Qwen4 Hyper-Connection residual combine (`0-ULP` T2): `res_hc + block_out * (2 * sigmoid(inject))`.
    HcCombine { hc: u32 },
    /// Its VJP over one chunk (`crate::linear::grad`); inputs [q, k, v, alpha, beta, state, dy, dS] -> f32
    /// [Kc | Qc | dv | dbeta | dalpha | dS0] (docs/FP_CONTRACT_LINEAR_ATTENTION_GRAD.md).
    GatedDeltaRuleVjp,
    /// KV cache (docs/FP_CONTRACT.md "KV cache modes"): quantise rows; input x [.., D]
    /// row-major -> U32 [.., row words].
    KvQuantize(reference::kvcache::Quant),
    /// KV cache: the dense rows [B, Hkv, N, D] (node dtype) of a quantised store view
    /// [B, Hkv, N, row words] (rows contiguous, heads evenly spaced).
    KvDequantize(reference::kvcache::Quant),
    /// KV cache attention, exact or `flash`; inputs [q [B,H,Tq,D], k, v stores], each a
    /// row-major [B, Hkv, rows, D] (dtype) or [.., row words] (U32, quantised).
    KvAttention { scale_bits: u32, offset: u32, layout: reference::kvcache::Layout, quant: Option<reference::kvcache::Quant>, flash: bool },
    /// KV cache, multi-row calls: the probabilities [B, Hkv, G·Tq, nu] from rounded dot
    /// products (input, same shape) over a gathered key range: key position j at column j
    /// (j < sinks) or j - shift; +0 at invisible columns.
    KvSoftmaxDots { scale_bits: u32, offset: u32, layout: reference::kvcache::Layout, shift: u32, tq: u32 },
    /// KV cache, multi-row calls: inputs [o (a matmul P x V) [B, Hkv, G·Tq, D], P, values
    /// [B, Hkv, nu, D]]: o, with every zero or NaN element recomputed as the chain over the
    /// visible columns only.
    KvPvFix { offset: u32, layout: reference::kvcache::Layout, shift: u32, tq: u32 },
    /// Qwen4 on-device QSA block top-k, ascending block->key expansion, and tail append
    /// (`docs/FP_CONTRACT_QWEN4.md` §3.4); input `s_vis [B, Tq, pool_width]` (`F32`) ->
    /// packed `U32 [B * Tq * (1 + max_keys)]` (`[counts_flat | key_idx_flat]`).
    QsaSelect(kernels::QsaSelectParams),
    /// Qwen4 indirect-indexed sparse GQA attention (`docs/FP_CONTRACT_QWEN4.md` §3.5);
    /// inputs `[q [B, H, Tq, D], k [B, Hkv, cap, D], v [B, Hkv, cap, D], key_idx U32 [B, Tq, max_keys], counts U32 [B, Tq]]`.
    QsaAttention { scale_bits: u32 },
    /// Tier T1 fast `simdgroup_matrix` QSA sparse attention (`ExecMode::Fast`).
    FastQsaAttention { scale_bits: u32 },
    /// Inkling 2 fused relative-position + dynamic zero-sink + causal/SWA GQA attention
    /// (`docs/FP_CONTRACT_INKLING2.md` §2.3);
    /// inputs `[q [B, H, Tq, D], k [B, Hkv, cap, D], v [B, Hkv, cap, D], rel_table F32 [B, H, Tq, E + 1]]`.
    RelSinkAttention { tk: u32, offset: u32, window: u32, extent: u32 },
    /// Tier T1 fast `simdgroup_matrix` Inkling 2 relative-position + zero-sink Flash prefill (`ExecMode::Fast`).
    FastRelSinkAttention { tk: u32, offset: u32, window: u32, extent: u32 },
    /// Tier T1 fused Inkling 2 causal depthwise shortconv (`ExecMode::Fast`).
    FastShortConv { k: u32, h_kv: u32, scale_bits: u32 },
    /// Tier T1 fused decode residual norm pair (`ExecMode::Fast`): inputs `[yo, w1, x, w2]`, output `[2, .., n]` =
    /// `s = R(x + R(rms_norm(yo, w1)))` then `R(rms_norm(s, w2))` (`msl/fast/norm_t1.metal`).
    FastNormAddNorm { eps1_bits: u32, eps2_bits: u32 },
    /// Tier T1 split-K decode attention of one query row with the pre-`o_proj` gate folded into the reduce
    /// (`ExecMode::Fast`): inputs `[q, k, v, gate [B, 1, H * D]]` as `FastFlashAttention` plus the gate; output
    /// `[B, 1, H * D]` = `R(R(o) * R(sigmoid(gate)))`. Built only by `Array::try_fast_flash_decode_gated`.
    FastFlashDecodeGated { scale_bits: u32, mask: AttnMask },
    /// Tier T2 exact Multi-head Latent Attention (MLA) over compressed single-head latent KV cache
    /// (`Q: [B, H, Tq, Dk]`, `kv_lat: [B, 1, Tk, Dk]`, `V = kv_lat[..., :dv]`).
    MlaAttention { dv: u32, scale_bits: u32, offset: u32, causal: bool },
    /// Tier T1 fast Split-K register-resident MLA (`ExecMode::Fast`).
    FastMlaAttention { dv: u32, scale_bits: u32, offset: u32, causal: bool },
    /// Tier T1 fused mHC pre-sublayer `n`-stream aggregation (`ExecMode::Fast`).
    FastMhcPreMix,
    /// Tier T1 fused 20-iter Sinkhorn-Knopp + post-sublayer mHC stream update (`ExecMode::Fast`).
    FastMhcSinkhornPost { iters: u32 },
    /// Tier T1 fused `float4` coalesced KDA channel-wise diagonal decay recurrence (`ExecMode::Fast`).
    FastKda,
    /// Same storage as the single input, different shape/strides/offset/device.
    View,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReduceOp {
    Sum,
    Mean,
    Max,
    Argmax,
}

pub(crate) enum State {
    Pending { prim: Prim, inputs: Vec<Array> },
    Ready(Arc<Storage>),
}

/// Graph node. Everything except `state` is immutable after construction; `state` moves
/// once from `Pending` to `Ready` when the node is evaluated.
pub(crate) struct Node {
    pub(super) dtype: Dtype,
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<isize>,
    pub(super) offset: usize,
    pub(super) device: Device,
    state: Mutex<State>,
    /// For `Prim::View` nodes: which view op made it (what autodiff needs to invert it).
    view_kind: Option<ViewKind>,
}

/// The view op behind a `Prim::View` node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ViewKind {
    Transpose(Vec<usize>),
    Broadcast,
    Reshape,
    Slice { axis: usize, start: usize },
    Device,
}

impl Node {
    /// State transitions are single assignments, so a poisoned lock (a panic elsewhere
    /// while held) still guards a consistent value: recover it instead of propagating.
    pub(crate) fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

static LIVE_NODES: AtomicIsize = AtomicIsize::new(0);

/// Number of graph nodes alive (leak checks).
pub fn live_nodes() -> isize {
    LIVE_NODES.load(Ordering::Relaxed)
}

impl Drop for Node {
    fn drop(&mut self) {
        LIVE_NODES.fetch_sub(1, Ordering::Relaxed);
        // Drop long input chains iteratively to avoid deep recursion.
        let take = |n: &mut Node| match std::mem::replace(
            n.state.get_mut().unwrap_or_else(|e| e.into_inner()),
            State::Pending { prim: Prim::View, inputs: vec![] },
        ) {
            State::Pending { inputs, .. } => inputs,
            State::Ready(_) => vec![],
        };
        let mut stack = take(self);
        while let Some(a) = stack.pop() {
            if let Ok(mut node) = Arc::try_unwrap(a.0) {
                stack.extend(take(&mut node));
            }
        }
    }
}

/// A lazily evaluated n-dimensional array of f32, f16 or bf16. Every op computes in f32
/// ("widen, compute, round"; see docs/FP_CONTRACT.md) and stores in the array's dtype.
#[derive(Clone)]
pub struct Array(pub(crate) Arc<Node>);

/// The identities of some arrays' nodes, in order, for checking later that the same arrays are
/// still in place. Holds a `Weak` per node rather than its bare address: the `Weak` keeps the
/// address from being handed to a new node (an address key would match a replacement allocated
/// where a dropped array was) and does not keep the node's storage alive.
#[derive(Clone)]
pub(crate) struct NodeIds(Vec<Weak<Node>>);

impl NodeIds {
    pub(crate) fn of<'a>(arrays: impl IntoIterator<Item = &'a Array>) -> NodeIds {
        NodeIds(arrays.into_iter().map(|a| Arc::downgrade(&a.0)).collect())
    }
}

impl PartialEq for NodeIds {
    fn eq(&self, other: &NodeIds) -> bool {
        self.0.len() == other.0.len() && self.0.iter().zip(&other.0).all(|(a, b)| Weak::ptr_eq(a, b))
    }
}

impl std::fmt::Debug for Array {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Array({:?}, {:?}, {:?})", self.dtype(), self.shape(), self.device())
    }
}

pub(crate) fn invalid(msg: String) -> Error {
    Error::InvalidArgument(msg)
}

/// Operator sugar (`&a + &b`, `.sum(-1)`, ...) cannot return `Result`; on invalid input it
/// panics with the error from the corresponding `try_*` method, like std's operators do.
pub(crate) fn or_panic<T>(r: Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("{e}"))
}

impl Array {
    fn new(dtype: Dtype, shape: Vec<usize>, strides: Vec<isize>, offset: usize, device: Device, state: State) -> Result<Array> {
        if shape.len() > kernels::MAX_DIMS {
            return Err(invalid(format!("rank {} exceeds the maximum of {}", shape.len(), kernels::MAX_DIMS)));
        }
        validate_shape(&shape)?;
        // every view op yields strides >= 0 (broadcast: 0); kernels and `extent` rely on it
        if strides.len() != shape.len() || strides.iter().any(|&st| st < 0) {
            return Err(Error::Internal(format!("strides {strides:?} for shape {shape:?}: negative or mismatched")));
        }
        LIVE_NODES.fetch_add(1, Ordering::Relaxed);
        Ok(Array(Arc::new(Node { dtype, shape, strides, offset, device, state: Mutex::new(state), view_kind: None })))
    }

    /// Contiguous pending result of `prim` with `dtype`, on `device`.
    pub(crate) fn op(prim: Prim, dtype: Dtype, shape: Vec<usize>, device: Device, inputs: Vec<Array>) -> Result<Array> {
        // an op allocates its output: reject a size no buffer can hold now, not at eval
        crate::alloc::check_buffer_bytes(crate::alloc::bucket(validate_shape(&shape)?.saturating_mul(dtype.size())))?;
        let strides = row_major_strides(&shape);
        Array::new(dtype, shape, strides, 0, device, State::Pending { prim, inputs })
    }

    /// The single constructor for every view (transpose, broadcast, reshape, slice, `on`).
    /// Central rule: a view with zero elements keeps the source offset, so no view can ever
    /// point past its storage (empty arrays get minimal storage).
    pub(super) fn view(&self, shape: Vec<usize>, strides: Vec<isize>, offset: usize, device: Device, kind: ViewKind) -> Result<Array> {
        let offset = if shape.contains(&0) { self.offset() } else { offset };
        let a = Array::new(self.dtype(), shape, strides, offset, device, State::Pending { prim: Prim::View, inputs: vec![self.clone()] })?;
        // fresh node: no other reference exists yet
        let mut a = a;
        if let Some(n) = Arc::get_mut(&mut a.0) {
            n.view_kind = Some(kind);
        }
        Ok(a)
    }

    /// The primitive and inputs of a not-yet-evaluated node (autodiff walks these).
    pub(crate) fn pending(&self) -> Option<(Prim, Vec<Array>)> {
        match &*self.0.state() {
            State::Pending { prim, inputs } => Some((*prim, inputs.clone())),
            State::Ready(_) => None,
        }
    }

    /// Handles to this node (fusion uses it to see holders the graph does not account for).
    pub(crate) fn ref_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    pub(crate) fn view_kind(&self) -> Option<&ViewKind> {
        self.0.view_kind.as_ref()
    }

    // ---- construction -----------------------------------------------------------------

    /// Copy f32 `data` into a new row-major f32 array of `shape` on `device`.
    pub fn from_slice(data: &[f32], shape: &[usize], device: Device) -> Result<Array> {
        if data.len() != validate_shape(shape)? {
            return Err(invalid(format!("data length {} != element count of {shape:?}", data.len())));
        }
        let mut s = Storage::alloc(data.len() * 4)?;
        s.write(0, data)?;
        Array::new(Dtype::F32, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Copy raw 16-bit element bits into a new row-major f16 or bf16 array.
    pub fn from_bits16(data: &[u16], shape: &[usize], dtype: Dtype, device: Device) -> Result<Array> {
        if dtype.size() != 2 {
            return Err(invalid(format!("from_bits16 needs a 16-bit dtype, got {dtype:?}")));
        }
        if data.len() != validate_shape(shape)? {
            return Err(invalid(format!("data length {} != element count of {shape:?}", data.len())));
        }
        let mut s = Storage::alloc(data.len() * 2)?;
        s.write(0, data)?;
        Array::new(dtype, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Copy u32 `data` (indices) into a new row-major `U32` array.
    pub fn from_indices(data: &[u32], shape: &[usize], device: Device) -> Result<Array> {
        if data.len() != validate_shape(shape)? {
            return Err(invalid(format!("data length {} != element count of {shape:?}", data.len())));
        }
        let mut s = Storage::alloc(data.len() * 4)?;
        s.write(0, data)?;
        Array::new(Dtype::U32, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Zero-copy array over page-aligned host memory (row-major f32).
    pub fn from_host_mem(mem: HostMem, shape: &[usize], device: Device) -> Result<Array> {
        if mem.len() / 4 < validate_shape(shape)? {
            return Err(invalid(format!("host memory ({} bytes) too small for {shape:?}", mem.len())));
        }
        let s = Storage::from_host_mem(mem)?;
        Array::new(Dtype::F32, shape.to_vec(), row_major_strides(shape), 0, device, State::Ready(Arc::new(s)))
    }

    /// Row-major array of `dtype` over shared `storage`, starting at element `offset`
    /// (several arrays may share one storage, e.g. every tensor of a mapped file).
    pub(crate) fn from_storage(storage: Arc<Storage>, dtype: Dtype, shape: &[usize], offset: usize, device: Device) -> Result<Array> {
        let n = validate_shape(shape)?;
        let cap = storage.buffer().len() / dtype.size();
        if offset.checked_add(n).is_none_or(|end| end > cap) {
            return Err(Error::Internal(format!("tensor [{offset}, +{n}) beyond storage of {cap} elements")));
        }
        Array::new(dtype, shape.to_vec(), row_major_strides(shape), offset, device, State::Ready(storage))
    }

    /// 0-d array.
    pub fn scalar(x: f32, device: Device) -> Result<Array> {
        Array::from_slice(&[x], &[], device)
    }

    // ---- metadata -----------------------------------------------------------------------

    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }
    pub fn strides(&self) -> &[isize] {
        &self.0.strides
    }
    pub fn offset(&self) -> usize {
        self.0.offset
    }
    pub fn ndim(&self) -> usize {
        self.0.shape.len()
    }
    pub fn size(&self) -> usize {
        numel(&self.0.shape)
    }
    pub fn dtype(&self) -> Dtype {
        self.0.dtype
    }
    pub fn device(&self) -> Device {
        self.0.device
    }
    pub fn is_row_major(&self) -> bool {
        is_row_major(&self.0.shape, &self.0.strides)
    }
    pub fn is_evaluated(&self) -> bool {
        matches!(*self.0.state(), State::Ready(_))
    }

    // ---- device ---------------------------------------------------------------------------

    /// The same values, with subsequent ops on `device` (no copy: unified memory).
    pub fn on(&self, device: Device) -> Array {
        if device == self.device() {
            return self.clone();
        }
        // Same shape/strides as an existing node: cannot fail validation.
        or_panic(self.view(self.shape().to_vec(), self.strides().to_vec(), self.offset(), device, ViewKind::Device))
    }

    // ---- evaluation ---------------------------------------------------------------------------

    pub fn eval(&self) -> Result<()> {
        crate::eval::eval(&[self])
    }

    /// Evaluate and return the raw stored bits in logical row-major order
    /// (f16/bf16 bits zero-extended to u32).
    pub fn to_bits(&self) -> Result<Vec<u32>> {
        self.eval()?;
        let storage = self.storage().ok_or_else(|| Error::Internal("evaluated array has no storage".into()))?;
        // read only the addressed window: the storage may be a whole mapped weight file
        let (lo, hi) = span(self.shape(), self.strides(), self.offset());
        let data = Win::new(storage.read_bits_range(self.dtype(), lo, hi)?, lo);
        Ok((0..self.size()).map(|i| data[strided_offset(i, self.shape(), self.strides(), self.offset())]).collect())
    }

    /// Evaluate and copy the values as `f32` (exact widening for `f16`/`bf16`) into `out`,
    /// reading contiguous row-major `f32`/`f16`/`bf16` unified memory directly without
    /// per-element strided index division or intermediate `Vec<u32>` allocations.
    pub fn read_f32_into(&self, out: &mut Vec<f32>) -> Result<()> {
        let mut scratch = Vec::new();
        self.read_f32_with_scratch(out, &mut scratch)
    }

    /// Zero-allocation variant of [`Self::read_f32_into`] that reuses caller-owned `raw_u16`
    /// scratch when widening contiguous `f16`/`bf16` unified memory into `out`.
    pub fn read_f32_with_scratch(&self, out: &mut Vec<f32>, raw_u16: &mut Vec<u16>) -> Result<()> {
        self.eval()?;
        let n = self.size();
        if n == 0 {
            out.clear();
            return Ok(());
        }
        let dt = self.dtype();
        let storage = self.storage().ok_or_else(|| Error::Internal("evaluated array has no storage".into()))?;
        if self.is_row_major() {
            let off = self.offset();
            match dt {
                Dtype::F32 => {
                    out.resize(n, 0.0);
                    storage.buffer().read(off, &mut out[..n])?;
                    return Ok(());
                }
                Dtype::F16 | Dtype::BF16 => {
                    raw_u16.resize(n, 0);
                    storage.buffer().read(off, &mut raw_u16[..n])?;
                    out.clear();
                    out.reserve(n);
                    out.extend(raw_u16[..n].iter().map(|&b| dt.load(u32::from(b))));
                    return Ok(());
                }
                Dtype::U32 => {}
            }
        }
        let (lo, hi) = span(self.shape(), self.strides(), self.offset());
        let data = Win::new(storage.read_bits_range(dt, lo, hi)?, lo);
        out.clear();
        out.reserve(n);
        out.extend((0..n).map(|i| dt.load(data[strided_offset(i, self.shape(), self.strides(), self.offset())])));
        Ok(())
    }

    /// Read only the `f32`-widened elements at `indices` (each `< self.size()`) into `out` as
    /// `(index, value)` pairs without copying the rest of the array (O(`indices.len()`)).
    pub fn read_f32_sparse_into(&self, indices: &[u32], out: &mut Vec<(u32, f32)>) -> Result<()> {
        self.eval()?;
        let n = self.size();
        out.clear();
        out.reserve(indices.len());
        if indices.is_empty() {
            return Ok(());
        }
        let dt = self.dtype();
        let storage = self.storage().ok_or_else(|| Error::Internal("evaluated array has no storage".into()))?;
        let canon_nan = dt != Dtype::F32;
        if self.is_row_major() {
            let off = self.offset();
            match dt {
                Dtype::F32 => {
                    let mut v = [0.0f32; 1];
                    for &id in indices {
                        let i = id as usize;
                        if i >= n {
                            return Err(Error::InvalidArgument(format!("sparse index {i} >= {n}")));
                        }
                        storage.buffer().read(off + i, &mut v)?;
                        out.push((id, v[0]));
                    }
                    return Ok(());
                }
                Dtype::F16 | Dtype::BF16 => {
                    let mut raw = [0u16; 1];
                    for &id in indices {
                        let i = id as usize;
                        if i >= n {
                            return Err(Error::InvalidArgument(format!("sparse index {i} >= {n}")));
                        }
                        storage.buffer().read(off + i, &mut raw)?;
                        let mut val = dt.load(u32::from(raw[0]));
                        if canon_nan && val.is_nan() {
                            val = f32::from_bits(Dtype::F32.store(val));
                        }
                        out.push((id, val));
                    }
                    return Ok(());
                }
                Dtype::U32 => {}
            }
        }
        let (lo, hi) = span(self.shape(), self.strides(), self.offset());
        let data = Win::new(storage.read_bits_range(dt, lo, hi)?, lo);
        for &id in indices {
            let i = id as usize;
            if i >= n {
                return Err(Error::InvalidArgument(format!("sparse index {i} >= {n}")));
            }
            let mut val = dt.load(data[strided_offset(i, self.shape(), self.strides(), self.offset())]);
            if canon_nan && val.is_nan() {
                val = f32::from_bits(Dtype::F32.store(val));
            }
            out.push((id, val));
        }
        Ok(())
    }

    /// Evaluate and return the values as f32 (exact widening for f16/bf16).
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(self.size());
        self.read_f32_into(&mut out)?;
        Ok(out)
    }

    pub(crate) fn storage(&self) -> Option<Arc<Storage>> {
        match &*self.0.state() {
            State::Ready(s) => Some(s.clone()),
            State::Pending { .. } => None,
        }
    }

    /// True when another `Array` (e.g. a RadixPrefixCache CoW snapshot) shares this node or its
    /// backing `Storage`, so `Prim::WriteSlice` cannot donate in place.
    pub(crate) fn is_shared_storage(&self) -> bool {
        if Arc::strong_count(&self.0) > 1 {
            return true;
        }
        match &*self.0.state() {
            State::Ready(s) => Arc::strong_count(s) > 1,
            State::Pending { .. } => false,
        }
    }

    pub(crate) fn ptr_id(&self) -> *const Node {
        Arc::as_ptr(&self.0)
    }
}

macro_rules! binop_trait {
    ($tr:ident, $m:ident, $op:expr) => {
        /// # Panics
        /// If the shapes do not broadcast, or the inputs differ in device or dtype.
        impl std::ops::$tr<&Array> for &Array {
            type Output = Array;
            fn $m(self, rhs: &Array) -> Array {
                self.binary(rhs, $op)
            }
        }
        /// # Panics
        /// If the shapes do not broadcast, or the inputs differ in device or dtype.
        impl std::ops::$tr<Array> for Array {
            type Output = Array;
            fn $m(self, rhs: Array) -> Array {
                self.binary(&rhs, $op)
            }
        }
    };
}
binop_trait!(Add, add, BinaryOp::Add);
binop_trait!(Sub, sub, BinaryOp::Sub);
binop_trait!(Mul, mul, BinaryOp::Mul);
binop_trait!(Div, div, BinaryOp::Div);
