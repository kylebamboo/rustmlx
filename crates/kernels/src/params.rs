//! Host-side parameter and strided-layout structs passed via `set_bytes` to MSL kernels.

/// Max rank supported by the strided elementwise kernels.
pub const MAX_DIMS: usize = 8;

/// Strided layout of one input over a contiguous output. Mirrors `RxLayout1` in
/// elementwise.metal; [`Layout1::to_bytes`] produces the exact MSL byte layout.
#[derive(Copy, Clone, Debug, Default)]
pub struct Layout1 {
    pub a_strides: [i64; MAX_DIMS],
    pub shape: [u32; MAX_DIMS],
    pub a_off: i64,
    pub ndim: u32,
    pub n: u32,
}

/// Strided layouts of two inputs over a contiguous output. Mirrors `RxLayout2`.
#[derive(Copy, Clone, Debug, Default)]
pub struct Layout2 {
    pub a_strides: [i64; MAX_DIMS],
    pub b_strides: [i64; MAX_DIMS],
    pub shape: [u32; MAX_DIMS],
    pub a_off: i64,
    pub b_off: i64,
    pub ndim: u32,
    pub n: u32,
}

/// Strided layouts of three inputs over a contiguous output (`where`). Mirrors `RxLayout3`.
#[derive(Copy, Clone, Debug, Default)]
pub struct Layout3 {
    pub a_strides: [i64; MAX_DIMS],
    pub b_strides: [i64; MAX_DIMS],
    pub c_strides: [i64; MAX_DIMS],
    pub shape: [u32; MAX_DIMS],
    pub a_off: i64,
    pub b_off: i64,
    pub c_off: i64,
    pub ndim: u32,
    pub n: u32,
}

impl Layout3 {
    pub const MSL_SIZE: usize = 256;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .i64s(&self.a_strides)
            .i64s(&self.b_strides)
            .i64s(&self.c_strides)
            .u32s(&self.shape)
            .i64s(&[self.a_off, self.b_off, self.c_off])
            .u32s(&[self.ndim, self.n])
            .0
    }
}

/// Field-by-field native-endian serialisation (no `unsafe` struct reinterpretation).
/// Field order and widths follow the MSL structs, which have no padding.
struct Bytes(Vec<u8>);
impl Bytes {
    fn i64s(mut self, v: &[i64]) -> Self {
        v.iter().for_each(|x| self.0.extend_from_slice(&x.to_ne_bytes()));
        self
    }
    fn u32s(mut self, v: &[u32]) -> Self {
        v.iter().for_each(|x| self.0.extend_from_slice(&x.to_ne_bytes()));
        self
    }
}

impl Layout1 {
    pub const MSL_SIZE: usize = 112;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .i64s(&self.a_strides)
            .u32s(&self.shape)
            .i64s(&[self.a_off])
            .u32s(&[self.ndim, self.n])
            .0
    }
}

impl Layout2 {
    pub const MSL_SIZE: usize = 184;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .i64s(&self.a_strides)
            .i64s(&self.b_strides)
            .u32s(&self.shape)
            .i64s(&[self.a_off, self.b_off])
            .u32s(&[self.ndim, self.n])
            .0
    }
}

/// Matmul operand layout. Mirrors `RxMatmulParams` in matmul.metal.
#[derive(Copy, Clone, Debug, Default)]
pub struct MatmulParams {
    pub a_rs: i64,
    pub a_cs: i64,
    pub a_bs: i64,
    pub a_off: i64,
    pub b_rs: i64,
    pub b_cs: i64,
    pub b_bs: i64,
    pub b_off: i64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub batch: u32,
}

impl MatmulParams {
    pub const MSL_SIZE: usize = 80;
    /// Tiled matmul geometry (`RxMmBig` in matmul.metal): each threadgroup of
    /// THREADS_X x THREADS_Y threads covers a TILE_M x TILE_N block of outputs.
    pub const TILE_M: usize = 64;
    pub const TILE_N: usize = 64;
    pub const THREADS_X: usize = 16;
    pub const THREADS_Y: usize = 8;
    /// Segmented `64 x 64` tiled matmul (`RxMmSeg64` in matmul.metal: `16 x 16 = 256` threads,
    /// `4 x 4` outputs per thread so dual `acc + tot` segment accumulators stay at 32 registers
    /// without spilling on M3 Ultra).
    pub const SEG_THREADS_Y: usize = 16;
    /// The small configuration (`RxMmSmall`, the `qmatmul_small*` kernels).
    pub const SMALL_TILE_M: usize = 32;
    pub const SMALL_TILE_N: usize = 64;
    pub const SMALL_THREADS_X: usize = 16;
    pub const SMALL_THREADS_Y: usize = 8;
    /// The dense matrix-vector schedule (`RxMv` in matvec.metal): each threadgroup of
    /// MV_THREADS threads (MV_COLS consumers, then the producers) covers MV_COLS output
    /// columns and every row (M <= MV_MAX_M).
    pub const MV_COLS: usize = 32;
    pub const MV_THREADS: usize = 288;
    pub const MV_MAX_M: usize = 16;
    pub const SEG_MV_MAX_M: usize = 4;
    pub const DENSE_SMALL_MAX_M: usize = 64;
    /// Columns per threadgroup of `matvec1n` (`RxMvCfg<T, 8, ..>`; same MV_THREADS).
    pub const MV_NARROW_COLS: usize = 8;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .i64s(&[self.a_rs, self.a_cs, self.a_bs, self.a_off, self.b_rs, self.b_cs, self.b_bs, self.b_off])
            .u32s(&[self.m, self.n, self.k, self.batch])
            .0
    }
}

/// Fused attention parameters. Mirrors `RxAttnParams` in attention.metal.
/// `BOUND_GROUPS` is RX_ATTN_BOUND_TG (threadgroups of the causal-skip predicate).
#[derive(Copy, Clone, Debug, Default)]
pub struct AttnParams {
    pub b: u32,
    pub h: u32,
    pub hkv: u32,
    pub tq: u32,
    pub tk: u32,
    pub d: u32,
    pub offset: u32,
    pub window: u32,
    pub masked: u32,
    /// Already rounded to the dtype (R(scale)).
    pub scale: f32,
    /// Elements between consecutive KV heads of K and V (>= tk * d; > when K/V are views of
    /// a larger cache buffer). Batch stride is hkv * kv_hs.
    pub kv_hs: u32,
}

impl AttnParams {
    pub const MSL_SIZE: usize = 44;
    pub const BOUND_GROUPS: usize = 256;
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .u32s(&[self.b, self.h, self.hkv, self.tq, self.tk, self.d, self.offset, self.window, self.masked])
            .0;
        b.extend_from_slice(&self.scale.to_ne_bytes());
        b.extend_from_slice(&self.kv_hs.to_ne_bytes());
        b
    }
}

/// KV-cache attention parameters. Mirrors `RxKvParams` in kvcache.metal.
#[derive(Copy, Clone, Debug, Default)]
pub struct KvParams {
    pub b: u32,
    pub h: u32,
    pub hkv: u32,
    pub tq: u32,
    pub d: u32,
    /// Position of query row 0.
    pub offset: u32,
    pub sinks: u32,
    /// 0: unlimited.
    pub window: u32,
    /// 0: position j at row j.
    pub ring: u32,
    /// Scratch row stride (most visible keys of a dispatched row).
    pub tk: u32,
    /// This dispatch covers query rows `i0 .. i0 + c` of every head.
    pub i0: u32,
    pub c: u32,
    /// Already rounded to the dtype.
    pub scale: f32,
    /// Storage elements between KV heads.
    pub kv_hs: u32,
    /// Storage elements per position row.
    pub row_len: u32,
    /// Quantised: values per group.
    pub group: u32,
    /// Ring 0: position j >= sinks is at row j - shift (a gathered key range).
    pub shift: u32,
    /// `kv_softmax_dots`: keys per row of the dot-product matrix.
    pub nu: u32,
    /// First row of this pass within the dispatch's `[b, h, c]` rows (the scratch holds rows
    /// `r0 ..`; docs/FP_CONTRACT_ATTENTION_SCRATCH.md).
    pub r0: u32,
}

impl KvParams {
    pub const MSL_SIZE: usize = 76;
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .u32s(&[self.b, self.h, self.hkv, self.tq, self.d, self.offset, self.sinks, self.window, self.ring, self.tk, self.i0, self.c])
            .0;
        b.extend_from_slice(&self.scale.to_ne_bytes());
        Bytes(b).u32s(&[self.kv_hs, self.row_len, self.group, self.shift, self.nu, self.r0]).0
    }
}

/// Gathered (mixture-of-experts) matmul parameters. Mirrors `RxGatherParams` in moe.metal.
/// x [t, kk, k] by strides; dense W by expert / output-column / contraction strides.
#[derive(Copy, Clone, Debug, Default)]
pub struct GatherParams {
    pub x_ts: i64,
    pub x_js: i64,
    pub x_cs: i64,
    pub x_off: i64,
    pub w_es: i64,
    pub w_ns: i64,
    pub w_ks: i64,
    pub w_off: i64,
    pub t: u32,
    pub kk: u32,
    pub n: u32,
    pub k: u32,
    pub e: u32,
    pub idx_off: u32,
    pub max_items: u32,
    /// Kernel-specific word (`gather_gguf_qmatvec_swiglu`: the bits of -1.0).
    pub aux: u32,
}

impl GatherParams {
    pub const MSL_SIZE: usize = 96;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .i64s(&[self.x_ts, self.x_js, self.x_cs, self.x_off, self.w_es, self.w_ns, self.w_ks, self.w_off])
            .u32s(&[self.t, self.kk, self.n, self.k, self.e, self.idx_off, self.max_items, self.aux])
            .0
    }
}

/// Flash-attention per-dispatch constants beyond [`AttnParams`]. Mirrors `RxFlashParams` in
/// flash_attention.metal.
#[derive(Copy, Clone, Debug, Default)]
pub struct FlashParams {
    /// Decode: segment partials per row (the dispatched segments). Prefill: ceil(tk / SEGMENT).
    pub nseg: u32,
    /// 0: write segment partials (decode, nseg > 1); 1: final output; 2: prefill running every
    /// segment (a test knob, same bits).
    pub mode: u32,
    /// KV cache (docs/FP_CONTRACT_FLASH_KV.md): attention sinks S (0 without a cache).
    pub sinks: u32,
    /// KV cache: ring rows R (0: position j at row j).
    pub ring: u32,
    /// Decode: dispatched segment x is segment x when x < nsk, else `wseg + x - nsk` (the sink
    /// segments, then the window's); 0, 0 dispatch every segment.
    pub nsk: u32,
    pub wseg: u32,
    /// K/V storage elements per key row: D, or a packed quantised row's u32 words.
    pub row_len: u32,
    /// Packed 8-bit rows: values per group (0 otherwise).
    pub group: u32,
}

impl FlashParams {
    pub const MSL_SIZE: usize = 32;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE)).u32s(&[self.nseg, self.mode, self.sinks, self.ring, self.nsk, self.wseg, self.row_len, self.group]).0
    }
}

/// Gated-delta-rule dimensions. Mirrors `RxGdrParams` in linear_attention.metal.
#[derive(Copy, Clone, Debug, Default)]
pub struct GdrParams {
    pub b: u32,
    pub t: u32,
    pub hk: u32,
    pub hv: u32,
    pub dk: u32,
    pub dv: u32,
}

impl GdrParams {
    pub const MSL_SIZE: usize = 24;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE)).u32s(&[self.b, self.t, self.hk, self.hv, self.dk, self.dv]).0
    }
}

/// Mamba2 scan dimensions. Mirrors `RxMamba2Params` in mamba2.metal.
#[derive(Copy, Clone, Debug, Default)]
pub struct Mamba2Params {
    pub b: u32,
    pub t: u32,
    pub g: u32,
    pub h: u32,
    pub n: u32,
    pub p: u32,
}

impl Mamba2Params {
    pub const MSL_SIZE: usize = 24;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE)).u32s(&[self.b, self.t, self.g, self.h, self.n, self.p]).0
    }
}

/// Indirect-indexed QSA sparse GQA attention constants. Mirrors `RxQsaAttnParams` in
/// `qsa_attention.metal` (`docs/FP_CONTRACT_QWEN4.md` §3.5).
#[derive(Copy, Clone, Debug, Default)]
pub struct QsaAttnParams {
    pub b: u32,
    pub h: u32,
    pub hkv: u32,
    pub tq: u32,
    pub max_keys: u32,
    pub cap: u32,
    pub d: u32,
    pub kv_bs: u32,
    pub kv_hs: u32,
    pub q_i0: u32,
    pub q_c: u32,
    pub g0: u32,
    pub gc: u32,
    pub scale: f32,
}

impl QsaAttnParams {
    pub const MSL_SIZE: usize = 56;
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .u32s(&[
                self.b,
                self.h,
                self.hkv,
                self.tq,
                self.max_keys,
                self.cap,
                self.d,
                self.kv_bs,
                self.kv_hs,
                self.q_i0,
                self.q_c,
                self.g0,
                self.gc,
            ])
            .0;
        b.extend_from_slice(&self.scale.to_ne_bytes());
        b
    }
}

/// On-device QSA top-k block selection, block->key expansion, and tail append constants.
/// Mirrors `RxQsaSelectParams` in `qsa_attention.metal` (`docs/FP_CONTRACT_QWEN4.md` §3.4).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct QsaSelectParams {
    pub b: u32,
    pub tq: u32,
    pub pool_width: u32,
    pub n_pool: u32,
    pub offset: u32,
    pub r: u32,
    pub b_top: u32,
    pub max_keys: u32,
}

impl QsaSelectParams {
    pub const MSL_SIZE: usize = 32;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .u32s(&[
                self.b,
                self.tq,
                self.pool_width,
                self.n_pool,
                self.offset,
                self.r,
                self.b_top,
                self.max_keys,
            ])
            .0
    }
}

/// Inkling 2 fused relative-position + dynamic zero-sink + SWA GQA attention constants.
/// Mirrors `RxRelSinkAttnParams` in `rel_sink_attention.metal` (`docs/FP_CONTRACT_INKLING2.md` §2.3).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RelSinkAttnParams {
    pub b: u32,
    pub h: u32,
    pub hkv: u32,
    pub tq: u32,
    pub tk: u32,
    pub d: u32,
    pub offset: u32,
    pub window: u32,
    pub extent: u32,
    pub max_vis: u32,
    pub kv_bs: u32,
    pub kv_hs: u32,
    pub q_i0: u32,
    pub q_c: u32,
    pub g0: u32,
    pub gc: u32,
    pub scale_bits: u32,
}

impl RelSinkAttnParams {
    pub const MSL_SIZE: usize = 68;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .u32s(&[
                self.b,
                self.h,
                self.hkv,
                self.tq,
                self.tk,
                self.d,
                self.offset,
                self.window,
                self.extent,
                self.max_vis,
                self.kv_bs,
                self.kv_hs,
                self.q_i0,
                self.q_c,
                self.g0,
                self.gc,
                self.scale_bits,
            ])
            .0
    }
}

/// Tier T2 exact Multi-head Latent Attention parameters. Mirrors `RxMlaAttnParams` in
/// `mla_attention.metal`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MlaAttnParams {
    pub b: u32,
    pub h: u32,
    pub tq: u32,
    pub tk: u32,
    pub dk: u32,
    pub dv: u32,
    pub offset: u32,
    pub causal: u32,
    pub q_i0: u32,
    pub q_c: u32,
    pub kv_bs: u32,
    pub scale_bits: u32,
}

impl MlaAttnParams {
    pub const MSL_SIZE: usize = 48;
    pub fn to_bytes(&self) -> Vec<u8> {
        Bytes(Vec::with_capacity(Self::MSL_SIZE))
            .u32s(&[
                self.b,
                self.h,
                self.tq,
                self.tk,
                self.dk,
                self.dv,
                self.offset,
                self.causal,
                self.q_i0,
                self.q_c,
                self.kv_bs,
                self.scale_bits,
            ])
            .0
    }
}
