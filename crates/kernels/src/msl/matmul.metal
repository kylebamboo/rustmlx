// Tiled matmul. Twin of crates/reference/src/linalg.rs.
// Each output is one FMA chain in k order starting from +0 (the T2 contract). Tiles are
// staged through threadgroup memory as exactly-widened f32; each thread walks k strictly in
// order across tiles and stops at K (no fma against padding), so tiling never changes bits.
//
// Schedule (bit-neutral; host constants in `kernels::MatmulParams`): a threadgroup of
// WX x WY threads computes a BM x BN output tile (BM = WY * RM, BN = WX * RN), each thread
// owning an RM x RN register block of independent chains (rows ty*RM.., columns tx*RN..).
// K advances in BK-wide tiles staged as [k][row] and [k][col], so a thread reads its
// operands for one k step with float4 threadgroup loads. Measured on M3 Ultra (bf16, f32):
// 8x4 blocks on 16x8 threads with BK = 16 were best; 8x8 blocks spill (about 5x slower),
// BK = 32 and register-staged prefetch of the next tile were slower (threadgroup memory
// per group and register pressure limit occupancy).
//
// Configurations:
// - RxMmBig   64x64 tiles, 16x8 threads, 8x4 per thread: dense `SEG = 0` matmul, fused
//             epilogues, transposed `*_qmatmul_t`, and attention stages (32 acc regs);
// - RxMmSeg64 64x64 tiles, 16x16 threads, 4x4 per thread: segmented `SEG = RX_QSEG` matmul
//             (`seg_matmul`, `qmatmul`, `gguf_qmatmul`, `gather_*qmatmul`), keeping dual
//             `acc + tot` at 32 floats/thread to avoid the 64-register spill of 8x4;
// - RxMmSmall 32x64 tiles (M x N), 16x8 threads, 4x4 per thread: few rows (short prompts), where
//             the big tile leaves too few threadgroups for narrow outputs.

template <uint RM_, uint RN_, uint WX_, uint WY_, uint BK_>
struct RxMmCfg {
    enum : uint { RM = RM_, RN = RN_, WX = WX_, WY = WY_, BK = BK_, BM = WY_ * RM_, BN = WX_ * RN_, NT = WX_ * WY_ };
};
typedef RxMmCfg<8, 4, 16, 8, 16> RxMmBig;
typedef RxMmCfg<4, 4, 16, 16, 16> RxMmSeg64;
typedef RxMmCfg<4, 4, 16, 8, 16> RxMmSmall;

// Must match `kernels::MatmulParams::to_bytes`.
struct RxMatmulParams {
    long a_rs, a_cs, a_bs, a_off;   // A strides (row, col, batch) and offset, in elements
    long b_rs, b_cs, b_bs, b_off;   // B strides (row, col, batch) and offset
    uint m, n, k, batch;
};

// Threadgroup staging of one k tile.
template <typename C>
struct RxMmSmem {
    float As[C::BK][C::BM];
    float Bs[C::BK][C::BN];
};
typedef RxMmSmem<RxMmBig> RxMatmulSmem;        // the default (used by generated fused kernels)
typedef RxMmSmem<RxMmSeg64> RxSegMatmulSmem;   // 64x64 segmented split-K configuration (16x16 threads)
typedef RxMmSmem<RxMmSmall> RxMatmulSmallSmem; // 32x64 small-M tiled configuration

// Epilogue visitor: receives each output's linear row-major index and its stored bits
// (already rounded to T). The plain kernel stores; fused kernels run an elementwise chain.
template <typename T>
struct RxStoreEpi {
    device typename T::bits* y;
    void operator()(ulong i, typename T::bits v) const thread { y[i] = v; }
};

// One k step of every chain of the thread's block: acc[i][j] = fma(A[row i][kk], B[kk][col j], acc[i][j]).
template <typename C>
static inline void rx_mm_fma_step(threadgroup const RxMmSmem<C>& sm, uint ty, uint tx, uint kk,
                                  thread float (&acc)[C::RM][C::RN]) {
    float a[C::RM], b[C::RN];
    _Pragma("unroll") for (uint i = 0; i < C::RM; i += 4) {
        const float4 v = *(threadgroup const float4*)&sm.As[kk][ty * C::RM + i];
        a[i] = v[0]; a[i + 1] = v[1]; a[i + 2] = v[2]; a[i + 3] = v[3];
    }
    _Pragma("unroll") for (uint j = 0; j < C::RN; j += 4) {
        const float4 v = *(threadgroup const float4*)&sm.Bs[kk][tx * C::RN + j];
        b[j] = v[0]; b[j + 1] = v[1]; b[j + 2] = v[2]; b[j + 3] = v[3];
    }
    _Pragma("unroll") for (uint i = 0; i < C::RM; ++i)
        _Pragma("unroll") for (uint j = 0; j < C::RN; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
}

// Strided-operand tile loader: the X (rows or columns) x BK (k) tile of an operand.
// The thread-to-element map follows the operand's unit stride (coalesced device reads);
// it changes which thread stages a value, never the value. Out-of-range elements are 0
// and are never consumed by an in-range chain (rows/columns beyond M/N are not stored;
// k beyond K is never stepped). With `vec` (the unit-stride axis, its extent, the other
// stride and the base all multiples of 4 elements) each read is one 4-element vector
// load along the unit-stride axis, all 4 in range or all out (same values, fewer loads).
template <typename T, typename C, uint X>
struct RxStridedTile {
    enum : uint { LD = X * C::BK / C::NT, LDV = LD / 4 };  // elements per thread
    static_assert(LD % 4 == 0 && C::BK % 4 == 0 && X % 4 == 0, "vector staging needs 4 | LD, BK, X");
    typedef vec<typename T::bits, 4> V4;
    device const typename T::bits* p;
    long s_mn, s_k;   // strides along the tile's row/col index and along k
    uint lim_mn, lim_k;
    bool k_fast;      // k is the unit-stride index
    bool vec;         // 4-element vector reads along the unit-stride index
    float r[LD];      // staged tile values

    // device -> registers -> threadgroup memory
    void fetch(uint mn0, uint k0, uint tid) thread {
        if (vec && k_fast) {
            _Pragma("unroll") for (uint q = 0; q < LDV; ++q) {
                const uint c = tid + q * C::NT, x = c / (C::BK / 4), kq = (c % (C::BK / 4)) * 4;
                const uint g = mn0 + x, gk = k0 + kq;
                const V4 v = (g < lim_mn && gk < lim_k) ? *(device const V4*)(p + long(g) * s_mn + gk) : V4(0);
                _Pragma("unroll") for (uint i = 0; i < 4; ++i) r[4 * q + i] = (g < lim_mn && gk < lim_k) ? T::load(v[i]) : 0.0f;
            }
        } else if (vec) {
            _Pragma("unroll") for (uint q = 0; q < LDV; ++q) {
                const uint c = tid + q * C::NT, kk = c / (X / 4), xq = (c % (X / 4)) * 4;
                const uint g = mn0 + xq, gk = k0 + kk;
                const V4 v = (g < lim_mn && gk < lim_k) ? *(device const V4*)(p + long(gk) * s_k + g) : V4(0);
                _Pragma("unroll") for (uint i = 0; i < 4; ++i) r[4 * q + i] = (g < lim_mn && gk < lim_k) ? T::load(v[i]) : 0.0f;
            }
        } else {
            _Pragma("unroll") for (uint q = 0; q < LD; ++q) {
                const uint e = tid + q * C::NT;
                const uint x = k_fast ? e / C::BK : e % X;
                const uint kk = k_fast ? e % C::BK : e / X;
                const uint g = mn0 + x, gk = k0 + kk;
                r[q] = (g < lim_mn && gk < lim_k) ? T::load(p[long(g) * s_mn + long(gk) * s_k]) : 0.0f;
            }
        }
    }
    void commit(threadgroup float (*S)[X], uint tid) const thread {
        if (vec && k_fast) {
            _Pragma("unroll") for (uint q = 0; q < LDV; ++q) {
                const uint c = tid + q * C::NT, x = c / (C::BK / 4), kq = (c % (C::BK / 4)) * 4;
                _Pragma("unroll") for (uint i = 0; i < 4; ++i) S[kq + i][x] = r[4 * q + i];
            }
        } else if (vec) {
            _Pragma("unroll") for (uint q = 0; q < LDV; ++q) {
                const uint c = tid + q * C::NT, kk = c / (X / 4), xq = (c % (X / 4)) * 4;
                *(threadgroup float4*)&S[kk][xq] = float4(r[4 * q], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]);
            }
        } else {
            _Pragma("unroll") for (uint q = 0; q < LD; ++q) {
                const uint e = tid + q * C::NT;
                const uint x = k_fast ? e / C::BK : e % X;
                const uint kk = k_fast ? e % C::BK : e / X;
                S[kk][x] = r[q];
            }
        }
    }
};

// A strided tile loader at element offset `off` from `base`. `aligned_base`: the binding
// of `base` is 4-element aligned (offset-0 bindings), so `off` decides vector alignment.
template <typename T, typename C, uint X>
static inline RxStridedTile<T, C, X> rx_strided_tile(device const typename T::bits* base, long off, long s_mn, long s_k,
                                                     uint lim_mn, uint lim_k, bool aligned_base) {
    const bool k_fast = s_k == 1;
    const long other = k_fast ? s_mn : s_k;
    const uint lim_u = k_fast ? lim_k : lim_mn;
    const bool vec = aligned_base && (k_fast || s_mn == 1) && (off & 3) == 0 && (other & 3) == 0 && (lim_u & 3u) == 0;
    return RxStridedTile<T, C, X>{base + off, s_mn, s_k, lim_mn, lim_k, k_fast, vec};
}

// K-segment size of the quantised matmul family (reference::linalg::QSEG; pinned).
#define RX_QSEG 256u

// Fold mutants of the quantised matmul family (here and in quant.metal's rx_qmv_row), for
// mutation testing only (docs/MUTATION.md): 0, the definition, unless a test-only context
// (`kernels::Context::new_fold_mutant`) defines another value; the preprocessor removes the
// other branches.
#ifndef RX_MUTANT
#define RX_MUTANT 0
#endif

// Generic tiled body. LA / LB stage the A tile [k][row] and the B tile [k][col] for k0:
// fetch(mn0, k0, tid) reads device memory into the loader's registers, commit(tile, tid)
// writes them to threadgroup memory. With PF the next tile's fetch is issued before the
// current tile's FMAs (latency hiding when few threadgroups share a core); without, it
// runs right before its commit (fewer live registers, better occupancy). Either way every
// chain starts at +0 and takes k = 0..K-1 in order: full k tiles run a constant-trip loop,
// a partial last tile stops at K. epi(row, col, acc) receives each in-range output's
// final chain value; epilogues round it to T exactly once (T::store).
//
// SEG = 0: one chain per output (dense matmul). SEG > 0 (the quantised matmul family,
// docs/FP_CONTRACT.md "Quantised matmul family", SEG = RX_QSEG): the chains restart at +0
// at every SEG-element K boundary (every SEG / BK tiles) and at the end of K, where each
// segment's chain is added into a running total `tot` that starts at -0 (the identity of
// add for every non-subnormal value; chain results are never subnormal): the sequential
// left fold of the segment partials, with one extra accumulator per output.
template <typename T, typename C, bool PF, uint SEG = 0, typename LA, typename LB, typename Epi>
inline void rx_mm_tiles(thread LA& la, thread LB& lb, uint m, uint n, uint K, uint row0, uint col0,
                        uint3 lt, threadgroup RxMmSmem<C>& sm, thread const Epi& epi) {
    static_assert(SEG % C::BK == 0u, "segment boundaries fall on k-tile boundaries");
    const uint tid = lt.y * C::WX + lt.x;
    float acc[C::RM][C::RN];
    float tot[C::RM][C::RN]; // SEG only (unused, and removed, otherwise)
#if RX_MUTANT == 2 || RX_MUTANT == 4
    float pend[C::RM][C::RN]; // mutant: a held-back segment partial
#endif
    _Pragma("unroll") for (uint i = 0; i < C::RM; ++i)
        _Pragma("unroll") for (uint j = 0; j < C::RN; ++j) {
            acc[i][j] = 0.0f;
            tot[i][j] = -0.0f;
        }
    if (PF && K > 0) {
        la.fetch(row0, 0, tid);
        lb.fetch(col0, 0, tid);
    }
    for (uint k0 = 0; k0 < K; k0 += C::BK) {
        if (!PF) {
            la.fetch(row0, k0, tid);
            lb.fetch(col0, k0, tid);
        }
        la.commit(sm.As, tid);
        lb.commit(sm.Bs, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (PF && k0 + C::BK < K) {
            la.fetch(row0, k0 + C::BK, tid);
            lb.fetch(col0, k0 + C::BK, tid);
        }
        const uint kmax = min(uint(C::BK), K - k0);
        if (kmax == C::BK) {
            for (uint kk = 0; kk < C::BK; ++kk) rx_mm_fma_step<C>(sm, lt.y, lt.x, kk, acc);
        } else {
            for (uint kk = 0; kk < kmax; ++kk) rx_mm_fma_step<C>(sm, lt.y, lt.x, kk, acc);
        }
        if (SEG != 0u && ((k0 + C::BK) % max(SEG, 1u) == 0u || k0 + C::BK >= K)) {
#if RX_MUTANT >= 2 && RX_MUTANT <= 4 // test-only mutants (docs/MUTATION.md); s: the segment just completed
            const uint s = k0 / max(SEG, 1u);
            const bool last = k0 + C::BK >= K;
#endif
            _Pragma("unroll") for (uint i = 0; i < C::RM; ++i)
                _Pragma("unroll") for (uint j = 0; j < C::RN; ++j) {
#if RX_MUTANT == 0 // the definition
                    tot[i][j] = tot[i][j] + acc[i][j];
                    acc[i][j] = 0.0f;
#elif RX_MUTANT == 2 // pairwise: tot + (p_2i + p_2i+1)
                    if (s % 2u == 0u && !last) pend[i][j] = acc[i][j];
                    else tot[i][j] = tot[i][j] + (s % 2u == 1u ? pend[i][j] + acc[i][j] : acc[i][j]);
                    acc[i][j] = 0.0f;
#elif RX_MUTANT == 3 // segment 1 dropped
                    tot[i][j] = s == 1u ? tot[i][j] : tot[i][j] + acc[i][j];
                    acc[i][j] = 0.0f;
#elif RX_MUTANT == 4 // segments 1 and 2 swapped (when both exist)
                    if (s == 1u && !last) pend[i][j] = acc[i][j];
                    else if (s == 2u) tot[i][j] = (tot[i][j] + acc[i][j]) + pend[i][j];
                    else tot[i][j] = tot[i][j] + acc[i][j];
                    acc[i][j] = 0.0f;
#elif RX_MUTANT == 5 // the running fold rounded to T at every step
                    tot[i][j] = T::load(T::store(tot[i][j] + acc[i][j]));
                    acc[i][j] = 0.0f;
#elif RX_MUTANT == 6 // the chain not restarted at +0
                    tot[i][j] = tot[i][j] + acc[i][j];
#else // 1 (reversal) has no streaming form: the definition
                    tot[i][j] = tot[i][j] + acc[i][j];
                    acc[i][j] = 0.0f;
#endif
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("unroll") for (uint i = 0; i < C::RM; ++i) {
        _Pragma("unroll") for (uint j = 0; j < C::RN; ++j) {
            const uint r = row0 + lt.y * C::RM + i, c = col0 + lt.x * C::RN + j;
            if (r < m && c < n) epi(r, c, (SEG != 0u && K != 0u) ? tot[i][j] : acc[i][j]);
        }
    }
}

// Adapts a linear-index epilogue (row-major [batch, M, N], stored bits) to rx_mm_tiles'
// (row, col, chain value) form: the single rounding to T happens here.
template <typename T, typename Epi>
struct RxLinearEpi {
    thread const Epi& epi;
    ulong base;  // batch * M * N
    uint n;
    void operator()(uint r, uint c, float acc) const thread { epi(base + ulong(r) * n + c, T::store(acc)); }
};

template <typename T, typename C, typename Epi, typename Out = T, bool PF = false, uint SEG = 0>
inline void rx_matmul_body_cfg(device const typename T::bits* A,
                               device const typename T::bits* B,
                               constant RxMatmulParams&       P,
                               uint3 tg, uint3 lt,
                               threadgroup RxMmSmem<C>&       sm,
                               thread const Epi& epi) {
    const uint row0 = tg.y * C::BM, col0 = tg.x * C::BN, bz = tg.z;
    // operands are bound at offset 0 (offsets travel in P)
    RxStridedTile<T, C, C::BM> la = rx_strided_tile<T, C, C::BM>(A, P.a_off + long(bz) * P.a_bs, P.a_rs, P.a_cs, P.m, P.k, true);
    RxStridedTile<T, C, C::BN> lb = rx_strided_tile<T, C, C::BN>(B, P.b_off + long(bz) * P.b_bs, P.b_cs, P.b_rs, P.n, P.k, true);
    RxLinearEpi<Out, Epi> le{epi, ulong(bz) * P.m * P.n, P.n};
    rx_mm_tiles<T, C, PF, SEG>(la, lb, P.m, P.n, P.k, row0, col0, lt, sm, le);
}

// The default-configuration body, the interface of generated fused kernels:
// `threadgroup RxMatmulSmem sm; rx_matmul_body<T>(A, B, P, tg, lt, sm, epi);`
template <typename T, typename Epi, typename Out = T>
inline void rx_matmul_body(device const typename T::bits* A,
                           device const typename T::bits* B,
                           constant RxMatmulParams&       P,
                           uint3 tg, uint3 lt,
                           threadgroup RxMatmulSmem&      sm,
                           thread const Epi& epi) {
    rx_matmul_body_cfg<T, RxMmBig, Epi, Out>(A, B, P, tg, lt, sm, epi);
}

template <typename T, typename Epi, typename Out = T>
inline void rx_matmul_small_body(device const typename T::bits* A,
                                 device const typename T::bits* B,
                                 constant RxMatmulParams&       P,
                                 uint3 tg, uint3 lt,
                                 threadgroup RxMatmulSmallSmem& sm,
                                 thread const Epi& epi) {
    rx_matmul_body_cfg<T, RxMmSmall, Epi, Out, true>(A, B, P, tg, lt, sm, epi);
}

// Opt-in segmented split-K tiled body (`HeadKind::SegMatmul`, docs/FP_CONTRACT_DENSE_SPLIT_K.md).
template <typename T, typename Epi, typename Out = T>
inline void rx_seg_matmul_body(device const typename T::bits* A,
                               device const typename T::bits* B,
                               constant RxMatmulParams&       P,
                               uint3 tg, uint3 lt,
                               threadgroup RxSegMatmulSmem&   sm,
                               thread const Epi& epi) {
    rx_matmul_body_cfg<T, RxMmSeg64, Epi, Out, false, RX_QSEG>(A, B, P, tg, lt, sm, epi);
}

template <typename T, typename C = RxMmBig, bool PF = false, typename Out = T>
[[kernel]] void matmul(device const typename T::bits* A [[buffer(0)]],
                       device const typename T::bits* B [[buffer(1)]],
                       device typename Out::bits*     C_out [[buffer(2)]],
                       constant RxMatmulParams&       P [[buffer(3)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    RxStoreEpi<Out> epi{C_out};
    rx_matmul_body_cfg<T, C, RxStoreEpi<Out>, Out, PF>(A, B, P, tg, lt, sm, epi);
}

template <typename T, typename C = RxMmBig, bool PF = false, typename Out = T>
[[kernel]] void seg_matmul(device const typename T::bits* A [[buffer(0)]],
                           device const typename T::bits* B [[buffer(1)]],
                           device typename Out::bits*     C_out [[buffer(2)]],
                           constant RxMatmulParams&       P [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMmSmem<C> sm;
    RxStoreEpi<Out> epi{C_out};
    rx_matmul_body_cfg<T, C, RxStoreEpi<Out>, Out, PF, RX_QSEG>(A, B, P, tg, lt, sm, epi);
}

RX_INSTANTIATE("matmul_f32", matmul, RxF32)
RX_INSTANTIATE("matmul_f16", matmul, RxF16)
RX_INSTANTIATE("matmul_bf16", matmul, RxBF16)
RX_INSTANTIATE("matmul_f16_f32", matmul, RxF16, RxMmBig, false, RxF32)
RX_INSTANTIATE("matmul_bf16_f32", matmul, RxBF16, RxMmBig, false, RxF32)
RX_INSTANTIATE("matmul_small_f32", matmul, RxF32, RxMmSmall, true)
RX_INSTANTIATE("matmul_small_f16", matmul, RxF16, RxMmSmall, true)
RX_INSTANTIATE("matmul_small_bf16", matmul, RxBF16, RxMmSmall, true)
RX_INSTANTIATE("matmul_small_f16_f32", matmul, RxF16, RxMmSmall, true, RxF32)
RX_INSTANTIATE("matmul_small_bf16_f32", matmul, RxBF16, RxMmSmall, true, RxF32)

RX_INSTANTIATE("seg_matmul_f32", seg_matmul, RxF32, RxMmSeg64, false)
RX_INSTANTIATE("seg_matmul_f16", seg_matmul, RxF16, RxMmSeg64, false)
RX_INSTANTIATE("seg_matmul_bf16", seg_matmul, RxBF16, RxMmSeg64, false)
RX_INSTANTIATE("seg_matmul_f16_f32", seg_matmul, RxF16, RxMmSeg64, false, RxF32)
RX_INSTANTIATE("seg_matmul_bf16_f32", seg_matmul, RxBF16, RxMmSeg64, false, RxF32)
RX_INSTANTIATE("seg_matmul_small_f32", seg_matmul, RxF32, RxMmSmall, true)
RX_INSTANTIATE("seg_matmul_small_f16", seg_matmul, RxF16, RxMmSmall, true)
RX_INSTANTIATE("seg_matmul_small_bf16", seg_matmul, RxBF16, RxMmSmall, true)
RX_INSTANTIATE("seg_matmul_small_f16_f32", seg_matmul, RxF16, RxMmSmall, true, RxF32)
RX_INSTANTIATE("seg_matmul_small_bf16_f32", seg_matmul, RxBF16, RxMmSmall, true, RxF32)

#ifndef RX_GENERATED // library-only: generated (fused) kernels never call these
kernel void matmul_params_size(device uint* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) y[0] = uint(sizeof(RxMatmulParams));
}
#endif
