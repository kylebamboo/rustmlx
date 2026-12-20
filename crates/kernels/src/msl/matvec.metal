// Dense matrix-vector schedule of matmul (few rows). Twin of crates/reference/src/linalg.rs,
// the same definition as the tiled kernel (matmul.metal): each output is ONE FMA chain over
// k = 0..K-1 in order from +0 on exactly widened f32 inputs, rounded once to T. There is no
// split of K: the parallelism is over the output columns (and the <= R rows) only.
//
// Schedule (bit-neutral; host constants `kernels::MatmulParams::MV_*`): a threadgroup owns C
// consecutive output columns and every row (m <= R) of one batch entry, and K advances in
// KT-wide tiles (KB_ bytes of each weight column: 256 for matvec1/matvec4 and fused heads,
// 1024 for matvec1n). The first CT = max(C, 32) threads are the consumer side: threads 0..C-1
// chain one column each, and when C < 32 (matvec1n: C = 8) the rest of that simdgroup idles,
// so producers never share a simdgroup with a chain; the NP threads after CT are producers
// (CT + NP = 288 in every configuration). Producers stage tile t+1 into one
// half of a double-buffered threadgroup tile (weights as stored bits, W[col][k]; x widened
// exactly to f32, X[row][k], rows >= m zero) while the consumers run their R chains through
// tile t in the other half, in k order, widening each weight at use, and stopping at K in a
// partial last tile (no fma against padding). Double-buffered tiles use two barriers per step:
// one RAW barrier after producers stage tile t+1 (making it visible to consumers) and one WAR
// barrier after consumers finish reading tile t (preventing fast producer simdgroups from
// overwriting buffer `h` on step t+2 before slow consumer simdgroup 0 finishes step t).
//
// Measured on M3 Ultra (bf16, decode shapes; docs/PERFORMANCE.md "Performance analysis"): staging
// coalesced tiles and dedicated producers mattered (with every thread both loading and
// chaining, the consumers waited on their own loads each tile: 1.25-1.5x the time). Neutral or
// slower: register prefetch 2-4 tiles ahead, 8 to 64 columns per threadgroup, 32 to 512
// producers, 384-768-byte tiles, a [k/V][col][V] tile, software-pipelined or batched
// threadgroup reads in the chain, lanes loading their own columns. In a chain of dependent
// dispatches (as decode runs them) N = 4096 layers stream at 640-680 GB/s and the head at 790;
// the chains are not the limit there: with the chains removed the staging alone takes the same
// time (PERFORMANCE.md, "Dense matrix-vector round"). M = 1 chains one row (R = 1); R = 4 costs 1.2-1.5x.

template <typename T, uint C_, uint KB_, uint NP_, uint R_>
struct RxMvCfg {
    typedef typename T::bits bits;
    enum : uint {
        C = C_, NP = NP_, R = R_,
        CT = C_ < 32u ? 32u : C_,  // consumer threads: one whole simdgroup when C < 32
        V = 16 / sizeof(bits),     // elements per 16-byte vector
        KT = KB_ / sizeof(bits),   // k per tile (KB_ bytes of each column)
        KP = KT + V,               // padded row pitch of the W tile
        LDV = C_ * KT / V / NP_,   // vectors per producer per tile (vector paths)
        LD = C_ * KT / NP_,        // elements per producer per tile (scalar path)
        LX = (R_ * KT + NP_ - 1) / NP_,
    };
    static_assert(R_ >= 1u && R_ <= 16u && (C_ % 32u == 0u || C_ < 32u) && C_ % V == 0u && KT % V == 0u && LDV * V * NP_ == C_ * KT, "matvec geometry");
};

template <typename Cf>
struct RxMvSmem {
    typename Cf::bits W[2][Cf::C][Cf::KP];
    float X[2][Cf::R][Cf::KT];
};

// Stages one tile (columns n0.., k0..) into W/X. Weights: `kvec` (k is the unit stride; the
// base, the column stride and K are multiples of V) reads 16-byte vectors along k; `nvec`
// (columns are the unit stride; base, k stride and N multiples of V) reads vectors along the
// columns; else one element per read, the unit-stride index fastest. A vector is all in range
// or all out. Out-of-range elements stage as 0 and are never consumed by a stored chain.
// x: one element per read along k, element `a0 + row * a_m + k * a_k` of `asrc` (a buffer, or a
// fused kernel's prologue, which writes its members when `first`).
template <typename T>
struct RxMvBufSrc {
    device const typename T::bits* a;
    typename T::bits operator()(long i, bool) const thread { return a[i]; }
};

template <typename T, typename Cf, typename ASrc>
struct RxMvStager {
    typedef vec<typename T::bits, Cf::V> VV;
    device const typename T::bits* b;
    long b_n, b_k;
    thread const ASrc& asrc;
    long a0, a_m, a_k;
    uint m, n, k;
    bool kvec, nvec, first;

    void stage(uint n0, uint k0, uint p, threadgroup typename T::bits (*W)[Cf::KP], threadgroup float (*X)[Cf::KT]) const thread {
        if (kvec) {
            VV r[Cf::LDV];
            _Pragma("unroll") for (uint q = 0; q < Cf::LDV; ++q) {
                const uint e = p + q * Cf::NP, x = e / (Cf::KT / Cf::V), kq = (e % (Cf::KT / Cf::V)) * Cf::V;
                const uint g = n0 + x, gk = k0 + kq;
                r[q] = (g < n && gk < k) ? *(device const VV*)(b + long(g) * b_n + gk) : VV(0);
            }
            _Pragma("unroll") for (uint q = 0; q < Cf::LDV; ++q) {
                const uint e = p + q * Cf::NP, x = e / (Cf::KT / Cf::V), kq = (e % (Cf::KT / Cf::V)) * Cf::V;
                *(threadgroup VV*)&W[x][kq] = r[q];
            }
        } else if (nvec) {
            VV r[Cf::LDV];
            _Pragma("unroll") for (uint q = 0; q < Cf::LDV; ++q) {
                const uint e = p + q * Cf::NP, kk = e / (Cf::C / Cf::V), xq = (e % (Cf::C / Cf::V)) * Cf::V;
                const uint g = n0 + xq, gk = k0 + kk;
                r[q] = (g < n && gk < k) ? *(device const VV*)(b + long(gk) * b_k + g) : VV(0);
            }
            _Pragma("unroll") for (uint q = 0; q < Cf::LDV; ++q) {
                const uint e = p + q * Cf::NP, kk = e / (Cf::C / Cf::V), xq = (e % (Cf::C / Cf::V)) * Cf::V;
                _Pragma("unroll") for (uint i = 0; i < Cf::V; ++i) W[xq + i][kk] = r[q][i];
            }
        } else {
            const bool k_fast = b_k == 1;
            typename T::bits r[Cf::LD];
            _Pragma("unroll") for (uint q = 0; q < Cf::LD; ++q) {
                const uint e = p + q * Cf::NP;
                const uint x = k_fast ? e / Cf::KT : e % Cf::C, kk = k_fast ? e % Cf::KT : e / Cf::C;
                const uint g = n0 + x, gk = k0 + kk;
                r[q] = (g < n && gk < k) ? b[long(g) * b_n + long(gk) * b_k] : typename T::bits(0);
            }
            _Pragma("unroll") for (uint q = 0; q < Cf::LD; ++q) {
                const uint e = p + q * Cf::NP;
                W[k_fast ? e / Cf::KT : e % Cf::C][k_fast ? e % Cf::KT : e / Cf::C] = r[q];
            }
        }
        float xr[Cf::LX];
        _Pragma("unroll") for (uint q = 0; q < Cf::LX; ++q) {
            const uint e = p + q * Cf::NP, row = e / Cf::KT, gk = k0 + e % Cf::KT;
            xr[q] = (row < m && gk < k) ? T::load(asrc(a0 + long(row) * a_m + long(gk) * a_k, first)) : 0.0f;
        }
        _Pragma("unroll") for (uint q = 0; q < Cf::LX; ++q) {
            const uint e = p + q * Cf::NP;
            if (e < Cf::R * Cf::KT) X[e / Cf::KT][e % Cf::KT] = xr[q];
        }
    }
};

// The chains of consumer lane c over one staged tile, k = 0..kmax-1 in order:
// acc[i] = fma(x[i][k], w[c][k], acc[i]).
template <typename T, typename Cf>
static inline void rx_mv_tile(threadgroup const typename T::bits (*W)[Cf::KP], threadgroup const float (*X)[Cf::KT],
                              uint c, uint kmax, thread float (&acc)[Cf::R]) {
    typedef vec<typename T::bits, Cf::V> VV;
    threadgroup const typename T::bits* w = W[c];
    if (kmax == Cf::KT) {
        if (Cf::R <= 4u) {
            _Pragma("unroll") for (uint kk = 0; kk < Cf::KT; kk += Cf::V) {
                const VV wv = *(threadgroup const VV*)(w + kk);
                float xs[Cf::R][Cf::V];
                _Pragma("unroll") for (uint i = 0; i < Cf::R; ++i)
                    _Pragma("unroll") for (uint j = 0; j < Cf::V; j += 4) {
                        const float4 x4 = *(threadgroup const float4*)&X[i][kk + j];
                        xs[i][j] = x4[0]; xs[i][j + 1] = x4[1]; xs[i][j + 2] = x4[2]; xs[i][j + 3] = x4[3];
                    }
                _Pragma("unroll") for (uint j = 0; j < Cf::V; ++j) {
                    const float wj = T::load(wv[j]);
                    _Pragma("unroll") for (uint i = 0; i < Cf::R; ++i) acc[i] = fma(xs[i][j], wj, acc[i]);
                }
            }
        } else {
            for (uint kk = 0; kk < Cf::KT; kk += Cf::V) {
                const VV wv = *(threadgroup const VV*)(w + kk);
                _Pragma("unroll") for (uint j = 0; j < Cf::V; ++j) {
                    const float wj = T::load(wv[j]);
                    _Pragma("unroll") for (uint i = 0; i < Cf::R; ++i) acc[i] = fma(X[i][kk + j], wj, acc[i]);
                }
            }
        }
    } else {
        for (uint kk = 0; kk < kmax; ++kk) {
            const float wk = T::load(w[kk]);
            _Pragma("unroll") for (uint i = 0; i < Cf::R; ++i) acc[i] = fma(X[i][kk], wk, acc[i]);
        }
    }
}

template <typename T, typename Cf, typename ASrc, typename Epi, typename Out = T>
inline void rx_matvec_body_cfg(thread const ASrc& asrc,
                               device const typename T::bits* B,
                               const RxMatmulParams           P,
                               uint3 tg, uint3 lt,
                               threadgroup RxMvSmem<Cf>&      sm,
                               thread const Epi& epi) {
    const uint tid = lt.x, col0 = tg.x * Cf::C, bz = tg.z, K = P.k;
    // operands are bound at offset 0 (offsets travel in P)
    const long boff = P.b_off + long(bz) * P.b_bs;
    const bool kvec = P.b_rs == 1 && boff % Cf::V == 0 && P.b_cs % Cf::V == 0 && K % Cf::V == 0;
    const bool nvec = !kvec && P.b_cs == 1 && boff % Cf::V == 0 && P.b_rs % Cf::V == 0 && P.n % Cf::V == 0;
    const RxMvStager<T, Cf, ASrc> st{B + boff, P.b_cs, P.b_rs, asrc, P.a_off + long(bz) * P.a_bs, P.a_rs, P.a_cs, P.m, P.n, K, kvec, nvec, tg.x == 0};
    const bool producer = tid >= Cf::CT;
    float acc[Cf::R];
    _Pragma("unroll") for (uint i = 0; i < Cf::R; ++i) acc[i] = 0.0f;
    if (producer && K > 0) st.stage(col0, 0, tid - Cf::CT, sm.W[0], sm.X[0]);
    uint h = 0;
    for (uint k0 = 0; k0 < K; k0 += Cf::KT, h ^= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (producer) {
            if (k0 + Cf::KT < K) st.stage(col0, k0 + Cf::KT, tid - Cf::CT, sm.W[h ^ 1u], sm.X[h ^ 1u]);
        } else if (tid < Cf::C) {
            rx_mv_tile<T, Cf>(sm.W[h], sm.X[h], tid, min(uint(Cf::KT), K - k0), acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint c = col0 + tid;
    if (tid < Cf::C && c < P.n) {
        const ulong base = ulong(bz) * P.m * P.n;
        _Pragma("unroll") for (uint i = 0; i < Cf::R; ++i)
            if (i < P.m) epi(base + ulong(i) * P.n + c, Out::store(acc[i]));
    }
}

// The configuration for R rows (matvec kernels and fused epilogues): 32 columns, 256 bytes of
// each column per tile for R <= 8 (128 bytes for R = 16 so W+X fit comfortably in 17 KiB of
// threadgroup memory, allowing 2 threadgroups per GPU core), 256 producers: 288 threads.
template <typename T, uint R>
using RxMv = RxMvCfg<T, 32, (R <= 8u ? 256u : 128u), 256, R>;

// The interface of generated fused kernels:
// `threadgroup RxMatvecSmem<T, R> sm; rx_matvec_body<T, R>(A, B, P, tg, lt, sm, epi);`
template <typename T, uint R>
using RxMatvecSmem = RxMvSmem<RxMv<T, R>>;
template <typename T, uint R, typename Epi, typename Out = T>
inline void rx_matvec_body(device const typename T::bits* A,
                           device const typename T::bits* B,
                           constant RxMatmulParams&       P,
                           uint3 tg, uint3 lt,
                           threadgroup RxMatvecSmem<T, R>& sm,
                           thread const Epi& epi) {
    const RxMvBufSrc<T> asrc{A};
    rx_matvec_body_cfg<T, RxMv<T, R>, RxMvBufSrc<T>, Epi, Out>(asrc, B, P, tg, lt, sm, epi);
}
// x from a fused prologue: `asrc(i, first)` is x's element i (row-major; `first` in column
// group 0, which stages every element of x once per batch entry)
template <typename T, uint R, typename ASrc, typename Epi, typename Out = T>
inline void rx_matvec_src_body(thread const ASrc& asrc,
                               device const typename T::bits* B,
                               constant RxMatmulParams&       P,
                               uint3 tg, uint3 lt,
                               threadgroup RxMatvecSmem<T, R>& sm,
                               thread const Epi& epi) {
    rx_matvec_body_cfg<T, RxMv<T, R>, ASrc, Epi, Out>(asrc, B, P, tg, lt, sm, epi);
}

template <typename T, typename Cf, typename Out = T>
[[kernel]] void matvec(device const typename T::bits* A [[buffer(0)]],
                       device const typename T::bits* B [[buffer(1)]],
                       device typename Out::bits*     Y [[buffer(2)]],
                       constant RxMatmulParams&       P [[buffer(3)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxMvSmem<Cf> sm;
    RxStoreEpi<Out> epi{Y};
    const RxMvBufSrc<T> asrc{A};
    rx_matvec_body_cfg<T, Cf, RxMvBufSrc<T>, RxStoreEpi<Out>, Out>(asrc, B, P, tg, lt, sm, epi);
}

// matvec1: M = 1 (one chain per consumer); matvec4: M = 2..4 (rows beyond M chain zeros and
// are not stored)
RX_INSTANTIATE("matvec1_f32", matvec, RxF32, RxMv<RxF32, 1>)
RX_INSTANTIATE("matvec1_f16", matvec, RxF16, RxMv<RxF16, 1>)
RX_INSTANTIATE("matvec1_bf16", matvec, RxBF16, RxMv<RxBF16, 1>)
RX_INSTANTIATE("matvec1_f16_f32", matvec, RxF16, RxMv<RxF16, 1>, RxF32)
RX_INSTANTIATE("matvec1_bf16_f32", matvec, RxBF16, RxMv<RxBF16, 1>, RxF32)
RX_INSTANTIATE("matvec4_f32", matvec, RxF32, RxMv<RxF32, 4>)
RX_INSTANTIATE("matvec4_f16", matvec, RxF16, RxMv<RxF16, 4>)
RX_INSTANTIATE("matvec4_bf16", matvec, RxBF16, RxMv<RxBF16, 4>)
RX_INSTANTIATE("matvec4_f16_f32", matvec, RxF16, RxMv<RxF16, 4>, RxF32)
RX_INSTANTIATE("matvec4_bf16_f32", matvec, RxBF16, RxMv<RxBF16, 4>, RxF32)
RX_INSTANTIATE("matvec8_f32", matvec, RxF32, RxMv<RxF32, 8>)
RX_INSTANTIATE("matvec8_f16", matvec, RxF16, RxMv<RxF16, 8>)
RX_INSTANTIATE("matvec8_bf16", matvec, RxBF16, RxMv<RxBF16, 8>)
RX_INSTANTIATE("matvec8_f16_f32", matvec, RxF16, RxMv<RxF16, 8>, RxF32)
RX_INSTANTIATE("matvec8_bf16_f32", matvec, RxBF16, RxMv<RxBF16, 8>, RxF32)
RX_INSTANTIATE("matvec16_f32", matvec, RxF32, RxMv<RxF32, 16>)
RX_INSTANTIATE("matvec16_f16", matvec, RxF16, RxMv<RxF16, 16>)
RX_INSTANTIATE("matvec16_bf16", matvec, RxBF16, RxMv<RxBF16, 16>)
RX_INSTANTIATE("matvec16_f16_f32", matvec, RxF16, RxMv<RxF16, 16>, RxF32)
RX_INSTANTIATE("matvec16_bf16_f32", matvec, RxBF16, RxMv<RxBF16, 16>, RxF32)

// matvec1n: M = 1 with few columns (the plain kernel only; host rule `matmul::narrow`): 8
// columns per threadgroup and 1 KiB of each column per tile (KT = 256 for f32, 512 for
// f16/bf16), so 4x the threadgroups and a quarter of the tile round trips of matvec1; the
// consumers are lanes 0..7 of simdgroup 0, then 256 producers: 288 threads, as matvec1.
RX_INSTANTIATE("matvec1n_f32", matvec, RxF32, RxMvCfg<RxF32, 8, 1024, 256, 1>)
RX_INSTANTIATE("matvec1n_f16", matvec, RxF16, RxMvCfg<RxF16, 8, 1024, 256, 1>)
RX_INSTANTIATE("matvec1n_bf16", matvec, RxBF16, RxMvCfg<RxBF16, 8, 1024, 256, 1>)
RX_INSTANTIATE("matvec1n_f16_f32", matvec, RxF16, RxMvCfg<RxF16, 8, 1024, 256, 1>, RxF32)
RX_INSTANTIATE("matvec1n_bf16_f32", matvec, RxBF16, RxMvCfg<RxBF16, 8, 1024, 256, 1>, RxF32)

// ---- Opt-in segmented split-K matrix-vector (docs/FP_CONTRACT_DENSE_SPLIT_K.md) ------------
// Each output is `reference::linalg::seg_dot` (RX_QSEG = 256-element chains from +0, folded
// left-to-right in ascending segment order, rounded once to Out). Grid: (ceil(N / 32), 1, batch),
// threads: 32 * clamp(ceil(K / 256), 1, 8) (<= 256 = THREADGROUP). Each simdgroup sg owns
// segment s = s0 + sg independently, staging 32 x KT weight sub-tiles via coalesced 16-byte
// vector loads with register prefetch of sub-tile e0 + KT overlapping `rx_mv_tile` FMAs;
// simdgroup 0 folds each round's partials.
#define RX_SEG_MV_COLS 32u
#define RX_SEG_MV_SG_MAX 8u

template <typename T, uint R_>
struct RxSegMvCfg {
    typedef typename T::bits bits;
    enum : uint {
        C = 32u, R = R_,
        V = 16u / sizeof(bits),      // 8 for f16/bf16, 4 for f32
        KT = 4u * V,                 // 32 for f16/bf16, 16 for f32 (128 16-byte vectors per sub-tile)
        KP = KT + V,                 // 16-byte aligned padded pitch (80 bytes/row)
        LX = (R_ * KT + 31u) / 32u,
    };
    static_assert(RX_QSEG % KT == 0u && (KP * sizeof(bits)) % 16u == 0u, "seg_matvec sub-tile alignment");
};

template <typename T, uint R>
struct RxSegMatvecSmem {
    typedef RxSegMvCfg<T, R> Cf;
    alignas(16) typename Cf::bits W[RX_SEG_MV_SG_MAX][Cf::C][Cf::KP];
    alignas(16) float X[RX_SEG_MV_SG_MAX][R][Cf::KT];
    float part[RX_SEG_MV_SG_MAX][R][Cf::C];
};

template <typename T, uint R, typename ASrc, typename Epi, typename Out = T>
inline void rx_seg_matvec_body_cfg(thread const ASrc& asrc,
                                   long a0, long a_m, long a_k,
                                   device const typename T::bits* B,
                                   long boff, long b_n, long b_k,
                                   uint M, uint N, uint K,
                                   uint col0, ulong c_base,
                                   uint tid, bool first,
                                   threadgroup RxSegMatvecSmem<T, R>& sm,
                                   thread const Epi& epi) {
    typedef RxSegMvCfg<T, R> Cf;
    typedef vec<typename T::bits, Cf::V> VV;
    const uint lane = tid % 32u, sg = tid / 32u, col = col0 + lane;
    const bool live = col < N;
    const uint nseg = (K + RX_QSEG - 1u) / RX_QSEG;
    const uint nsg = min(max(nseg, 1u), RX_SEG_MV_SG_MAX);
    const bool kvec = b_k == 1 && boff >= 0 && (boff % long(Cf::V)) == 0 && b_n >= 0 && (b_n % long(Cf::V)) == 0 && (K % Cf::V) == 0u;
    const bool nvec = !kvec && b_n == 1 && boff >= 0 && (boff % long(Cf::V)) == 0 && b_k >= 0 && (b_k % long(Cf::V)) == 0 && (N % Cf::V) == 0u;
    float tot[R];
    _Pragma("unroll") for (uint i = 0; i < R; ++i) tot[i] = -0.0f;
#if RX_MUTANT == 6
    float carry[R];
    _Pragma("unroll") for (uint i = 0; i < R; ++i) carry[i] = 0.0f;
#endif
    for (uint s0 = 0; s0 < nseg; s0 += nsg) {
        const uint s = s0 + sg;
        float pp[R];
        _Pragma("unroll") for (uint i = 0; i < R; ++i) pp[i] = 0.0f;
        if (s < nseg) { // uniform over the simdgroup
#if RX_MUTANT == 6
            _Pragma("unroll") for (uint i = 0; i < R; ++i) pp[i] = carry[i];
#endif
            const uint k0 = s * RX_QSEG, len = min(K - k0, RX_QSEG);
            if (kvec) {
                VV r[4];
                float xr[Cf::LX];
                _Pragma("unroll") for (uint q = 0; q < 4u; ++q) {
                    const uint x = q * 8u + (lane / 4u), kq = (lane % 4u) * Cf::V;
                    const uint g = col0 + x, gk = k0 + kq;
                    r[q] = (g < N && gk < K) ? *(device const VV*)(B + boff + long(g) * b_n + long(gk)) : VV(0);
                }
                _Pragma("unroll") for (uint q = 0; q < Cf::LX; ++q) {
                    const uint e = q * 32u + lane, row = e / Cf::KT, kk = e % Cf::KT;
                    xr[q] = (row < M && kk < len) ? T::load(asrc(a0 + long(row) * a_m + long(k0 + kk) * a_k, first)) : 0.0f;
                }
                for (uint e0 = 0; e0 < len; e0 += Cf::KT) {
                    const uint sub_len = min(len - e0, uint(Cf::KT));
                    _Pragma("unroll") for (uint q = 0; q < 4u; ++q) {
                        const uint x = q * 8u + (lane / 4u), kq = (lane % 4u) * Cf::V;
                        *(threadgroup VV*)&sm.W[sg][x][kq] = r[q];
                    }
                    _Pragma("unroll") for (uint q = 0; q < Cf::LX; ++q) {
                        const uint e = q * 32u + lane;
                        if (e < R * Cf::KT) sm.X[sg][e / Cf::KT][e % Cf::KT] = xr[q];
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (e0 + Cf::KT < len) {
                        const uint ngk0 = k0 + e0 + Cf::KT, nsub = min(len - (e0 + Cf::KT), uint(Cf::KT));
                        _Pragma("unroll") for (uint q = 0; q < 4u; ++q) {
                            const uint x = q * 8u + (lane / 4u), kq = (lane % 4u) * Cf::V;
                            const uint g = col0 + x, gk = ngk0 + kq;
                            r[q] = (g < N && gk < K) ? *(device const VV*)(B + boff + long(g) * b_n + long(gk)) : VV(0);
                        }
                        _Pragma("unroll") for (uint q = 0; q < Cf::LX; ++q) {
                            const uint e = q * 32u + lane, row = e / Cf::KT, kk = e % Cf::KT;
                            xr[q] = (row < M && kk < nsub) ? T::load(asrc(a0 + long(row) * a_m + long(ngk0 + kk) * a_k, first)) : 0.0f;
                        }
                    }
                    if (live) rx_mv_tile<T, Cf>(sm.W[sg], sm.X[sg], lane, sub_len, pp);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                for (uint e0 = 0; e0 < len; e0 += Cf::KT) {
                    const uint gk0 = k0 + e0, sub_len = min(len - e0, uint(Cf::KT));
                    if (nvec) {
                        VV r[4];
                        constexpr uint NV = Cf::C / Cf::V;
                        _Pragma("unroll") for (uint q = 0; q < 4u; ++q) {
                            const uint e = q * 32u + lane, kk = e / NV, xq = (e % NV) * Cf::V;
                            const uint g = col0 + xq, gk = gk0 + kk;
                            r[q] = (g < N && gk < K) ? *(device const VV*)(B + boff + long(gk) * b_k + long(g)) : VV(0);
                        }
                        _Pragma("unroll") for (uint q = 0; q < 4u; ++q) {
                            const uint e = q * 32u + lane, kk = e / NV, xq = (e % NV) * Cf::V;
                            _Pragma("unroll") for (uint c = 0; c < Cf::V; ++c) sm.W[sg][xq + c][kk] = r[q][c];
                        }
                    } else {
                        const bool k_fast = b_k == 1;
                        typename T::bits r[Cf::KT];
                        _Pragma("unroll") for (uint q = 0; q < Cf::KT; ++q) {
                            const uint e = q * 32u + lane;
                            const uint x = k_fast ? e / Cf::KT : lane, kk = k_fast ? e % Cf::KT : q;
                            const uint g = col0 + x, gk = gk0 + kk;
                            r[q] = (g < N && gk < K) ? B[boff + long(g) * b_n + long(gk) * b_k] : typename T::bits(0);
                        }
                        _Pragma("unroll") for (uint q = 0; q < Cf::KT; ++q) {
                            const uint e = q * 32u + lane;
                            const uint x = k_fast ? e / Cf::KT : lane, kk = k_fast ? e % Cf::KT : q;
                            sm.W[sg][x][kk] = r[q];
                        }
                    }
                    float xr[Cf::LX];
                    _Pragma("unroll") for (uint q = 0; q < Cf::LX; ++q) {
                        const uint e = q * 32u + lane, row = e / Cf::KT, kk = e % Cf::KT, gk = gk0 + kk;
                        xr[q] = (row < M && kk < sub_len) ? T::load(asrc(a0 + long(row) * a_m + long(gk) * a_k, first)) : 0.0f;
                    }
                    _Pragma("unroll") for (uint q = 0; q < Cf::LX; ++q) {
                        const uint e = q * 32u + lane;
                        if (e < R * Cf::KT) sm.X[sg][e / Cf::KT][e % Cf::KT] = xr[q];
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (live) rx_mv_tile<T, Cf>(sm.W[sg], sm.X[sg], lane, sub_len, pp);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
#if RX_MUTANT == 6
            if (live) {
                _Pragma("unroll") for (uint i = 0; i < R; ++i) carry[i] = pp[i];
            }
#endif
        }
        _Pragma("unroll") for (uint i = 0; i < R; ++i) sm.part[sg][i][lane] = pp[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint ns = min(nsg, nseg - s0);
            _Pragma("unroll") for (uint i = 0; i < R; ++i) {
#if RX_MUTANT == 0
                for (uint j = 0; j < ns; ++j) tot[i] = tot[i] + sm.part[j][i][lane];
#elif RX_MUTANT == 1
                for (uint j = ns; j > 0u; --j) tot[i] = tot[i] + sm.part[j - 1u][i][lane];
#elif RX_MUTANT == 2
                for (uint j = 0; j < ns; j += 2u) tot[i] = tot[i] + (j + 1u < ns ? sm.part[j][i][lane] + sm.part[j + 1u][i][lane] : sm.part[j][i][lane]);
#elif RX_MUTANT == 3
                for (uint j = 0; j < ns; ++j) tot[i] = s0 + j == 1u ? tot[i] : tot[i] + sm.part[j][i][lane];
#elif RX_MUTANT == 4
                for (uint j = 0; j < ns; ++j) {
                    const uint sc = s0 + j, t = nseg < 3u ? sc : sc == 1u ? 2u : sc == 2u ? 1u : sc;
                    tot[i] = tot[i] + sm.part[t - s0][i][lane];
                }
#elif RX_MUTANT == 5
                for (uint j = 0; j < ns; ++j) tot[i] = T::load(T::store(tot[i] + sm.part[j][i][lane]));
#elif RX_MUTANT == 6
                for (uint j = 0; j < ns; ++j) tot[i] = tot[i] + sm.part[j][i][lane];
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32u && live) {
        _Pragma("unroll") for (uint i = 0; i < R; ++i)
            if (i < M) epi(c_base + ulong(i) * N + col, Out::store(K == 0u ? 0.0f : tot[i]));
    }
}

template <typename T, uint R, typename ASrc, typename Epi, typename Out = T>
inline void rx_seg_matvec_src_body(thread const ASrc& asrc,
                                   device const typename T::bits* B,
                                   constant RxMatmulParams&       P,
                                   uint3 tg, uint3 lt,
                                   threadgroup RxSegMatvecSmem<T, R>& sm,
                                   thread const Epi& epi) {
    const uint bz = tg.z;
    rx_seg_matvec_body_cfg<T, R, ASrc, Epi, Out>(
        asrc, P.a_off + long(bz) * P.a_bs, P.a_rs, P.a_cs,
        B, P.b_off + long(bz) * P.b_bs, P.b_cs, P.b_rs,
        P.m, P.n, P.k, tg.x * RX_SEG_MV_COLS, ulong(bz) * P.m * P.n, lt.x, tg.x == 0u, sm, epi);
}

template <typename T, uint R, typename Epi, typename Out = T>
inline void rx_seg_matvec_body(device const typename T::bits* A,
                               device const typename T::bits* B,
                               constant RxMatmulParams&       P,
                               uint3 tg, uint3 lt,
                               threadgroup RxSegMatvecSmem<T, R>& sm,
                               thread const Epi& epi) {
    const RxMvBufSrc<T> asrc{A};
    rx_seg_matvec_src_body<T, R, RxMvBufSrc<T>, Epi, Out>(asrc, B, P, tg, lt, sm, epi);
}

template <typename T, uint R, typename Out = T>
[[kernel]] void seg_matvec(device const typename T::bits* A [[buffer(0)]],
                           device const typename T::bits* B [[buffer(1)]],
                           device typename Out::bits*     Y [[buffer(2)]],
                           constant RxMatmulParams&       P [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           uint3 lt [[thread_position_in_threadgroup]]) {
    threadgroup RxSegMatvecSmem<T, R> sm;
    RxStoreEpi<Out> epi{Y};
    rx_seg_matvec_body<T, R, RxStoreEpi<Out>, Out>(A, B, P, tg, lt, sm, epi);
}

RX_INSTANTIATE("seg_matvec1_f32", seg_matvec, RxF32, 1)
RX_INSTANTIATE("seg_matvec1_f16", seg_matvec, RxF16, 1)
RX_INSTANTIATE("seg_matvec1_bf16", seg_matvec, RxBF16, 1)
RX_INSTANTIATE("seg_matvec1_f16_f32", seg_matvec, RxF16, 1, RxF32)
RX_INSTANTIATE("seg_matvec1_bf16_f32", seg_matvec, RxBF16, 1, RxF32)
RX_INSTANTIATE("seg_matvec4_f32", seg_matvec, RxF32, 4)
RX_INSTANTIATE("seg_matvec4_f16", seg_matvec, RxF16, 4)
RX_INSTANTIATE("seg_matvec4_bf16", seg_matvec, RxBF16, 4)
RX_INSTANTIATE("seg_matvec4_f16_f32", seg_matvec, RxF16, 4, RxF32)
RX_INSTANTIATE("seg_matvec4_bf16_f32", seg_matvec, RxBF16, 4, RxF32)
