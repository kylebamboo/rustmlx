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
// partial last tile (no fma against padding). One barrier per tile: a half is rewritten only
// after every consumer has passed the barrier that ends its use.
//
// Measured on M3 Ultra (bf16, decode shapes; docs/ROADMAP.md "Performance analysis"): staging
// coalesced tiles and dedicated producers mattered (with every thread both loading and
// chaining, the consumers waited on their own loads each tile: 1.25-1.5x the time). Neutral or
// slower: register prefetch 2-4 tiles ahead, 8 to 64 columns per threadgroup, 32 to 512
// producers, 384-768-byte tiles, a [k/V][col][V] tile, software-pipelined or batched
// threadgroup reads in the chain, lanes loading their own columns. In a chain of dependent
// dispatches (as decode runs them) N = 4096 layers stream at 640-680 GB/s and the head at 790;
// the chains are not the limit there: with the chains removed the staging alone takes the same
// time (ROADMAP, "Dense matrix-vector round"). M = 1 chains one row (R = 1); R = 4 costs 1.2-1.5x.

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
    static_assert(R_ >= 1u && R_ <= 4u && (C_ % 32u == 0u || C_ < 32u) && C_ % V == 0u && KT % V == 0u && LDV * V * NP_ == C_ * KT, "matvec geometry");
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
        for (uint kk = 0; kk < kmax; ++kk) {
            const float wk = T::load(w[kk]);
            _Pragma("unroll") for (uint i = 0; i < Cf::R; ++i) acc[i] = fma(X[i][kk], wk, acc[i]);
        }
    }
}

template <typename T, typename Cf, typename ASrc, typename Epi, typename Out = T>
inline void rx_matvec_body_cfg(thread const ASrc& asrc,
                               device const typename T::bits* B,
                               constant RxMatmulParams&       P,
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
    }
    const uint c = col0 + tid;
    if (tid < Cf::C && c < P.n) {
        const ulong base = ulong(bz) * P.m * P.n;
        _Pragma("unroll") for (uint i = 0; i < Cf::R; ++i)
            if (i < P.m) epi(base + ulong(i) * P.n + c, Out::store(acc[i]));
    }
}

// The configuration for R rows (matvec kernels and fused epilogues): 32 columns, 256 bytes of
// each column per tile (KT = 128 for f16/bf16, 64 for f32), 256 producers: 288 threads.
template <typename T, uint R>
using RxMv = RxMvCfg<T, 32, 256, 256, R>;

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

// matvec1n: M = 1 with few columns (the plain kernel only; host rule `matmul::narrow`): 8
// columns per threadgroup and 1 KiB of each column per tile (KT = 256 for f32, 512 for
// f16/bf16), so 4x the threadgroups and a quarter of the tile round trips of matvec1; the
// consumers are lanes 0..7 of simdgroup 0, then 256 producers: 288 threads, as matvec1.
RX_INSTANTIATE("matvec1n_f32", matvec, RxF32, RxMvCfg<RxF32, 8, 1024, 256, 1>)
RX_INSTANTIATE("matvec1n_f16", matvec, RxF16, RxMvCfg<RxF16, 8, 1024, 256, 1>)
RX_INSTANTIATE("matvec1n_bf16", matvec, RxBF16, RxMvCfg<RxBF16, 8, 1024, 256, 1>)
RX_INSTANTIATE("matvec1n_f16_f32", matvec, RxF16, RxMvCfg<RxF16, 8, 1024, 256, 1>, RxF32)
RX_INSTANTIATE("matvec1n_bf16_f32", matvec, RxBF16, RxMvCfg<RxBF16, 8, 1024, 256, 1>, RxF32)
