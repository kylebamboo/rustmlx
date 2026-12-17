// Tier T1 fused causal depthwise shortconv for Inkling 2 (`ExecMode::Fast`).
// Computes static K-tap conv + optional global dynamic KV head taps + residual + rsqrt(n_eff)
// in a single Metal dispatch (replacing ~16-24 ops per shortconv call x 192 calls/token).

struct T1ShortConvParams {
    uint b;
    uint t;
    uint c;
    uint k;
    uint h_kv;
    uint has_dyn;
    float scale;
    uint _pad;
};

template <typename T>
[[kernel]] void t1_attn_shortconv(
    device const float*        PAST [[buffer(0)]],
    device const T*            CUR  [[buffer(1)]],
    device const float*        W    [[buffer(2)]],
    device const float*        DYN  [[buffer(3)]],
    device T*                  OUT  [[buffer(4)]],
    constant T1ShortConvParams& p   [[buffer(5)]],
    uint                       gid  [[thread_position_in_grid]]
) {
    const ulong total = ulong(p.b) * ulong(p.t) * ulong(p.c);
    if (ulong(gid) >= total) return;
    const uint c_idx = gid % p.c;
    const uint bt = gid / p.c;
    const uint t_idx = bt % p.t;
    const uint b_idx = bt / p.t;
    const uint km1 = p.k - 1u;

    const ulong past_base = ulong(b_idx) * ulong(km1) * ulong(p.c) + ulong(c_idx);
    const ulong cur_base = ulong(b_idx) * ulong(p.t) * ulong(p.c) + ulong(c_idx);
    const float cur_val = t1_to_f32(CUR[cur_base + ulong(t_idx) * ulong(p.c)]);

    float acc = 0.0f;
    for (uint j = 0u; j < p.k; ++j) {
        const uint pos = j + t_idx;
        const float xv = (pos < km1)
            ? PAST[past_base + ulong(pos) * ulong(p.c)]
            : t1_to_f32(CUR[cur_base + ulong(pos - km1) * ulong(p.c)]);
        acc = fma(xv, W[ulong(j) * ulong(p.c) + ulong(c_idx)], acc);
    }

    if (p.has_dyn != 0u) {
        const uint d_h = p.c / p.h_kv;
        const uint h_idx = c_idx / d_h;
        const ulong dyn_base = (ulong(bt) * ulong(p.h_kv) + ulong(h_idx)) * ulong(p.k);
        for (uint lag = 0u; lag < p.k; ++lag) {
            const uint pos = (km1 - lag) + t_idx;
            const float xv = (pos < km1)
                ? PAST[past_base + ulong(pos) * ulong(p.c)]
                : t1_to_f32(CUR[cur_base + ulong(pos - km1) * ulong(p.c)]);
            acc = fma(xv, DYN[dyn_base + ulong(lag)], acc);
        }
    }

    OUT[cur_base + ulong(t_idx) * ulong(p.c)] = t1_from_f32<T>((cur_val + acc) * p.scale);
}

#define RX_T1_SHORTCONV_INST(DTAG, DTYPE)                                                          \
    template [[host_name("t1_attn_shortconv_" #DTAG)]]                                             \
    [[kernel]] void t1_attn_shortconv<DTYPE>(                                                      \
        device const float*, device const DTYPE*, device const float*, device const float*,        \
        device DTYPE*, constant T1ShortConvParams&, uint);

RX_T1_SHORTCONV_INST(f32, float)
RX_T1_SHORTCONV_INST(f16, half)
RX_T1_SHORTCONV_INST(bf16, bfloat)
