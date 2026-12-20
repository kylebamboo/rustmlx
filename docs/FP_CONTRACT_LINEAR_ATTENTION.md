# Linear attention contract (gated delta rule; `reference::linear_attention` ↔ `linear_attention.metal`; `rustmlx::linear`)

Part of the floating-point contract ([FP_CONTRACT.md](FP_CONTRACT.md)), whose notation, `reference::ops`
semantics, RMSNorm, RoPE, attention and matmul definitions it uses.

The Qwen3.5 hybrid decoder (sources and the HF comparison: [LINEAR_ATTENTION.md](LINEAR_ATTENTION.md)).
Notation: `R(x)` = store-then-load in the activation dtype dt; `+ − · / fma rsqrt` are `reference::ops`;
`exp`, `log` the owned `exp_f32`/`log_f32`; `neg` the sign-bit flip. Everything except the recurrence is a
graph of contracted ops (so GPU == CPU by construction, and fusion never changes it); the recurrence is one
primitive, `Prim::GatedDeltaRule`.

Shared definitions (f32, each op rounded once):
- `silu(x) = x / (1 + exp(neg(x)))` (the SwiGLU gate's definition); `sigmoid(x) = 1 / (1 + exp(neg(x)))`.
- `softplus(x) = where(x > 20, x, log(1 + exp(x)))` (PyTorch's threshold 20; there is no `log1p`, see
  LINEAR_ATTENTION.md for the difference below x ≈ −17).
- **Zero-centred RMSNorm** (every Qwen3.5 decoder norm, and q/k norm): the stored weight w is applied as
  `w1 = f32(w) + 1`, computed once at load (one f32 rounding); `y = R(rms_norm(f32(x), w1))` with the RMSNorm
  definition above run in f32, so the only rounding to dt is the last one. A GGUF file stores `w1` itself
  (f32; llama.cpp's converter computes the same `f32(w) + 1`), used as stored.

**Linear-attention layer**, input `h` [B, T, D] in dt, with Hk key heads of dim Dk, Hv value heads of dim Dv
(Hv a multiple of Hk), C = 2·Hk·Dk + Hv·Dv conv channels, kernel K:
1. `qkv = Linear(h)` [B, T, C], `z = Linear(h)` [B, T, Hv·Dv], `b = Linear(h)`, `a = Linear(h)` [B, T, Hv]
   (dense or quantised `Linear`, dt).
2. **Conv.** `xp = concat(conv_state, qkv)` along time, [B, K−1+T, C] (bit moves; the state starts as +0).
   `c[t, ch] = R(acc)` with `acc = f32(xp[t, ch]) · f32(w[ch, 0])`, then for j = 1..K−1 in order
   `acc = acc + f32(xp[t+j, ch]) · f32(w[ch, j])` (a product and a sum, each rounded; no fma). `w` is the
   `[C, 1, K]` checkpoint tensor as [C, K]: tap K−1 multiplies the current token (PyTorch's
   cross-correlation). Then `u = R(silu(f32(c)))`. The new conv state is `xp[T .. T+K−1]` (bit move).
3. `q, k, v` = the three consecutive channel ranges of u, as [B, T, Hk, Dk], [B, T, Hk, Dk], [B, T, Hv, Dv].
4. **L2 norm** (f32, not rounded to dt): for x = f32(q) and x = f32(k), per head
   `s = tree-sum(x_i · x_i)` (the fixed tree over Dk), `r = rsqrt(s + 1e-6)`, `x̂_i = x_i · r`; then
   `q̂_i = x̂_i · σ` with `σ = rsqrt(f32(Dk))` (correctly rounded).
5. **Gates** (f32): `β = f32(R(sigmoid(f32(b))))` (rounded to dt once, as HF's bf16 sigmoid);
   `g = A · softplus(f32(a) + f32(dt_bias))` with `A = neg(exp(f32(A_log)))` computed once at load;
   `α = exp(g)`. A GGUF file stores A itself (`ssm_a`, f32: llama.cpp's converter computes `-exp(A_log)` with
   PyTorch's exp, which differs from the owned exp on some values; at most 1 ulp on Qwen3.5-9B): **the file's A is used as
   stored**, so a GGUF model and the checkpoint it came from can differ in A, and only there
   (docs/LINEAR_ATTENTION.md, "GGUF files").
6. **The recurrence** (`Prim::GatedDeltaRule`, the definition; one call may cover any T ≥ 1 tokens). State
   `S` [B, Hv, Dv, Dk] in f32: row (h, j) is value column j of head h (HF's `S[.., i, j]` is our
   `S[.., j, i]`). Value head h reads key head `κ = h / (Hv / Hk)`. For each (b, h, j) independently, for
   t = 0..T−1 in order, with `k = k̂[b, t, κ]`, `q = q̂[b, t, κ]`, `a = α[b, t, h]`, `β_t = β[b, t, h]`,
   `v_j = f32(v[b, t, h, j])`:
   1. **decay first:** `s_i = S[j, i] · a` for every i (one rounding).
   2. **read** `kv = Σ_i s_i · k_i` as 32 lanes and a butterfly: lane l (0..31) owns
      `i = l, l + 32, l + 64, …` (< Dk) and computes `p_l = fma(s_i, k_i, p_l)` over its i in ascending
      order from `p_l = +0` (a lane with no i keeps +0); then the xor butterfly over the 32 lanes, offsets
      16, 8, 4, 2, 1 in that order, `p[l] = p[l] + p[l ^ off]`; `kv = p[0]`.
   3. `δ = (v_j − kv) · β_t` (a subtraction, then a product).
   4. **update:** `S[j, i] = fma(k_i, δ, s_i)` (one rounding per element).
   5. **output:** `y[b, t, h, j]` = the same lane/butterfly sum of `S[j, i] · q_i` over the updated state
      (`o_l = fma(S[j, i], q_i, o_l)` from +0, then the butterfly).
   Both y and the final S are stored as f32 (canonical NaN). Splitting the tokens over several calls, the
   state stored in between, gives the same bits as one call (f32 stores are exact; NaN stays NaN): **cached
   decode == prefill** by construction.
7. **Output.** `o = R(y)` (one rounding to dt); per value head over Dv, `n = R(rms_norm(o, 1))` (= R(x · r));
   `m = f32(n) · w_norm` in the promoted dtype: kept in f32 when the weight is stored in f32 (as in the
   published checkpoints), `R(n · w_norm)` when it is stored in dt; `out = R(f32(m) · silu(f32(z)))`; then
   `out_proj` (a GGUF file whose block-quantised `out_proj` keeps llama.cpp's tiled value-head column order
   gets its input heads in that order, a bit move: the chain then runs over the file's column order). These are
   HF's rounding points (`Qwen3_5RMSNormGated` under PyTorch type promotion, with the
   checkpoint's dtypes; HF loaded in bf16 rounds that weight and `A_log` to bf16 first).

**Full-attention layer** (Qwen3.5, `attn_output_gate`): `q_proj` gives [B, T, H, 2·hd]; per head the first
hd features are the query and the last hd the gate. q and k get the zero-centred RMSNorm over hd, then RoPE
over the first `rd = hd · partial_rotary_factor` features only (exact, validated as in FP_CONTRACT_ROPE.md; the
factor defaults to 0.25 for Qwen3.5) (tables of "RoPE" with dims = rd, split-half
pairs `(i, i + rd/2)`; features ≥ rd pass through). The model's mRoPE sections reduce to this for text
(all three position streams are equal). Attention is the default exact attention (scale `hd^-0.5`), then
`o = R(o · R(sigmoid(f32(gate))))` and `o_proj`.

**Prefill is the recurrence.** No chunked (WY/UT-transform) form is used: it sums in a different order and is
not bit-identical to step 6. Prefill runs the same per-column sequential loop; it is parallel over (b, h, j)
and sequential over t.

**The recurrence is the only definition and the only schedule allowed to run.** A chunkwise (or any other)
fast path for prefill may be added only with a proof that it gives **identical bits** to step 6 for every
input: an exhaustive bit comparison of the state update and the outputs, plus mutation checks showing that
the comparison catches order changes. "Close" is not acceptable. A path with different bits is a contract
change: a new pinned definition, written here first, and an explicit opt-in (as flash attention is), never the
default. Guard: `crates/policy` (`gated_delta_rule_has_one_schedule`) fails if `linear_attention.metal` gains a
second kernel.

**Kernel** (`gdr_f32_eN`, N = ceil(Dk/32) state elements per lane, Dk ≤ 256): one simdgroup per (b, h, j),
4 simdgroups per threadgroup (columns j..j+3 of one head). Each lane keeps its N state elements in registers
for all T steps, loads its N values of q̂ and k̂ per step (issued one token ahead: the same loads, earlier),
and runs steps 1-5 with the shared butterfly (`rx_butterfly_sum`). Output buffer: `[S (B·Hv·Dv·Dk) | y (B·T·Hv·Dv)]`, f32. **Never in place:** every
call writes a new buffer, on both streams. A failed evaluation leaves its nodes pending and evaluating again
recomputes them, so a node must not overwrite its inputs (an in-place state update would apply its tokens twice
on a re-run). Measured on Qwen3.5-0.8B: decode 38.6 ms/token with and without the in-place update (the kernel
reads S and writes S either way; the pool recycles the previous step's buffer).

**In the KV cache.** Each linear layer's state (conv window, S) is part of the cache and is committed with
the KV rows. A chunked call is atomic for it as for the rows (FP_CONTRACT.md "KV cache modes"): the
checkpoint holds the pre-call state arrays and a rollback restores them, so a retry equals a fresh run. The
cache modes (window, sinks, quantised rows) change the full-attention layers only; the recurrence has no
mode, so for linear layers every mode computes the definition above. But a linear layer after a
full-attention layer reads the residual stream that attention wrote, and a quantised or windowed cache
changes that attention output: its states then differ from the default cache's. That is the mode being a
different model (as for any layer after attention), not a state difference; linear layers before the first
attention layer have bit-identical states in every mode.

**Gradients.** `Prim::GatedDeltaRule` has a pinned VJP, and LoRA runs on hybrid models (linear-attention
projections included): [FP_CONTRACT_LINEAR_ATTENTION_GRAD.md](FP_CONTRACT_LINEAR_ATTENTION_GRAD.md). The conv,
gates and norms are differentiable graphs. Qwen3.5-MoE hybrids (`qwen3_5_moe_text`, `qwen35moe`) load with a sparse MoE in place of the MLP; Qwen3-Next (`qwen3_next`) is refused at load.

- **Evidence:** `rustmlx/tests/linear_attention/`: the recurrence GPU == CPU == an independent hand-written
  oracle (HF's [Dk, Dv] state layout, its own lane loops) on random and adversarial inputs (NaN/inf in q, k,
  v and the state, decays 0 and 1, `exp(g)` underflow, β = 0 and 1, subnormals, T up to 300, Dk not a
  multiple of 32, Hv = 2·Hk), chunked calls == one call; a re-run after a failed evaluation equals a clean run; a layer
  (conv, norms, gates) GPU == CPU == a per-token host oracle; a synthetic hybrid model GPU == CPU logits and
  cached decode == prefill; oracle mutants (S^T k chain reversed, butterfly order reversed, decay after the
  update, conv taps reversed, no L2 norm, no output gate, no attention gate) are each detected.
