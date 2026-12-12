# Linear attention gradients (`reference::linear_attention` ↔ `linear_attention_grad.metal`; `rustmlx::linear::grad`)

Part of the floating-point contract ([FP_CONTRACT.md](FP_CONTRACT.md)). It pins the reverse-mode rule of
`Prim::GatedDeltaRule` ([FP_CONTRACT_LINEAR_ATTENTION.md](FP_CONTRACT_LINEAR_ATTENTION.md), step 6), which LoRA
on hybrid (Qwen3.5) models needs: the adapters before or inside a linear-attention layer receive their gradient
through the recurrence. Notation as there: `+ − · fma` are `reference::ops` (FTZ/DAZ, RNE), `neg` is the sign
flip, `lane_sum(s, x)` is the forward's 32-lane FMA chains followed by the xor butterfly (offsets 16, 8, 4, 2, 1),
and `tree-sum` is the fixed reduction tree (FP_CONTRACT.md "Reductions"). Everything around the recurrence (conv,
gates, norms) is differentiated by the generic rules of FP_CONTRACT.md "Autodiff". That includes the exp guard
pinned there, which keeps the SiLU, sigmoid and softplus gradients finite where `exp` overflows.

## The rule

Forward node: inputs `q, k` [B, T, Hk, Dk], `v` [B, T, Hv, Dv], `α, β` [B, T, Hv], `S_0` [B, Hv, Dv, Dk] (all f32).
Output: `[S_T | y]`. Cotangent `g` of that packed output: `dS_T = g[..B·Hv·Dv·Dk]` as [B, Hv, Dv, Dk] and
`dy = g[B·Hv·Dv·Dk..]` as [B, T, Hv, Dv].

**Per column** `(b, h, j)` (key head `κ = h / (Hv/Hk)`, group size `G = Hv/Hk`), with `S_t` the forward's state
row after token t (Dk values). For t = T−1 down to 0, carrying `D` (Dk values; initially row (b, h, j) of `dS_T`),
with `k, q = k̂[b, t, κ], q̂[b, t, κ]`, `a = α[b, t, h]`, `β_t = β[b, t, h]`, `v_j = v[b, t, h, j]`,
`dy_t = dy[b, t, h, j]`:

1. **Forward values** (exactly the forward's ops on `S_{t−1}`, so its bits): `s'_i = S_{t−1, i} · a`;
   `kv = lane_sum(s', k)`; `r = v_j − kv`; `δ = r · β_t`.
2. `G_i = fma(q_i, dy_t, D_i)`: the total cotangent of `S_t` (through `y_t` and through later tokens).
3. `dδ = lane_sum(G, k)`.
4. `dv = dδ · β_t`; `dβc = dδ · r`; `dkv = neg(dv)`.
5. `P_i = fma(k_i, dkv, G_i)`: the cotangent of `s'`.
6. `dαc = lane_sum(P, S_{t−1})`.
7. `Kc_i = fma(δ, G_i, dkv · s'_i)` (the product rounded, then one fma).
8. `Qc_i = dy_t · S_{t, i}`.
9. `D_i = P_i · a`: the cotangent of `S_{t−1}`.

After t = 0, `D` is row (b, h, j) of `dS_0`. (Mathematically: `S_t = s' + kδ`, `δ = (v − ⟨s', k⟩)β`,
`y_t = ⟨S_t, q⟩`; steps 2-9 are the chain rule in that order.) `lane_sum` is symmetric in its two operands
(an fma's product is exact), so `lane_sum(P, S)` = `lane_sum(S, P)`.

**Across columns** (graph ops, fixed trees; every input gradient is f32):
- `dv[b, t, h, j] = dv` of column (b, h, j) (no sum).
- `dα[b, t, h] = tree-sum_j dαc` and `dβ[b, t, h] = tree-sum_j dβc` (j = 0..Dv−1, one row).
- `dq[b, t, κ, i] = tree-sum Qc_i` and `dk[b, t, κ, i] = tree-sum Kc_i` over the G·Dv columns of key head κ,
  as one row in the order (value head `h = κ·G + g` for g = 0..G−1, then j = 0..Dv−1).
- `dS_0` as above.

All of them are stored as f32 (canonical NaN). `y`'s and `S_T`'s cotangents may be any f32 values, zeros included.
Through `try_gated_delta_rule` the state output usually has an all-zero cotangent, and then `D` starts at +0.

## Schedule: checkpoints and recomputation (no change of bits)

States are not stored by the forward. The backward recomputes them:

- **Checkpoints.** Tokens are split into chunks of C (the last may be shorter). The state at each chunk start
  is computed by the forward primitive itself, called on the token slices in order from `S_0`. The forward
  contract makes chunked calls equal to one call, so these are the forward's states, bit for bit.
- **Per chunk, last chunk first,** one `Prim::GatedDeltaRuleVjp` node takes the chunk's inputs, its start state,
  its `dy` rows and the `D` carried from the chunk after it (for the last chunk, `dS_T`). It returns
  `[Kc | Qc | dv | dβc | dαc | D at the chunk start]`. The node recomputes the chunk's states from its start
  state with the forward's step (decay, `lane_sum`, delta, fma update): the same ops on the same values. So the
  `S_t` and `s'` that steps 1-9 read are the forward's, and the node's result is a function of the definition
  alone.
- The cross-column sums are taken per chunk and written into the gradients' rows of that chunk (bit moves).
  **The gradient bits do not
  depend on C**: steps 1-9 are a sequential sweep over t that a chunk boundary only pauses (`D` is stored as
  f32, which is exact), and every cross-column sum belongs to one token.
- **Chunk size (memory rule, no effect on bits):** `C = clamp(⌊2^25 / (4·B·Hv·Dv·Dk)⌋, 1, T)`, so the two
  per-token vector outputs (`Kc`, `Qc`) of one node take at most about 64 MiB. Qwen3.5-0.8B (Hv = 16,
  Dv = Dk = 128, B = 1) gets C = 32. The stored checkpoints are `⌈T/C⌉` states per layer (1 MiB each on 0.8B).
  Each chunk's reduced sums and its carried `D` are packed into one small array `X_c` (bit moves); the next
  node reads `D` from it, and the gradients are one concatenation of the `X_c` rows in time order. The
  depth-first evaluation order then runs each chunk's reductions right after its node, so a node's `Kc`/`Qc`
  are freed at the next flush of the evaluation (bounded by its batch size) and the peak does not grow with
  T/C; total copying is O(T) (one concatenation, plus one state per chunk).
- **Kernel** (`gdr_vjp_f32_eN`, as the forward: one simdgroup per column, lane l owns `i = l + 32e`):
  - phase 1 runs the forward over the chunk, writing each `S_t` into the `Kc` slot of token t and `Qc_t`;
  - phase 2 runs steps 1-9 backward, reading `S_{t−1}` from slot t−1 (or the start state). It overwrites slot
    t with `Kc_t` only after slot t has been read for the last time (at token t+1).
  
  Each lane touches only its own elements, so no barrier is needed. A stored NaN is canonical, but any NaN
  operand gives a NaN result, so a canonicalised state changes no other bit.

## LoRA on hybrid models

The adapted layer, its scale, B = 0 identity, initialisation, loss, optimizer, batches and accumulation are
FP_CONTRACT.md "LoRA", unchanged. On a hybrid model:

- **Modules.** Full-attention layers: q/k/v/o (with `attn_output_gate`, q_proj has 2·H·hd outputs, and its
  adapter covers all of them: query and gate). Linear-attention layers: `in_proj_qkv` (D → C), `in_proj_z`
  (D → Hv·Dv), `in_proj_b`, `in_proj_a` (D → Hv) and `out_proj` (Hv·Dv → D), with module indices m = 7..11 in
  that order (after q, k, v, o, gate, up, down = 0..6, which keep their indices). Every layer may adapt its MLP
  gate/up/down. A module that a layer does not have is never adapted. A full path naming one is refused.
- **Inputs.** The four `in_proj_*` adapters read the layer's normed input h (one shared `f32(h)`), and each
  adds to its own slice of the stacked base output. `out_proj`'s adapter reads the gated output in Hugging
  Face value-head order: for a GGUF file whose `out_proj` keeps llama.cpp's tiled column order, the base
  matmul reads the tiled copy and the adapter the untiled one (the same values, other columns). The adapted
  value replaces the base output where the base model used it: before the conv for `in_proj_qkv`, before the
  gates for z, b and a.
- **B = 0 identity.** The proof in FP_CONTRACT.md "LoRA" is per adapted layer, so it holds for every module
  above. With B = 0 every adapted output equals its base output bit for bit (−0 included), so every logit does.
- **Initialisation.** A's key is `Key::new(seed).fold_in(layer).fold_in(m)` with m above; parameter order is
  layer, then m, then A before B.
- **Paths.** `model.layers.{i}.linear_attn.{name}` and `model.layers.{i}.self_attn.{name}` (canonical form).
  The adapter files follow the architecture, never the weight names: a `Qwen3_5ForConditionalGeneration`
  (every published Qwen3.5 checkpoint, also as an MLX conversion or GGUF file) uses
  `model.language_model.layers.`, PEFT's paths in that model, as does any other `*ForConditionalGeneration`
  (a nested `text_config` or that architecture, e.g. Qwen3-VL); a text-only `Qwen3_5ForCausalLM` (root
  `model_type` `qwen3_5_text` or that architecture) and the causal LMs use `model.layers.`. Targets and pattern keys
  are matched in canonical form wherever they come from (a file or code): `model.language_model.` reads as
  `model.`, `language_model.layers.` as `layers.`. Loading accepts both prefixes; the same module under
  both is a format error. An adapter is refused on a model whose layer kinds do not have its modules.
- **Refused** (`Unsupported`): `conv1d` (not a linear layer in PEFT either), the vision tower (`visual`) and
  the MTP head (`mtp`), which rustmlx does not load; regex `target_modules` strings, as for every model.

## Evidence

`rustmlx/tests/linear_attention/grad.rs` checks:
- the VJP on GPU == CPU == an independent host oracle (states stored for every t, HF's [Dk, Dv] layout, its own
  loops), on random inputs, Hv = 2·Hk and 3·Hk, Dk not a multiple of 32, T up to 70, nonzero `dS_T`;
- chunk sizes 1, 3, 7 and T give identical bits;
- adversarial values: NaN and inf in q, k, v and the state, decays 0 and 1, beta 0 and 1, ±0 and subnormal
  cotangents, zero, −0 and inf `dS_T`, overflow inside the sweep;
- memory: the results hold only the reduced sums; at 0.8B's layer size, T = 512 in chunks of 32 peaks at about
  364 MiB (1073 MiB when every chunk's output stayed live until the end): this measured peak is what pins the
  evaluation order and the memory bound. Separately, the bytes the VJP graph's nodes output grow linearly in T
  (a unit test in `linear/grad.rs`; quadratic with a chain of row writes): that bounds the copy cost only;
- the states the backward recomputes equal the forward's stored states at chunk boundaries and mid-chunk;
- central finite differences (T3).

Oracle mutants caught: a reversed scan order, a dropped `dβ`, a dropped `dα`, a carry without the decay
(`D = P`), and a carry from the stale state (`S_t` for `S_{t−1}`). Implementation mutants caught by hand:
`Kc` unfused, carry without decay (kernel), and the cross-column sum in (column, value head) order instead of
(value head, column). LoRA on hybrid models is tested in
`rustmlx/tests/lora/hybrid.rs`.
