# FP contract: Nemotron-H (Mamba2 hybrid)

Tier T2 (`GPU == CPU`, 0-ULP) contract of the `nemotron_h` and `nemotron_h_moe` GGUF architectures
(NVIDIA Nemotron-3 Nano 30B-A3B, Nemotron-H dense models). Code: `crates/rustmlx/src/nemotron_h.rs`,
`mamba2.rs`, `mamba2/prim.rs`, `gguf/nemotron_h.rs`; spec `crates/reference/src/mamba2.rs`; kernel
`crates/kernels/src/msl/mamba2.metal`. General rules: [FP_CONTRACT.md](FP_CONTRACT.md).

## 1. Architecture

A stack of single-mixer blocks, `x = x + mixer(RMSNorm(x))`, then the final RMSNorm and the LM head.
There is no second norm, no RoPE, no embedding scale. A block's kind comes from the file, by the
reference's rule: recurrent (Mamba2) iff `attention.head_count_kv[i] == 0` and
`feed_forward_length[i] == 0`; attention iff only `feed_forward_length[i] == 0`; else a feed-forward
block, an MoE one when `expert_count > 0` (tag `nemotron_h_moe`), else a dense MLP (tag `nemotron_h`).
Nano 30B-A3B: 52 blocks, 23 Mamba2, 6 attention, 23 MoE. Trailing `nextn_predict_layers` blocks (an MTP
head) are skipped; their tensors are not read and no draft is run.

- **Attention:** grouped-query, no position encoding (NoPE), `head_dim` 128, scale `1/sqrt(128)`,
  no q/k norm, no gate; the K/V cache is the generic one (default store dtype bf16 under f32
  activations, `--kv-dtype f32` for f32).
- **MLP / experts / shared expert:** `down(relu(up(x))^2)`, no gate projection. Squared ReLU is
  `r = max(x, 0)` then `r * r`, two rounded ops.
- **MoE routing** (`route_v3`): `s = sigmoid(logits)` (f32); the top-k of `s + exp_probs_b` selects
  (ascending ids); the weights are `s` at the selected ids, divided by `(sum + 1e-20)` when
  `expert_weights_norm`, times `expert_weights_scale` (2.5). `expert_group_count` must be 1. Optional
  latent projections `ffn_latent_down` / `ffn_latent_up` wrap the routed experts (Super); the shared
  expert reads the block input. Output `combine(w, down(relu2(up(x)))) + shared(x)`.
- **Mamba2 mixer**, all in f32 over contracted ops, input `h = RMSNorm(x)`:
  1. `p = in_proj(h)`, split `[z (H*P) | xBC (C) | dt_raw (H)]`, `C = H*P + 2*G*N`;
  2. causal depthwise conv over `[previous K-1 rows | xBC]` (K taps in order, products and sums rounded
     separately, as the Gated DeltaNet's `causal_conv`), `+ conv_bias`, SiLU;
  3. `x [H, P]`, `B`, `C [G, N]` from the conv output; head `h` reads group `h / (H/G)`;
  4. `dt = softplus(dt_raw + dt_bias)` (threshold 20), `dA = exp(dt * A)`, `A = -exp(A_log)` as stored;
  5. the scan (section 2), then `y += x * D`;
  6. gate first: `y * silu(z)`, then an RMSNorm of each of the `G` groups of `inner/G` channels
     (`eps` = the RMS epsilon), times the group's weight (`[G, inner/G]`), then `out_proj`.

  The state is the conv window `[B, K-1, C]` and the scan state `[B, H, P, N]`, both f32, in the
  cache's linear-state slots (`LinearState`), so checkpoints, rollback and the persisted-slot
  machinery of the hybrid models apply unchanged.

## 2. The scan (`Prim::Mamba2Scan`)

Inputs f32 row-major: `x [B, T, H, P]`, `dt`, `dA [B, T, H]`, `B`, `C [B, T, G, N]`, state
`[B, H, P, N]`; output one new buffer `[state | y]` (the input state is never updated in place).
Per channel `(b, h, p)`, state row `s[0..N]`, per token in order:

    x_dt = x * dt
    s_n  = (s_n * dA) + (B_n * x_dt)        (both products rounded, then the sum; no FMA)
    y    = lane_sum(s, C)

`lane_sum` is the gated delta rule's: lane `l` of 32 owns `n = l, l + 32, ...` and chains
`p_l = fma(s_n, C_n, p_l)` in ascending `n` from +0, then the xor butterfly (offsets 16, 8, 4, 2, 1);
lane 0's value. The kernel runs one simdgroup per channel (4 per threadgroup), the state in
registers for all `T` tokens, `N <= 256`.

The scan is token-sequential, not the chunked SSD of the training kernels. A chunked or one-call
prefill and a token-by-token decode therefore produce the same bits (tested), and a multi-token call
is a chain of the decode step. The chunked algorithm is a faster schedule of a different arithmetic
and is not part of this tier.

## 3. Tests

`tests/nemotron_h/`: `scan.rs` (GPU == CPU == `reference::mamba2` over five shapes including `N = 100`
and `N = 256`; chunked == one call; the reference against an f64 recurrence), `ref_files.rs` (ignored,
`RUSTMLX_NEMOTRON_TINY_DIR`: a tiny random Nemotron-H converted by the GGUF reference's converter,
every block's residual and the logits against a float64 PyTorch reference of the Hugging Face slow
path, max difference below 1e-4; GPU == CPU bit for bit; cached prefill == token by token).
`kernels` pins the parameter layout (`mamba2_params_layout`).

## 4. Not supported

LoRA adapters, residual steering and tapping, `excise`, speculative decoding (`--draft-model`, n-gram
lookup, MTP) and context shift are refused on Nemotron-H with an `Unsupported` error: the Mamba2
layers keep no per-step state snapshots to rewind, and their blocks are not in `model.layers`.

## 5. Measured

Nemotron-3 Nano 30B-A3B Q4_K_M against the reference (perplexity 12 x 512, KLD, chat, speed):
[EVAL.md](EVAL.md#nvidia-nemotron-3-nano-30b-a3b-nemotron_h_moe-llamacpp-master-of-2026-12-19).
Recurrent state: 2.1 MB per Mamba2 layer and sequence (48 MB for Nano's 23 layers, constant in the
context) plus 6 KB of K/V per token (6 attention layers, bf16). The serve prefix cache keeps state
snapshots at its anchor positions as for the other recurrent models (a Mamba2 state cannot be cut back).
