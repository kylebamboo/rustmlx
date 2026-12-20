# Muse Glimmer decode fusions (Fast tier), December 2026

Measured on the M3 Ultra with `Muse-Glimmer-1.5-30B-INT4-Q4_K` (see [PERFORMANCE.md](PERFORMANCE.md) and
[QUANT_LAYOUT.md](QUANT_LAYOUT.md) for the profile and the matvec layout).

## Fused residual norm pairs

Muse Glimmer's 4-norm sandwich runs `x' = x + norm_post(yo)` then `h = norm_pre(x')` twice per layer (after
attention, after the FFN, the second joined to the next layer's input norm). In the Fast tier a decode row
(at most 16 rows, GPU, no steering or tap) takes one dispatch for each pair, `Prim::FastNormAddNorm`
(`msl/fast/norm_t1.metal`): one 1024-thread group per row, both sums of squares by simd-sum, `R` to the
activation dtype after every step as the separate ops do, f32 norm weights on narrower rows as
`RmsNorm::forward` runs them. Its sums use a 1024-thread tree, not the exact tier's 256-thread one, so
values can differ from the separate ops in the last place (f32) or after a rounding (half types); the Exact
tier, the CPU and prefill are unchanged. Paired A/B on the idle machine (same binary, fusion off / on, three
runs each, median GPU time per token): 64 context 33.3 -> 31.3 ms (28.7 -> 30.5 tok/s), 8k 36.6 -> 34.1 ms.
The matvec epilogue itself cannot hold a norm (a row's sum of squares spans every output of the matvec), so
the pair is its own dispatch, one fewer barrier and launch per norm.

Numerics of the pair fusion (real Muse, 300 teacher-forced decode steps, fusion off against on, `examples/decode_logits`):
top-1 299/300, mean KL 8.3e-6, max 2.4e-4: round-off of the 1024-thread against the 256-thread tree, comparable to the
Q4_K kernel's 1.4e-5. The exact tier keeps its 256-thread tree and is untouched. Only Muse Glimmer uses
`FastNormAddNorm` there and in Gemma 4 (below); GLM and the other architectures keep their separate norms.

### Gemma 4

Gemma 4's layer has the same first pair: `u = x + post_attention_norm(yo)`, then the dense branch's pre-FFN norm of `u`
(`ffn_norm`; the MoE router and the expert branch read `u` too, which the pair also returns). `gemma4::forward_hidden_tapped`
takes that pair through the same builder (`muse::norm_pair`: Fast tier, GPU, at most 16 rows), so a decode token has 30
fewer dispatches and barriers (878 -> 848, 576 -> 544). The closing pair does not fit: Gemma multiplies the layer
output by `layer_output_scale` (rounded through f32) between the residual add and the next layer's input norm, and the
MoE branch adds `post_ffw_norm_1` and `post_ffw_norm_2` outputs before `post_ffw_norm`. Measured on the M3 Ultra (26B-A4B Q4_0,
bench_matrix, 192 steps, 3 runs each, fusion off / on): 98.3 -> 100.2 tok/s at 64, 93.5 -> 92.5 at 8k (GPU 9.73 -> 9.89 ms: noise),
80.4 -> 81.5 at 32k; paired `bench_decode` runs: GPU 9.19 -> 9.00 ms at 64 and 10.1 -> 9.7 ms at 8k, 0 to 2 % per token, within the run-to-run noise of this shared machine.
The kernel against the separate ops on Gemma-shaped rows: within 3 ulp (bf16, f16), 8 ulp (f32), pinned by `tests/gemma4/fusion.rs`; `decode_logits` with `DL_NOFUSE=1` (`force_no_fast_fusion`) reproduces the unfused run. Numerics: 300 teacher-forced decode steps (`decode_logits`) are as far from the unfused Fast tier (top-1 284/300, mean KL
4.4e-2) as the Exact tier is from it (281/300, 5.5e-2), and closer to the Exact tier (286/300, 2.4e-2); teacher-forced Gemma 4 decode on
generic text is that sensitive to any last-place change. Prefill chunks of more than 16 rows are untouched (a tail chunk or a short prompt of at most 16 rows does take the fused kernel), and the 512-token chunks of `eval_ppl` are more than 16 rows, so that perplexity is unchanged.

## Attention gate fold

The attention gate folds into the decode reduce the same way: `Prim::FastFlashDecodeGated` (`Array::try_fast_flash_decode_gated`)
multiplies the reduced row by `R(sigmoid(gate))` in the split-K reduce, replacing the sigmoid/cast/multiply node. It is built
only for one query row, GPU, dense K/V and head sizes 64/128/256/512; every other input (several rows, other head sizes, the CPU)
composes the unfused ops, and a test checks that the gate is applied on both paths. Paired A/B (3 runs each): 31.36 -> 31.05 ms at 64 context, 34.1 -> 33.8 ms at 8k (30.8 -> 31.0 tok/s); 686 dispatches per token
against 741. The gate's `exp` is `precise::exp`: with the fast-math `exp` two decode steps of the 300-step check moved by KL 3e-2
(mean 3.1e-4); with it fold off against on gives top-1 300/300, mean KL 7.4e-6, max 3.2e-4. Final idle numbers (six runs
each, median GPU time per token): 31.1 ms at 64 context (31.0 tok/s), 33.7 ms at 8k (28.7 tok/s); 28.3 ms of it Q4_K
matvecs. Moving the K/V cache writes (0.56 ms) or the q/k norm + RoPE nodes (0.88 ms) off the critical path was
estimated at 0.3 ms and not done. GLM-4.7-Flash (MoE, other norms) decodes the same before and after the layout
(51.3 tok/s, 17.8 ms GPU, three runs each).

## Capabilities are decided when the op is built

Both fused ops are created only when the encoder can run them: the norm pair needs a pipeline of 1024-thread groups
(and at most 16 rows), the gated decode needs hardware `simdgroup_matrix` (Apple7 and later) and head-strided K/V. A
device or call without them gets the separate ops from the same builders (`Array::try_fast_norm_add_norm`,
`Array::try_fast_flash_decode_gated`), so a forward never fails at encode time; `tests/fast_fusion_caps.rs` simulates
a device without the capabilities (`force_no_fast_fusion`) and checks that the norms and the gate are still applied.

