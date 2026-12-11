# rustmlx

A pure-Rust, zero-dependency array framework for Apple silicon (Metal), with **bit-exact** kernels:
every GPU kernel equals a pure-Rust scalar reference, bit for bit. Target: M3 (Apple GPU family 9).

- `crates/metal`: the FFI boundary and the only crate allowed `unsafe`. A private Objective-C runtime module, plus safe RAII wrappers (device, queue, bounds-checked buffers incl. zero-copy, runtime MSL compile, pipelines, encoders)
- `crates/reference`: the spec. `ops` (GPU-semantics f32 primitives), owned transcendentals, fixed-tree reductions
- `crates/kernels`: MSL twins of the reference, a pipeline cache, contract probes, and the `fpcheck` binary
- `crates/policy`: source-level checks for the engineering rules (std only; `cargo test -p policy`)
- `crates/rustmlx`: lazy `Array` graph, `eval`, buffer pool, and the GPU (Metal) and CPU (`reference`) streams

Start with [docs/FP_CONTRACT.md](docs/FP_CONTRACT.md) and [docs/ROADMAP.md](docs/ROADMAP.md).

```rust
use rustmlx::{Array, Device};
let a = Array::from_slice(&data, &[1024, 256], Device::Gpu)?.t(); // non-contiguous view
let b = Array::from_slice(&bias, &[1024], Device::Gpu)?;          // broadcasts
let y = (&a + &b).exp().sum(-1);                                  // lazy graph
let gpu = y.to_vec()?;                                            // eval on the GPU
let cpu = y.on(Device::Cpu) /* ... same graph built on Device::Cpu */;  // identical bits
```

## Engineering rules

Enforced mechanically, not just by convention: `[workspace.lints]` in `Cargo.toml` (compiler + clippy) and
`crates/policy` (source checks clippy can't express: path-only dependencies, `objc_msgSend` confined to one file,
no Metal math-library calls in MSL, reference math only through `ops`).

- **Zero external crates**, including macros. Small local declarative macros are fine.
- **`unsafe` lives only in `crates/metal`** (`unsafe_code = "deny"` everywhere else). Raw `objc_msgSend` is reinterpreted in one
  private module, and no raw object pointer reaches the public API. Every unsafe block has a `// SAFETY:` comment
  (`clippy::undocumented_unsafe_blocks`). Each `Send`/`Sync` impl is justified in the crate-level thread-safety audit.
- **Errors are `Result`** with `metal::Error`. There is no `unwrap`/`expect` in library code (`clippy::unwrap_used`, `expect_used`),
  and shader failures carry the Metal compiler log. Operator sugar (`&a + &b`) panics like std operators do; every op has a `try_*` form.
- **Reference arithmetic goes only through `reference::ops`.** Kernels mirror the same op sequence and are specialised at compile time.
- **Explicit graph:** `eval()` is explicit and devices are explicit (`Device` arguments, `.on(device)`), with no hidden default-device state.
- **Gates:** bit-exact tests for every kernel, leak tests on the eval path, `fpcheck --full` for any FP or compiler-flag change,
  and AddressSanitizer on the host side (`cargo +nightly test` with `RUSTFLAGS=-Zsanitizer=address`).

## Status

Phase 2 in progress. Done: f16/bf16 dtypes and casts (`astype`, `from_bits16`, `to_bits`); `max`/`argmax`/`mean`;
`softmax`, `rms_norm`, `layer_norm`; tiled T2 `matmul` (~2.4–2.7 TFLOP/s f32/bf16 at 2048–4096 on M3 Ultra,
unoptimised; `cargo run --release -p rustmlx --example bench_matmul`); `slice`, `concatenate`, `take_rows`
(embedding gather). Phase-2 exit test: a hand-written 2-layer transformer gives bit-identical f32/bf16 logits
on GPU and CPU (`tests/indexing.rs`); RoPE (`rope`, `rope_tables`): tables from owned f64 trig (identical on every OS),
rotation bit-exact in both layouts. Phase 3: fused attention (`Array::attention`;
GQA, causal + KV-cache offset, sliding window) is bit-identical to the unfused graph; MLX-format 4/8-bit quantisation (`quantize`,
`Array::dequantize`, `quantized_matmul`), fused == unfused. Errors: every fallible op has a `try_` form returning `Result` (the short forms and operators panic, as documented under `# Panics`); shapes whose storage would exceed the device's largest buffer are rejected when built (`device_info()` reports the limit, physical memory, and the idle buffer-pool cap: `min(4 GiB, RAM / 16)` unless set with `alloc::set_max_cached_bytes`); allocation failures and missing or malformed files are `Err`. `rustmlx::verify_fp_contract()` measures the contract's hardware assumptions on the current GPU and OS in about a second and returns `Err(Unsupported)` naming any failed check. Call it on machines without a committed baseline. Phase 4.1: strict JSON (`rustmlx::json`) and safetensors (`rustmlx::safetensors`): files with an 8-byte-aligned data section are mapped zero-copy; MLX's unpadded headers get one aligned copy. Phase 4.2: byte-level BPE tokenizer (`rustmlx::tokenizer`) reading `tokenizer.json`, identical to Hugging Face `tokenizers` on fuzz corpora for Qwen-, Llama-3- and GPT-2-style configurations; unsupported configurations are refused. Phase 4.3: `rustmlx::nn` (Linear dense/quantised, RMSNorm, attention with KV cache, MLP) and `LlamaModel` (Llama, Qwen2, Qwen3) loaded from a Hugging Face/MLX model directory; `examples/generate.rs` runs greedy chat generation (a 4-bit Qwen3-VL-4B answers correctly; GPU and CPU logits bit-identical). Decode (`examples/bench_decode.rs`, idle M3 Ultra): 50 tok/s at short context, 43 tok/s at 2k and 30 tok/s at 8k. It uses a bit-identical matrix-vector quantised kernel, three-stage decode attention, an in-place KV cache, fused SwiGLU and stacked projections. Autodiff (`rustmlx::grad`: vjp, grad, value_and_grad) and optimizers (`rustmlx::optim`: SGD, AdamW) give deterministic training: a small decoder trained 50 AdamW steps ends with bit-identical parameters on GPU and CPU and across runs. `eval` fuses elementwise regions into generated kernels (bit-identical to unfused evaluation), which cuts a training step's GPU time by 44%. Sampling (`rustmlx::random`): explicit Philox-4x32-10 keys, Gumbel-max `categorical`, temperature/top-k/top-p `sample`, and `generate_sampled` (`examples/generate.rs --temperature T --top-k K --top-p P --seed N`): the same seed gives the same tokens on GPU and CPU and on every run. LoRA/QLoRA (`rustmlx::lora`, docs/LORA.md): adapters on frozen dense, MLX-quantised or GGUF layers, trained with AdamW; losses and adapter bits identical on GPU and CPU; PEFT-compatible save/load (`examples/lora_train.rs`, `generate --adapter`). See docs/PLAN_NEXT.md for what is next. Phase 1 complete. The f32 `Array` supports broadcasting binary ops, `exp`, `sum(axis)`,
transpose, broadcast and reshape views, and zero-copy host input. Its single-command-buffer `eval`
matches the CPU stream bit for bit.

```
make check          # clippy (all rules denied) + policy + full test suite; the pre-commit hook (`make hooks`)
make all            # + fpcheck --full, 2^32 sweeps, AddressSanitizer, leaks: run after macOS/Xcode updates
cargo run --release -p metal --example vadd             # week-1 smoke test
cargo run --release -p rustmlx --example phase1         # array runtime smoke test
cargo run --release -p kernels --bin fpcheck -- --full  # FP contract check
cargo test --release && cargo test --release -- --ignored
```
