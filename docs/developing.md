# Developing rustmlx

## Crates

- `crates/metal`: the Metal FFI boundary (one of only two FFI crates allowed `unsafe`, alongside
  `crates/capi`). It has a private Objective-C runtime module, plus safe RAII wrappers: device, queue,
  bounds-checked buffers (zero-copy included), runtime MSL compilation, pipelines, encoders, and sysctl
  queries.
- `crates/reference`: the spec. `ops` (GPU-semantics f32 primitives), owned transcendentals, fixed-tree
  reductions, quantisation formats, random numbers, sorting.
- `crates/kernels`: MSL twins of the reference, a pipeline cache, contract probes, and the `fpcheck`
  binary.
- `crates/policy`: source-level checks for the engineering rules (std only; `cargo test -p policy`).
  It also keeps the macOS GPU shader archive cache bounded (`gpu_cache`): every process that opens a
  Metal device makes macOS leave a ~7 MB `gpuarchiver-<hex>` folder under
  `$(getconf DARWIN_USER_CACHE_DIR)com.apple.gpuarchiver` and nothing removes them (test runs filled it to
  171 GB). `make lint` runs it as an explicit step (`cargo run -p policy --bin gpu_cache`; plain
  `cargo test -p policy` never deletes anything). Above a soft limit (20 GB; `RUSTMLX_GPU_CACHE_LIMIT_GB`
  overrides) it deletes `gpuarchiver-*` folders with no write anywhere in their tree in the last 60
  minutes, oldest first, down to half the limit, and fails only if a fresh measurement is still above twice
  the limit (entries it never deletes count toward the size; if they alone exceed half the soft limit it only aims
  for the hard limit). Folders it must leave alone (recent, unreadable or oversized trees) are counted in the failure message. Only real directories that are direct children of the cache folder are removed. Sizes are
  estimated (about 1.5 s scan, evenly sampled, scaled by folder count) and re-measured at checkpoints.
  `RUSTMLX_GPU_CACHE_DIR` points it at another folder, which must be named `com.apple.gpuarchiver` or be
  allowed with `RUSTMLX_GPU_CACHE_PRUNE=1` (never `/`, `$HOME` or anything shallower than 3 components).
  It passes silently off macOS.
- `crates/rustmlx`: the lazy `Array` graph, `eval` (with fusion and a plan cache), the buffer pool, the
  GPU (Metal) and CPU (`reference`) streams, autodiff, optimizers, `nn`/`LlamaModel`, `bert`/`BertModel`,
  `moe`, `lora`, GGUF and safetensors I/O, and the BPE / SPM-BPE / WordPiece tokenizers.
- `crates/capi`: zero-dependency C11 ABI (`librustmlx_capi` `cdylib`/`staticlib`, `include/rustmlx.h`)
  and Python `ctypes` wrapper (`crates/capi/python/rustmlx`); see [capi.md](capi.md).

```rust
use rustmlx::{Array, Device};
let a = Array::from_slice(&data, &[1024, 256], Device::Gpu)?.t(); // non-contiguous view
let b = Array::from_slice(&bias, &[1024], Device::Gpu)?;          // broadcasts
let y = (&a + &b).exp().sum(-1);                                  // lazy graph
let gpu = y.to_vec()?;                                            // eval on the GPU
// the same graph built on Device::Cpu gives identical bits
```

## Engineering rules

These are enforced mechanically, not just by convention: `[workspace.lints]` in `Cargo.toml`
(compiler and clippy) and `crates/policy`, which covers source checks clippy can't express:
path-only dependencies, `objc_msgSend` confined to one file, no Metal math-library calls in MSL,
and reference math only through `ops`.

- **Zero external crates**, including macros. Small local declarative macros are fine.
- **`unsafe` lives only at the two FFI boundaries (`crates/metal` and `crates/capi`)** (`unsafe_code = "deny"`
  everywhere else, enforced by `crates/policy`). Raw `objc_msgSend` is reinterpreted in one private module of
  `crates/metal`, and `crates/capi` exposes only generation-safe `u64` handles (never raw Rust pointers),
  catching panics at every `extern "C"` entry point. Every unsafe block has a `// SAFETY:` comment
  (`clippy::undocumented_unsafe_blocks`). Each `Send`/`Sync` impl is justified in the crate-level
  thread-safety audit.
- **Errors are `Result`**, with no `unwrap`/`expect` in library code (`clippy::unwrap_used`, `expect_used`).
  Shader failures carry the Metal compiler log. Operator sugar (`&a + &b`) panics like std operators do;
  every op has a `try_*` form.
- **Reference arithmetic goes only through `reference::ops`.** Kernels mirror the same op sequence.
- **Explicit graph and devices:** `eval()` is explicit and devices are explicit, with no hidden
  default-device state.
- **Gates:**
  - bit-exact tests for every kernel, with a mutation check showing each test catches a non-equivalent
    change (for the quantised matmul family's merge step, a kill matrix: [MUTATION.md](MUTATION.md));
  - leak tests on the eval path;
  - `fpcheck --full` for any FP or compiler-flag change;
  - AddressSanitizer on the host side.
- **New semantics go into [FP_CONTRACT.md](FP_CONTRACT.md) (the index, or the `docs/fp-contract/` / `docs/FP_CONTRACT_*.md` area file it links to) before code.**
- **Deterministic kernel selection.** Which kernel or fusion runs is a pure function of the graph,
  its shapes and the source: a reviewed static rule (e.g. "matrix-vector when M <= 4"), with a comment
  citing the measurement and chip. No runtime or per-device autotuning, startup benchmarks or on-disk
  tuning caches. A test locks each rule (the fused form is chosen exactly where the rule says, with
  bit-identical outputs); a chip needing a different threshold gets an explicit, reviewed change.

## Checks

```
make check          # clippy (all rules denied) + policy + full release test suite + targeted debug
                    # tests (`make test-debug`); the pre-commit hook (`make hooks`)
make mutants        # print the quantised matmul merge-step kill matrix (docs/MUTATION.md)
make all            # + whole workspace in the test profile (`make test-debug-full`), fpcheck --full,
                    # 2^32 sweeps, AddressSanitizer, leaks: run after macOS/Xcode updates
cargo run --release -p kernels --bin fpcheck -- --full   # FP contract check on this machine
cargo test --release -- --ignored                        # real-model tests (set the env vars they name)
```

`make test-debug` (the `metal`, `kernels` and `reference` crates plus five core `rustmlx` test
files, with debug assertions and overflow checks) and `make test-debug-full` (`cargo test
--workspace`) exist because the reference must give the same bits in every build profile. Release alone hid an LLVM fold that dropped the NaN
canonicalisation after `sqrt` (see `reference::ops::sqrt`) and a shift overflow in GGUF dequantisation.

Real-model tests are `#[ignore]` and read model paths from environment variables
(`RUSTMLX_MODEL_DIR`, `RUSTMLX_GGUF`, `RUSTMLX_MOE_DIR`, ...). Dev-only Python oracles (`scripts/`)
run in throwaway virtual environments and are never dependencies.

## Benchmarks

`examples/bench_decode.rs` (`--trace` lists one token's dispatches in order), `bench_prefill.rs`
(`--profile` for GPU time per kernel class, `--trace` for the costliest dispatches by shape),
`bench_gguf.rs`, `bench_gguf_mm.rs` (prefill-shaped fused GGUF and dense GEMMs: GPU time and TFLOP/s per weight shape), `bench_moe_mm.rs` (bucketed MoE prefill GEMM), `bench_gdr.rs` (the Gated DeltaNet scan), `bench_matmul.rs`, `bench_matvec.rs` (decode-shaped dense matmuls), `device_info.rs` (GPU limits and the buffer-pool cap), and
`qmm_quality.rs` (accuracy of the quantised matmul definition against f64 on real MLX layers).
