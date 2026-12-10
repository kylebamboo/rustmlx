# rustmlx

A pure-Rust, zero-dependency array framework for Apple silicon (Metal), with **bit-exact** kernels:
every GPU kernel equals a pure-Rust scalar reference, bit for bit. Target: M3 (Apple GPU family 9).

- `crates/objc-sys`: Objective-C runtime FFI (`objc_msgSend` signature casts, retain/release, autorelease pools, NSString)
- `crates/metal`: RAII Metal wrappers (device, queue, buffers incl. zero-copy, runtime MSL compile, pipelines, encoders)
- `crates/reference`: the spec. `ops` (GPU-semantics f32 primitives), owned transcendentals, fixed-tree reductions
- `crates/kernels`: MSL twins of the reference, a pipeline cache, contract probes, and the `fpcheck` binary
- `crates/rustmlx`: lazy `Array` graph, `eval`, buffer pool, and the GPU (Metal) and CPU (`reference`) streams

Start with [docs/FP_CONTRACT.md](docs/FP_CONTRACT.md).

```rust
use rustmlx::{Array, Device, with_device};
let a = Array::from_slice(&data, &[1024, 256]).t();          // non-contiguous view
let b = Array::from_slice(&bias, &[1024]);                     // broadcasts
let y = (&a + &b).exp().sum(-1);                               // lazy graph
let gpu = y.to_vec()?;                                         // eval on the GPU
let cpu = with_device(Device::Cpu, || /* same graph */ ...);  // identical bits
```

Status: Phase 1 complete. The f32 `Array` supports broadcasting binary ops, `exp`, `sum(axis)`,
transpose, broadcast and reshape views, and zero-copy host input. Its single-command-buffer `eval`
matches the CPU stream bit for bit.
Known Phase-1 limits: f32 only; `eval` keeps the evaluated graph's intermediates alive until it returns.

```
cargo run --release -p metal --example vadd             # week-1 smoke test
cargo run --release -p rustmlx --example phase1         # array runtime smoke test
cargo run --release -p kernels --bin fpcheck -- --full  # FP contract check
cargo test --release && cargo test --release -- --ignored
```
