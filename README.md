# rustmlx

A pure-Rust, zero-dependency array framework for Apple silicon (Metal), with **bit-exact** kernels:
every GPU kernel equals a pure-Rust scalar reference, bit for bit. Target: M3 (Apple GPU family 9).

- `crates/objc-sys`: Objective-C runtime FFI (`objc_msgSend` signature casts, retain/release, autorelease pools, NSString)
- `crates/metal`: RAII Metal wrappers (device, queue, buffers incl. zero-copy, runtime MSL compile, pipelines, encoders)
- `crates/reference`: the spec. `ops` (GPU-semantics f32 primitives), owned transcendentals, fixed-tree reductions
- `crates/kernels`: MSL twins of the reference, a pipeline cache, contract probes, and the `fpcheck` binary

Start with [docs/FP_CONTRACT.md](docs/FP_CONTRACT.md).

```
cargo run --release -p metal --example vadd             # week-1 smoke test
cargo run --release -p kernels --bin fpcheck -- --full  # FP contract check
cargo test --release && cargo test --release -- --ignored
```
