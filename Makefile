# Local enforcement of the engineering rules and the FP contract. Zero dependencies:
# only cargo/rustup and the macOS `leaks` tool.

CLIPPY_DENY := -D warnings -D clippy::undocumented_unsafe_blocks -D clippy::unwrap_used -D clippy::expect_used
ASAN_DIR    := target/asan

.PHONY: check lint test mutants test-debug test-debug-full fpcheck fpcheck-full exhaustive test-real asan leaks hooks all

## check: lint + full release test suite + targeted debug/overflow check (~3 min; what pre-commit runs)
check: lint test test-debug

## lint: clippy with every rule denied + source policy checks (no GPU needed); also prunes the macOS GPU shader cache
lint:
	cargo clippy --workspace --all-targets --all-features -- $(CLIPPY_DENY)
	cargo test -q -p policy
	cargo run -q -p policy --bin gpu_cache

## test: all tests incl. bit-exact GPU-vs-reference across parallel workers (needs Apple silicon)
test:
	cargo run --release -q -p policy --bin run_tests -- --workspace --release --lib --tests
	cargo test --workspace --release --doc -q

## mutants: print the quantised matmul merge-step kill matrix (docs/MUTATION.md; also part of `test`)
mutants:
	cargo test --release -q -p rustmlx --test qmm_mutants -- --nocapture

## test-debug: debug assertions + integer overflow checks + profile-independence check on core crates & contracts
test-debug:
	cargo run --release -q -p policy --bin run_tests -- --lib --tests -p metal -p kernels -p reference
	cargo run --release -q -p policy --bin run_tests -- -p rustmlx --test invariants_regressions --test array --test matmul --test rope --test quant

## test-debug-full: entire workspace in default test profile (both profiles already run opt-level = 3)
test-debug-full:
	cargo test --workspace -q

## fpcheck: fast FP-contract check; fpcheck-full also writes docs/fp-baselines/
fpcheck:
	cargo run --release -q -p kernels --bin fpcheck
fpcheck-full:
	cargo run --release -q -p kernels --bin fpcheck -- --full

## exhaustive: 2^32 FP sweeps (~10 s on M3 Ultra)
exhaustive:
	cargo test --release -q -p kernels --test fp_exhaustive -- --ignored

## test-real: opt-in local real-checkpoint integration tests (`RUSTMLX_*` env vars)
test-real:
	cargo test --workspace --release -q -- --ignored

## asan: AddressSanitizer over the host-side code (needs a nightly toolchain)
asan:
	RUSTFLAGS="-Zsanitizer=address" CARGO_TARGET_DIR=$(ASAN_DIR) \
	  cargo +nightly test -q --target aarch64-apple-darwin -p metal -p rustmlx -p reference

## leaks: macOS `leaks` over the example binaries
leaks:
	cargo build --release -q -p metal --example vadd
	cargo build --release -q -p rustmlx --example phase1
	leaks --atExit -- ./target/release/examples/vadd 100 | grep "leaks for"
	leaks --atExit -- ./target/release/examples/phase1 200 | grep "leaks for"

## hooks: run `make check` before every commit (undo: git config --unset core.hooksPath)
hooks:
	git config core.hooksPath scripts/hooks

## all: everything, e.g. after a macOS/Xcode update
all: check test-debug-full fpcheck-full exhaustive asan leaks
