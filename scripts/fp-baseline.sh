#!/usr/bin/env bash
# Collect FP-contract evidence on a (possibly rented) Apple-silicon Mac.
#
#   git clone https://github.com/theofficejackpot/rustmlx.git && cd rustmlx
#   scripts/fp-baseline.sh            # fpcheck --full (~10 s after the build)
#   scripts/fp-baseline.sh --tests    # also the GPU == CPU test suite (a few minutes)
#
# Writes docs/fp-baselines/<gpu>__macos-<version>-<build>.txt and packs it (plus the test
# log, if run) into fp-baseline-<host chip>.tar.gz for download. Commit the .txt file.
# Exits non-zero if the contract does not hold on this machine: then the kernels must
# emulate the reference there (the contract is never forked per chip).
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "fp-baseline: needs macOS on Apple silicon (got $(uname -s) $(uname -m))" >&2
    exit 2
fi
if ! command -v cargo >/dev/null; then
    echo "fp-baseline: installing a Rust toolchain (rustup, minimal profile)"
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    # shellcheck disable=SC1091
    source "$HOME/.cargo/env"
fi

status=0
echo "== fpcheck --full"
cargo run --release -q -p kernels --bin fpcheck -- --full || status=$?

logs=()
if [[ "${1:-}" == "--tests" ]]; then
    echo "== GPU == CPU test suite"
    cargo test --workspace --release -q 2>&1 | tee fp-baseline-tests.log || status=1
    logs+=(fp-baseline-tests.log)
fi

chip=$(sysctl -n machdep.cpu.brand_string | tr -c 'A-Za-z0-9.\n' '-')
baseline=$(ls -t docs/fp-baselines/*.txt | grep -v '\.fast\.txt$' | head -1)
tar czf "fp-baseline-${chip}.tar.gz" "$baseline" "${logs[@]}"
echo "== baseline: $baseline  (packed: fp-baseline-${chip}.tar.gz)"
if [[ $status -ne 0 ]]; then
    echo "== CONTRACT DOES NOT HOLD on this machine: keep the baseline; the kernels need emulation here" >&2
fi
exit $status
