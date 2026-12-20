# Releasing

Checklist for cutting a rustmlx release. Nothing here is automated: there is no CI (hosted macOS runners have no
Metal), so the gate is a local run on Apple silicon. Never push a tag you have not built and tested from a fresh clone.

## Version rule

Pre-1.0 semver. Patch (`0.4.x`): fixes only. Minor (`0.x.0`): new features, and any change to a flag, a default,
a file format or the Rust API; list breaking changes under "Breaking changes" in [CHANGELOG.md](../CHANGELOG.md).
The C ABI (`crates/capi/include/rustmlx.h`) only gains symbols within a minor line.

The version lives in several places; bump them in one commit (`release: vX.Y.Z`):

- `Cargo.toml` (`[workspace.package] version`) and the `version = "..."` of the path dependencies in
  `crates/{capi,kernels,rustmlx}/Cargo.toml`
- `Cargo.lock` (`cargo update --workspace` or a build rewrites it; commit it)
- nothing else: the C ABI `rx_version`, its tests and the `rustmlx_version` field of `/api/version` read
  `CARGO_PKG_VERSION` (the `version` field is a fixed Ollama-compatible string)
- not `rust-version`: it is a feature-driven floor (1.88, let-chains) and moves only when the code starts using a newer
  Rust feature; the tested toolchain is stated in the docs, not in the manifest

Find any leftover with `git grep -n 'OLD.VERSION' -- ':!docs/fp-baselines'`. `OLLAMA_COMPAT_VERSION` (`0.3.1`) in
`crates/rustmlx/src/serve/ollama.rs` is the Ollama version the shim reports and is intentionally not bumped; ignore it
in that grep.

## Must be green

1. `make check` on the release commit (lint with clippy `-D warnings`, policy tests including size caps and the
   GPU shader-cache pruner, the full release suite, the debug/overflow subset; about 4 minutes on an M3 Ultra).
   Run it twice on a quiet machine. Known timing-sensitive tests: `encoder_server_bounds_connections`, and once
   `moe_expert_lora_training_dropout_peft_and_gguf_bit_exact` (GPU != CPU under heavy load). A single failure that
   passes on rerun is noted in the release notes, never skipped with `--no-verify`.
2. `make fpcheck` (after any macOS or Xcode update use `make fpcheck-full`) with zero mismatches.
3. `make test-real` (`cargo test --workspace --release -q -- --ignored`): optional, needs the model files named by the
   `RUSTMLX_*` variables in the tests (for example `RUSTMLX_QWEN4_GGUF`, `RUSTMLX_QWEN_MMPROJ`,
   `RUSTMLX_GEMMA_MMPROJ`, `RUSTMLX_SMALL4_GGUF`; see `git grep -h 'RUSTMLX_' crates/*/tests`). Run the ones for the
   models the notes claim. Files over 10 GB: take the memory lock first if other agents share the machine.
4. A fresh-clone check: `git clone` the release commit into an empty directory, follow "Try it in 5 minutes" in the
   [README](../README.md) verbatim (build, `generate`, `serve` plus a curl chat completion, streaming, a tool call),
   and confirm every relative link in README.md and docs resolves.
5. README, CLI_REFERENCE.md and SERVE_REFERENCE.md agree with `rustmlx <cmd> --help` for any flag that changed.
6. Toolchain: rustmlx tracks the latest stable Rust (tested on 1.100.1 for this release). Install it next to the default
   (`rustup toolchain install 1.100.1`), run `make check` and the README build with `RUSTUP_TOOLCHAIN=1.100.1` and your own
   `CARGO_TARGET_DIR`, and fix new lints so the code still builds on the session's older toolchain. `rust-version` in
   `Cargo.toml` is only the floor (1.88, let-chains); the bump commit leaves it alone, and the tested version goes in the
   release notes.
7. Privacy scan of the tree (each command must print nothing, or only items you accept):

   ```sh
   git grep -nIE 'hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}'        # tokens
   git grep -nIE '/(Users|home)/[A-Za-z0-9._-]+/'                                                         # home paths
   git grep -nIE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' | grep -v 'noreply'                     # e-mail addresses
   ```

   Also read `docs/FIXTURES.md` for third-party items.

## Cut the release

```sh
git switch main && git pull --ff-only          # main must contain everything on origin/main
# bump the version (see above), update CHANGELOG.md: rename [Unreleased] to [X.Y.Z] - DATE
make check
git commit -am "release: vX.Y.Z"
git tag -a vX.Y.Z -m "rustmlx X.Y.Z"           # annotated; tag only the commit that passed make check
git push origin main && git push origin vX.Y.Z # the only step that publishes
```

Release notes: copy the matching section of CHANGELOG.md into the GitHub release (`gh release create vX.Y.Z
--notes-file ...`); add the Verification section and the Known issues.

## Rollback

- Before the push: `git tag -d vX.Y.Z` and `git reset --hard HEAD~1` (or amend the release commit).
- After the push: do not rewrite `main` or move a published tag. Fix forward with `X.Y.(Z+1)` and say in
  the notes which version is bad. A bad GitHub release can be edited or marked pre-release with `gh release edit`.
- Delete a mistaken tag on the remote only if nobody can have fetched it (minutes, not days):
  `git push origin :refs/tags/vX.Y.Z`.
