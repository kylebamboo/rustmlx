#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! CLI flag combinations that would be silently ignored are refused before any model loads:
//! `generate --mtp` with `--adapter` / `--draft-model`, LoRA-only training flags with `--ia3` (and
//! `--feedforward-modules` without it), `dpo-train --init-adapter` with adapter-creation flags, and
//! `serve --control-vector-layer-range` without a control vector. The model paths do not exist, so an accepted combination fails later with a
//! different (load) error.

use std::process::Command;

const MISSING: &str = "/nonexistent/rustmlx-cli-refusals/model.gguf";

/// `(success, stderr)` of `rustmlx <args>`.
fn run(args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustmlx")).args(args).output().unwrap();
    (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn assert_refused(args: &[&str], needle: &str) {
    let (ok, err) = run(args);
    assert!(!ok && err.contains(needle), "{args:?}: expected a refusal containing {needle:?}, got: {err}");
}

fn assert_not_refused(args: &[&str], needle: &str) {
    let (ok, err) = run(args);
    assert!(!ok, "{args:?} unexpectedly succeeded");
    assert!(!err.contains(needle), "{args:?}: unexpected refusal: {err}");
}

#[test]
fn generate_refuses_mtp_with_adapter_or_draft_model() {
    let adapter = "--mtp cannot be combined with --adapter";
    let draft = "--mtp cannot be combined with --draft-model";
    assert_refused(&["generate", "--adapter", "/nonexistent/ad", "--mtp=2", MISSING, "hi"], adapter);
    assert_refused(&["generate", "--mtp", "--adapter", "/nonexistent/ad", MISSING, "hi"], adapter);
    assert_refused(&["generate", "--mtp=1", "--draft-model", "/nonexistent/d.gguf", MISSING, "hi"], draft);
    // `--no-mtp` / `--mtp=0` with an adapter or draft model stays valid
    assert_not_refused(&["generate", "--no-mtp", "--adapter", "/nonexistent/ad", MISSING, "hi"], "--mtp cannot");
    assert_not_refused(&["generate", "--mtp=0", "--draft-model", "/nonexistent/d.gguf", MISSING, "hi"], "--mtp cannot");
}

#[test]
fn generate_mtp_takes_a_space_separated_depth() {
    // `--mtp K` consumes a 0..=3 depth instead of reading it as the model path
    assert_refused(&["generate", "--mtp", "2", "--adapter", "/nonexistent/ad", MISSING, "hi"], "--mtp cannot be combined with --adapter");
    let (ok, err) = run(&["generate", "--mtp", "0", "--adapter", "/nonexistent/ad", MISSING, "hi"]);
    assert!(!ok && err.contains(MISSING) && !err.contains("usage:"), "--mtp 0: expected a load error for the model path, got: {err}");
    // a bare `--mtp` still leaves a following model path alone; depths beyond 3 are refused
    let (ok, err) = run(&["generate", "--mtp", MISSING, "hi"]);
    assert!(!ok && err.contains(MISSING) && !err.contains("usage:"), "bare --mtp: {err}");
    assert_refused(&["generate", "--mtp=7", MISSING, "hi"], "expected 0, 1, 2, or 3");
}

#[test]
fn training_clis_refuse_flags_that_do_not_apply_to_the_adapter_kind() {
    for cmd in ["lora-train", "dpo-train"] {
        for (flag, val) in [
            ("--rank", Some("4")),
            ("--alpha", Some("8")),
            ("--rslora", None),
            ("--dropout", Some("0.1")),
            ("--seed", Some("7")),
            ("--rank-pattern", Some("q_proj:4")),
            ("--alpha-pattern", Some("q_proj:8")),
            ("--loraplus-lr-ratio", Some("16")),
        ] {
            let mut args = vec![cmd, "--ia3", flag];
            args.extend(val);
            args.extend(["--out", "/nonexistent/out", MISSING]);
            assert_refused(&args, &format!("{flag} configure LoRA adapters only and do not apply with --ia3"));
        }
        assert_refused(
            &[cmd, "--ia3", "--rank", "4", "--rslora", "--out", "/nonexistent/out", MISSING],
            "--rank, --rslora configure LoRA adapters only",
        );
        assert_refused(
            &[cmd, "--feedforward-modules", "down_proj", "--out", "/nonexistent/out", MISSING],
            "--feedforward-modules configures IA3 adapters only",
        );
        // the applicable combinations pass the check (and then fail to load the missing model)
        assert_not_refused(&[cmd, "--ia3", "--feedforward-modules", "down_proj", "--out", "/nonexistent/out", MISSING], "only");
        assert_not_refused(&[cmd, "--rank", "4", "--rslora", "--out", "/nonexistent/out", MISSING], "only");
    }
}

/// `dpo-train --init-adapter` with an adapter-creation flag gets the specific `--init-adapter`
/// refusal before any `--ia3` flag check (and before the model loads).
#[test]
fn dpo_train_init_adapter_refusal_wins_over_the_ia3_flag_checks() {
    let init = "--init-adapter loads an existing adapter and cannot be combined";
    let base = ["dpo-train", "--init-adapter", "/nonexistent/ad", "--out", "/nonexistent/out"];
    for extra in [&["--feedforward-modules", "down_proj"][..], &["--ia3", "--rank", "4"], &["--rank", "4"]] {
        let mut args = base.to_vec();
        args.extend(extra);
        args.push(MISSING);
        assert_refused(&args, init);
    }
}

#[test]
fn serve_refuses_control_vector_layer_range_without_a_control_vector() {
    let msg = "--control-vector-layer-range needs --control-vector";
    assert_refused(&["serve", "-m", MISSING, "--port", "0", "--control-vector-layer-range", "0", "1"], msg);
    assert_not_refused(
        &["serve", "-m", MISSING, "--port", "0", "--control-vector", "/nonexistent/cv.gguf", "--control-vector-layer-range", "0", "1"],
        msg,
    );
}
