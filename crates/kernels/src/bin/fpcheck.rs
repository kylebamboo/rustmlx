#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
//! Versioned FP-contract check. Run on every macOS/Xcode update and on every new chip
//! BEFORE trusting the rest of the suite:
//!
//!   cargo run --release -p kernels --bin fpcheck            # fast (~1 s)
//!   cargo run --release -p kernels --bin fpcheck -- --full  # + exhaustive 2^32 sweeps (~10 s)
//!
//! Writes docs/fp-baselines/<gpu>__macos-<version>-<build>.txt and exits non-zero if any
//! measured behaviour diverges from `reference::ops` / docs/FP_CONTRACT.md.

#![deny(unsafe_code)]

use kernels::{Context, probe};
use std::fmt::Write as _;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("fpcheck: {e}");
            ExitCode::from(2)
        }
    }
}

fn run() -> kernels::metal::Result<ExitCode> {
    let mut full = false;
    let mut out_dir: Option<std::path::PathBuf> = None;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        if a == "-h" || a == "--help" {
            println!("usage: fpcheck [--full] [--out-dir <DIR>]");
            return Ok(ExitCode::SUCCESS);
        } else if a == "--full" {
            full = true;
        } else if a == "--out-dir" {
            let Some(d) = it.next() else {
                eprintln!("fpcheck: --out-dir needs a directory path");
                return Ok(ExitCode::from(2));
            };
            out_dir = Some(std::path::PathBuf::from(d));
        } else if let Some(d) = a.strip_prefix("--out-dir=") {
            out_dir = Some(std::path::PathBuf::from(d));
        } else {
            eprintln!("fpcheck: unknown option {a:?} (usage: fpcheck [--full] [--out-dir <DIR>])");
            return Ok(ExitCode::from(2));
        }
    }
    let ctx = Context::new()?;
    let env = probe::environment(&ctx);

    let mut checks = probe::fast(&ctx)?;
    if full {
        checks.extend(probe::exhaustive(&ctx)?);
    }
    let contracted_without_pragma = probe::contraction_without_pragma(&ctx)?;

    let mut report = String::new();
    let _ = writeln!(report, "# FP contract check ({})", if full { "full" } else { "fast" });
    let _ = writeln!(report, "macOS     : {} ({})", env.macos, env.os_build);
    let _ = writeln!(report, "CPU       : {}", env.cpu);
    let _ = writeln!(report, "GPU       : {}", env.gpu);
    let _ = writeln!(report, "MSL       : {} (runtime-compiled, safe math, precise fns, contract(off))", env.msl_version);
    let _ = writeln!(report, "unix time : {}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0));
    let _ = writeln!(report);
    let _ = writeln!(report, "{:<34} {:>12} {:>12}  result", "check", "checked", "mismatches");
    for c in &checks {
        let _ = writeln!(report, "{:<34} {:>12} {:>12}  {}", c.name, c.checked, c.mismatches, if c.ok() { "PASS" } else if c.informational() { "INFO (not relied on)" } else { "FAIL" });
        if let (false, Some(e)) = (c.ok(), &c.example) {
            let _ = writeln!(report, "    first: {e}");
        }
    }
    let _ = writeln!(report);
    let _ = writeln!(report, "info: without contract(off) + default options, {contracted_without_pragma}/1048576 x*z+x results were contracted");
    let failed = checks.iter().filter(|c| c.breaks_contract()).count();
    let _ = writeln!(report, "{}", if failed == 0 { "CONTRACT INTACT".to_string() } else { format!("CONTRACT BROKEN: {failed} check(s) failed") });
    print!("{report}");

    let slug = |s: &str| s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' }).collect::<String>();
    let dir = match out_dir {
        Some(d) => d,
        None => match std::env::var_os("CARGO_MANIFEST_DIR").map(std::path::PathBuf::from).filter(|p| p.is_dir()) {
            Some(m) => m.join("../../docs/fp-baselines"),
            None if std::path::Path::new("docs/fp-baselines").is_dir() => std::path::PathBuf::from("docs/fp-baselines"),
            None => std::path::PathBuf::from("."),
        },
    };
    let path = dir.join(format!("{}__macos-{}-{}{}.txt", slug(&env.gpu), env.macos, env.os_build, if full { "" } else { ".fast" }));
    let wrote = match std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, &report)) {
        Ok(()) => {
            println!("wrote {}", path.display());
            true
        }
        Err(e) => {
            eprintln!("error: could not write baseline record {}: {e}", path.display());
            false
        }
    };
    // A --full run exists to produce the committed record, so failing to write it is a failure.
    Ok(if failed == 0 && (wrote || !full) { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}
