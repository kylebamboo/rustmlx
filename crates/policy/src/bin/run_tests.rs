//! Zero-dependency cross-binary parallel test runner for `make check` (`std` only).
//!
//! Standard `cargo test` compiles in parallel but runs the ~90 workspace test executables
//! serially one process at a time, leaving most of a 28-core machine idle on 1-6 test binaries
//! and single-test stragglers. `run_tests` invokes `cargo test <args> --no-run --message-format=json`,
//! orders heavy suites first (LPT), and executes independent test binaries concurrently across a
//! work-stealing pool.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, ExitCode, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

struct TestBin {
    name: String,
    exe: String,
    weight: u32,
}

/// Extract the unescaped string value of `"key":"..."` from a single-line Cargo JSON record.
fn json_str_field(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let start = line.find(&pat)? + pat.len();
    let bytes = line.as_bytes();
    let mut out = String::new();
    let mut i = start;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Some(out),
            b'\\' if i + 1 < bytes.len() => {
                i += 1;
                match bytes[i] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
            }
            c => out.push(c as char),
        }
        i += 1;
    }
    None
}

fn lpt_weight(name: &str) -> u32 {
    match name {
        "lora" => 100,
        "rustmlx" => 95,
        "kernels" | "fp_probe" => 90,
        "gguf_quant" | "fusion" | "kvcache" => 85,
        "kv_dtype" | "linear_attention" | "c_and_python_abi" => 80,
        "gguf_moe" | "dpo" | "finetune" | "qwen4" | "gemma4" | "inkling2" => 75,
        "kv_memory" | "linear_memory" | "moe_train" | "steer" => 70,
        "serve" | "serve_radix" | "serve_agentic" | "gguf" | "qmm_mutants" => 65,
        _ => 10,
    }
}

fn collect_test_binaries(cargo_args: &[String]) -> Result<Vec<TestBin>, String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut cmd = Command::new(cargo);
    cmd.arg("test");
    for a in cargo_args {
        if a != "-q" && a != "--quiet" {
            cmd.arg(a);
        }
    }
    cmd.args(["--no-run", "--message-format=json"]);
    cmd.stdout(Stdio::piped()).stderr(Stdio::inherit());
    let mut child = cmd.spawn().map_err(|e| format!("failed to spawn cargo test --no-run: {e}"))?;
    let stdout = child.stdout.take().ok_or_else(|| "missing cargo stdout pipe".to_string())?;

    let mut seen = HashSet::new();
    let mut bins = Vec::new();
    for line_res in BufReader::new(stdout).lines() {
        let line = line_res.map_err(|e| format!("failed reading cargo json output: {e}"))?;
        if json_str_field(&line, "reason").as_deref() != Some("compiler-artifact") {
            continue;
        }
        let is_test_harness = line
            .find("\"profile\":{")
            .and_then(|p| {
                let rest = &line[p..];
                let end = rest.find('}')?;
                Some(rest[..=end].contains("\"test\":true"))
            })
            .unwrap_or(false);
        if !is_test_harness {
            continue;
        }
        let Some(exe) = json_str_field(&line, "executable") else {
            continue;
        };
        if exe.is_empty() || !seen.insert(exe.clone()) {
            continue;
        }
        let name = json_str_field(&line, "name").unwrap_or_else(|| exe.clone());
        let weight = lpt_weight(&name);
        bins.push(TestBin { name, exe, weight });
    }
    let status = child.wait().map_err(|e| format!("failed waiting on cargo test --no-run: {e}"))?;
    if !status.success() {
        return Err(format!("cargo test --no-run exited with {status}"));
    }
    bins.sort_by(|a, b| b.weight.cmp(&a.weight).then_with(|| a.name.cmp(&b.name)));
    Ok(bins)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t0 = Instant::now();
    let bins = match collect_test_binaries(&args) {
        Ok(b) => b,
        Err(e) => {
            let _ = writeln!(std::io::stderr(), "run_tests: {e}");
            return ExitCode::FAILURE;
        }
    };
    if bins.is_empty() {
        return ExitCode::SUCCESS;
    }

    let ncpu = std::thread::available_parallelism().map_or(4, |n| n.get());
    let workers = (ncpu / 3).clamp(2, 8).min(bins.len());
    let per_bin_threads = (ncpu / workers).clamp(2, 6).to_string();

    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let failures: Mutex<Vec<(String, String, String)>> = Mutex::new(Vec::new());

    let run_t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(tb) = bins.get(idx) else {
                        break;
                    };
                    let out = Command::new(&tb.exe)
                        .args(["-q", "--test-threads", &per_bin_threads])
                        .output();
                    match out {
                        Ok(o) if o.status.success() => {}
                        Ok(o) => {
                            failed.store(true, Ordering::Relaxed);
                            let so = String::from_utf8_lossy(&o.stdout).into_owned();
                            let se = String::from_utf8_lossy(&o.stderr).into_owned();
                            if let Ok(mut g) = failures.lock() {
                                g.push((tb.name.clone(), tb.exe.clone(), format!("{so}{se}")));
                            }
                        }
                        Err(e) => {
                            failed.store(true, Ordering::Relaxed);
                            if let Ok(mut g) = failures.lock() {
                                g.push((tb.name.clone(), tb.exe.clone(), format!("spawn error: {e}")));
                            }
                        }
                    }
                }
            });
        }
    });

    if let Ok(g) = failures.lock()
        && !g.is_empty()
    {
        for (name, exe, log) in g.iter() {
            let _ = writeln!(std::io::stderr(), "\n=== FAILED: {name} ({exe}) ===\n{log}");
        }
        return ExitCode::FAILURE;
    }

    let _ = writeln!(
        std::io::stderr(),
        "  ok: {} test binaries ({}x parallel, --test-threads={}) in {:.2}s (total {:.2}s)",
        bins.len(),
        workers,
        per_bin_threads,
        run_t0.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64(),
    );
    ExitCode::SUCCESS
}
