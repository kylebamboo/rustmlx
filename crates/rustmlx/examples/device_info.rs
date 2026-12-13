//! Print what rustmlx knows about this machine (GPU, limits, memory, buffer-pool cap).
#[allow(dead_code)]
fn main() -> rustmlx::Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(args: Vec<String>) -> rustmlx::Result<()> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("usage: rustmlx device-info\nPrint Metal GPU name, buffer limits, working set, RAM, and buffer-pool cap.");
        return Ok(());
    }
    let info = rustmlx::device_info()?;
    println!("{info:#?}");
    Ok(())
}
