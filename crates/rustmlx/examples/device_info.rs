//! Print what rustmlx knows about this machine (GPU, limits, memory, buffer-pool cap).
fn main() -> rustmlx::Result<()> {
    let info = rustmlx::device_info()?;
    println!("{info:#?}");
    Ok(())
}
