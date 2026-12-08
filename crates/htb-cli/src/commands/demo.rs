//! Generate the synthetic two-ring + line benchmark.

use std::path::Path;

use anyhow::{Context, Result};

pub fn run(
    out: &Path,
    seed: u64,
    neurons: usize,
    trials_per_context: usize,
    time_steps: usize,
    bin_ms: f64,
) -> Result<()> {
    let bin_size = (bin_ms / 1000.0).max(1e-6);
    let (json, csv) = htb_core::data::write_synthetic_demo(
        out,
        seed,
        neurons,
        trials_per_context,
        time_steps,
        bin_size,
    )
    .map_err(anyhow::Error::msg)
    .with_context(|| format!("writing demo to {}", out.display()))?;
    println!("wrote {}", json.display());
    println!("wrote {}", csv.display());
    println!(
        "  {neurons} neurons, {trials_per_context} trials/context, {time_steps} bins of {bin_ms} ms"
    );
    Ok(())
}
