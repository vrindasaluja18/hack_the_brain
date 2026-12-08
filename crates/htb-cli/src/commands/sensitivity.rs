use std::path::Path;

use anyhow::{bail, Result};
use htb_core::{linspace, sensitivity_scan, write_svg, Parameter, Plot, PALETTE};

use crate::common::{metrics, print_metrics, write_record, NetArgs, SimArgs};

const PLOT_METRICS: [&str; 5] = [
    "mean_e",
    "oscillation_amplitude",
    "max_real_eigenvalue",
    "participation_ratio",
    "spectral_radius",
];

pub fn run(
    net_args: &NetArgs,
    sim: &SimArgs,
    param_str: &str,
    min: f64,
    max: f64,
    count: usize,
    out: &Path,
) -> Result<()> {
    let param = match Parameter::parse(param_str) {
        Some(p) => p,
        None => bail!("unknown parameter `{param_str}`"),
    };
    let cfg = net_args.config()?;
    let values = linspace(min, max, count);
    let rows = sensitivity_scan(&cfg, param, &values, &sim.integrator(), sim.duration);

    std::fs::create_dir_all(out)?;
    htb_core::experiment::write_text(
        &out.join("sensitivity.json"),
        &serde_json::to_string_pretty(&rows)?,
    )?;

    let xs: Vec<f64> = rows.iter().map(|r| r.param).collect();
    for key in PLOT_METRICS {
        let ys: Vec<f64> = rows
            .iter()
            .map(|r| *r.metrics.get(key).unwrap_or(&f64::NAN))
            .collect();
        if ys.iter().any(|v| v.is_finite()) {
            let mut plot = Plot::new(
                format!("Sensitivity of {key} to {}", param.as_str()),
                param.as_str(),
                key,
            );
            plot.add_line(xs.clone(), ys, key, PALETTE[0]);
            write_svg(&out.join(format!("{key}.svg")), &plot.render())?;
        }
    }

    let mean_e: Vec<f64> = rows.iter().map(|r| r.metrics["mean_e"]).collect();
    let max_re: Vec<f64> = rows
        .iter()
        .map(|r| r.metrics["max_real_eigenvalue"])
        .collect();
    let stable: Vec<f64> = rows.iter().map(|r| r.metrics["stable"]).collect();
    let (slope_e, _) = htb_core::stats::linear_fit(&xs, &mean_e);
    let (slope_re, _) = htb_core::stats::linear_fit(&xs, &max_re);
    let m = metrics(&[
        ("n_points", rows.len() as f64),
        (
            "mean_e_min",
            mean_e.iter().cloned().fold(f64::INFINITY, f64::min),
        ),
        (
            "mean_e_max",
            mean_e.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        ),
        ("mean_e_slope", slope_e),
        ("max_real_slope", slope_re),
        (
            "stable_fraction",
            stable.iter().sum::<f64>() / stable.len().max(1) as f64,
        ),
    ]);
    write_record(
        out,
        "sensitivity",
        net_args.seed,
        serde_json::to_value(&cfg)?,
        m.clone(),
    )?;

    println!(
        "sensitivity: parameter={} range=[{min}, {max}] points={}",
        param.as_str(),
        rows.len()
    );
    println!(
        "  d(mean E)/d(param) = {:.5}, d(max Re)/d(param) = {:.5}, stable fraction = {:.2}",
        slope_e, slope_re, m["stable_fraction"]
    );
    print_metrics(&m);
    Ok(())
}
