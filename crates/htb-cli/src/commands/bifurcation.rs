use std::path::Path;

use anyhow::{bail, Result};
use htb_core::{
    linspace, simulate, sweep_parameter, write_svg, BifurcationType, Network, Parameter, Plot,
    PALETTE,
};
use nalgebra::DVector;

use crate::common::{mean_e, metrics, print_metrics, write_record, NetArgs};

pub fn run(
    net_args: &NetArgs,
    param_str: &str,
    min: f64,
    max: f64,
    count: usize,
    settle: f64,
    out: &Path,
) -> Result<()> {
    let param = match Parameter::parse(param_str) {
        Some(p) => p,
        None => bail!("unknown parameter `{param_str}`"),
    };
    let cfg = net_args.config()?;
    let net = Network::from_config(&cfg);
    let icfg = htb_core::IntegratorConfig::default();
    let x0 = DVector::from_element(net.dim(), 0.1);
    let traj = simulate(&net, &x0, settle, &icfg, None);
    let guess = traj.tail_mean(0.1);
    let values = linspace(min, max, count);
    let diag = sweep_parameter(&cfg, param, &values, &guess, 1e-9);

    std::fs::create_dir_all(out)?;
    htb_core::experiment::write_text(
        &out.join("bifurcation.json"),
        &serde_json::to_string_pretty(&diag)?,
    )?;

    let xs: Vec<f64> = diag.points.iter().map(|p| p.param).collect();
    let max_re: Vec<f64> = diag.points.iter().map(|p| p.max_real).collect();
    let mean_es: Vec<f64> = diag
        .points
        .iter()
        .map(|p| mean_e(net.n, &DVector::from_vec(p.state.clone())))
        .collect();

    let mut spectrum = Plot::new(
        format!("Stability along {}", param.as_str()),
        param.as_str(),
        "max Re(lambda)",
    );
    spectrum.add_line(xs.clone(), max_re.clone(), "max Re(lambda)", PALETTE[0]);
    let stable_x: Vec<f64> = diag
        .points
        .iter()
        .filter(|p| p.stable)
        .map(|p| p.param)
        .collect();
    let stable_y: Vec<f64> = diag
        .points
        .iter()
        .filter(|p| p.stable)
        .map(|p| p.max_real)
        .collect();
    let unstable_x: Vec<f64> = diag
        .points
        .iter()
        .filter(|p| !p.stable)
        .map(|p| p.param)
        .collect();
    let unstable_y: Vec<f64> = diag
        .points
        .iter()
        .filter(|p| !p.stable)
        .map(|p| p.max_real)
        .collect();
    spectrum.add_dots(stable_x, stable_y, "stable", "#2ca02c");
    spectrum.add_dots(unstable_x, unstable_y, "unstable", "#d62728");
    spectrum.hline(0.0, "#888888", 1.2);
    for e in &diag.events {
        spectrum.vline(e.param, "#ff7f0e", 1.0);
    }
    write_svg(&out.join("max_real.svg"), &spectrum.render())?;

    let mut branch = Plot::new(
        format!("Equilibrium branch along {}", param.as_str()),
        param.as_str(),
        "mean E",
    );
    branch.add_line(xs, mean_es, "mean E", PALETTE[2]);
    for e in &diag.events {
        branch.vline(e.param, "#ff7f0e", 1.0);
    }
    write_svg(&out.join("branch.svg"), &branch.render())?;

    let n_hopf = diag
        .events
        .iter()
        .filter(|e| e.kind == BifurcationType::Hopf)
        .count();
    let n_saddle = diag
        .events
        .iter()
        .filter(|e| e.kind == BifurcationType::SaddleNode)
        .count();
    let first_event = diag.events.first().map(|e| e.param).unwrap_or(-1.0);
    let m = metrics(&[
        ("n_points", diag.points.len() as f64),
        ("n_events", diag.events.len() as f64),
        ("n_hopf", n_hopf as f64),
        ("n_saddle_node", n_saddle as f64),
        ("n_failed", diag.failed_params.len() as f64),
        ("first_event_param", first_event),
        (
            "min_max_real",
            max_re.iter().cloned().fold(f64::INFINITY, f64::min),
        ),
        (
            "max_max_real",
            max_re.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        ),
    ]);
    write_record(
        out,
        "bifurcation",
        net_args.seed,
        serde_json::to_value(&cfg)?,
        m.clone(),
    )?;

    println!(
        "bifurcation: parameter={} range=[{min}, {max}] points={}",
        param.as_str(),
        diag.points.len()
    );
    if diag.events.is_empty() {
        println!("  no stability change detected in the swept range");
    }
    for e in &diag.events {
        println!("  event at {:.4}: {:?} - {}", e.param, e.kind, e.detail);
    }
    if !diag.failed_params.is_empty() {
        println!(
            "  note: Newton failed at {} parameter values",
            diag.failed_params.len()
        );
    }
    print_metrics(&m);
    Ok(())
}
