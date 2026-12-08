use std::path::Path;

use anyhow::Result;
use htb_core::{perturbation_response, write_svg, Network, Plot, Series, Stimulus, PALETTE};

use crate::common::{
    activity_plot, mean_e, mean_i, metrics, print_metrics, write_record, NetArgs, SimArgs,
};

#[allow(clippy::too_many_arguments)]
pub fn run(
    net_args: &NetArgs,
    sim: &SimArgs,
    onset: f64,
    pulse: f64,
    amplitude: f64,
    target: Option<usize>,
    inhibitory: bool,
    to_inhibitory: bool,
    settle: f64,
    record_time: f64,
    out: &Path,
) -> Result<()> {
    let cfg = net_args.config()?;
    let net = Network::from_config(&cfg);
    let icfg = sim.integrator();
    let x0 = sim.initial(net.dim());
    let stimulus = Stimulus {
        onset,
        duration: pulse,
        amplitude,
        targets: target.into_iter().collect(),
        inhibitory,
        to_inhibitory,
    };
    let (baseline, traj, m) =
        perturbation_response(&net, &x0, settle, record_time, &icfg, &stimulus);

    std::fs::create_dir_all(out)?;
    htb_core::experiment::trajectory_to_csv(&traj, &out.join("response.csv"))?;

    let plot = activity_plot(&traj, net.n, "Response to a controlled perturbation");
    let mut plot = plot;
    plot.vline(onset, "#888888", 1.0);
    plot.vline(onset + pulse, "#888888", 1.0);
    write_svg(&out.join("response.svg"), &plot.render())?;

    let dev: Vec<f64> = traj.states.iter().map(|s| (s - &baseline).norm()).collect();
    let mut dev_plot = Plot::new("Deviation from the baseline state", "time", "||x - x*||");
    dev_plot.add(Series::line(traj.t.clone(), dev, "deviation", PALETTE[1]));
    dev_plot.vline(onset, "#888888", 1.0);
    dev_plot.vline(onset + pulse, "#888888", 1.0);
    write_svg(&out.join("deviation.svg"), &dev_plot.render())?;

    let mut rec = serde_json::to_value(&m)?;
    if let Some(obj) = rec.as_object_mut() {
        obj.insert(
            "baseline_state".to_string(),
            serde_json::to_value(baseline.as_slice())?,
        );
        obj.insert("stimulus".to_string(), serde_json::to_value(&stimulus)?);
        obj.insert(
            "baseline_mean_e".to_string(),
            serde_json::to_value(mean_e(net.n, &baseline))?,
        );
        obj.insert(
            "baseline_mean_i".to_string(),
            serde_json::to_value(mean_i(net.n, &baseline))?,
        );
    }
    htb_core::experiment::write_text(
        &out.join("perturbation.json"),
        &serde_json::to_string_pretty(&rec)?,
    )?;

    let metrics = metrics(&[
        ("peak_deviation", m.peak_deviation),
        ("relative_peak", m.relative_peak),
        ("recovery_time", m.recovery_time),
        (
            "response_participation_ratio",
            m.response_participation_ratio,
        ),
        (
            "response_top_component_fraction",
            m.response_top_component_fraction,
        ),
        ("baseline_norm", m.baseline_norm),
        (
            "recovered",
            if m.recovery_time < record_time - 1e-6 {
                1.0
            } else {
                0.0
            },
        ),
    ]);
    write_record(
        out,
        "perturbation",
        net_args.seed,
        serde_json::to_value(&cfg)?,
        metrics.clone(),
    )?;

    println!(
        "perturbation: kind={} target={:?} amplitude={} onset={} duration={}",
        cfg.kind.as_str(),
        target,
        amplitude,
        onset,
        pulse
    );
    println!(
        "  peak deviation = {:.5}, relative peak = {:.3}, recovery time = {:.2}",
        m.peak_deviation, m.relative_peak, m.recovery_time
    );
    println!(
        "  response participation ratio = {:.3}, top component fraction = {:.3}",
        m.response_participation_ratio, m.response_top_component_fraction
    );
    print_metrics(&metrics);
    Ok(())
}
