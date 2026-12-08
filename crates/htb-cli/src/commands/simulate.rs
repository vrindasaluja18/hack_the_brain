use std::path::Path;

use anyhow::Result;
use htb_core::{pca, simulate, write_svg, Network, Plot, Series, PALETTE};

use crate::common::{
    activity_plot, estimate_period, mean_e, mean_e_series, mean_i, metrics, print_metrics,
    write_record, NetArgs, SimArgs,
};

pub fn run(net_args: &NetArgs, sim: &SimArgs, out: &Path) -> Result<()> {
    let cfg = net_args.config()?;
    let net = Network::from_config(&cfg);
    let icfg = sim.integrator();
    let x0 = sim.initial(net.dim());
    let traj = simulate(&net, &x0, sim.duration, &icfg, None);

    std::fs::create_dir_all(out)?;
    htb_core::experiment::trajectory_to_csv(&traj, &out.join("trajectory.csv"))?;

    let plot = activity_plot(&traj, net.n, "Wilson-Cowan population activity");
    write_svg(&out.join("activity.svg"), &plot.render())?;

    if net.n <= 4 {
        let mut pop = Plot::new("Individual excitatory populations", "time", "E");
        for i in 0..net.n {
            let xs = traj.t.clone();
            let ys: Vec<f64> = traj.states.iter().map(|s| s[i]).collect();
            pop.add_line(xs, ys, &format!("E{}", i), PALETTE[i % PALETTE.len()]);
        }
        write_svg(&out.join("populations.svg"), &pop.render())?;
    }

    if net.dim() == 2 {
        let es: Vec<f64> = traj.states.iter().map(|s| s[0]).collect();
        let is: Vec<f64> = traj.states.iter().map(|s| s[1]).collect();
        let mut phase = Plot::new("Phase plane", "E", "I");
        phase.add(Series::line(es, is, "trajectory", PALETTE[2]));
        write_svg(&out.join("phase_plane.svg"), &phase.render())?;
    }

    let tail = traj.tail_mean(0.2);
    let e_tail = mean_e(net.n, &tail);
    let i_tail = mean_i(net.n, &tail);
    let e_series = mean_e_series(&traj, net.n);
    let skip = e_series.len() * 4 / 5;
    let amplitude = htb_core::stats::std_dev(&e_series[skip..]);
    let p = pca(&traj.states);
    let period = estimate_period(&e_series, sim.sample_dt);
    let m = metrics(&[
        ("n_populations", net.n as f64),
        ("mean_e", e_tail),
        ("mean_i", i_tail),
        ("oscillation_amplitude", amplitude),
        ("participation_ratio", p.participation_ratio()),
        ("dim_90", p.dim_for(0.9) as f64),
        (
            "spectral_radius",
            net.connectivity_metrics().spectral_radius,
        ),
        ("dominant_period", period),
        ("n_samples", traj.len() as f64),
    ]);
    write_record(
        out,
        "simulate",
        net_args.seed,
        serde_json::to_value(&cfg)?,
        m.clone(),
    )?;

    println!(
        "simulate: kind={} n={} duration={} samples={}",
        cfg.kind.as_str(),
        net.n,
        sim.duration,
        traj.len()
    );
    print_metrics(&m);
    Ok(())
}
