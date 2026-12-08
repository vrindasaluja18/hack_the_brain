use std::path::Path;

use anyhow::Result;
use htb_core::{analyze, find_equilibria, newton, simulate, write_svg, Network, Plot, PALETTE};
use serde_json::json;

use crate::common::{metrics, print_metrics, write_record, NetArgs, SimArgs};

pub fn run(net_args: &NetArgs, sim: &SimArgs, settle: f64, out: &Path) -> Result<()> {
    let cfg = net_args.config()?;
    let net = Network::from_config(&cfg);
    let icfg = sim.integrator();
    let x0 = sim.initial(net.dim());
    let traj = simulate(&net, &x0, settle, &icfg, None);
    let guess = traj.tail_mean(0.1);

    std::fs::create_dir_all(out)?;
    let eq = newton(&net, &guess, 1e-10, 300);

    match eq {
        Some(eq) => {
            let v = eq.as_vector();
            let rep = analyze(&net, &v);
            let all = find_equilibria(&net, 32, net_args.seed, 1e-9, 1e-5);
            let eq_json: Vec<serde_json::Value> = all
                .iter()
                .map(|e| {
                    let r = analyze(&net, &e.as_vector());
                    json!({
                        "state": e.state,
                        "residual": e.residual,
                        "kind": r.kind,
                        "stable": r.stable,
                        "max_real": r.max_real,
                    })
                })
                .collect();
            let doc = json!({
                "equilibrium": v.as_slice(),
                "report": rep,
                "equilibria": eq_json,
                "settle_time": settle,
            });
            htb_core::experiment::write_text(
                &out.join("stability.json"),
                &serde_json::to_string_pretty(&doc)?,
            )?;

            let mut plot = Plot::new(
                "Jacobian spectrum at the equilibrium",
                "Re(lambda)",
                "Im(lambda)",
            );
            plot.add_dots(
                rep.eigenvalues_re.clone(),
                rep.eigenvalues_im.clone(),
                "eigenvalues",
                PALETTE[0],
            );
            plot.vline(0.0, "#888888", 1.2).hline(0.0, "#888888", 1.2);
            write_svg(&out.join("spectrum.svg"), &plot.render())?;

            let m = metrics(&[
                ("equilibrium_found", 1.0),
                ("residual", rep.residual),
                ("max_real", rep.max_real),
                ("spectral_radius", rep.spectral_radius),
                ("stable", if rep.stable { 1.0 } else { 0.0 }),
                ("stable_dim", rep.stable_dim as f64),
                ("unstable_dim", rep.unstable_dim as f64),
                ("slow_mode_period", rep.slow_mode_period.unwrap_or(-1.0)),
                ("n_equilibria", all.len() as f64),
            ]);
            write_record(
                out,
                "stability",
                net_args.seed,
                serde_json::to_value(&cfg)?,
                m.clone(),
            )?;

            println!(
                "stability: equilibrium = [{}]",
                v.iter()
                    .map(|x| format!("{x:.5}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            println!(
                "  classification={} stable={} stable_dim={} unstable_dim={}",
                rep.kind, rep.stable, rep.stable_dim, rep.unstable_dim
            );
            println!("  eigenvalues (Re, Im):");
            for (re, im) in rep.eigenvalues_re.iter().zip(rep.eigenvalues_im.iter()) {
                println!("    {re:>10.5} {im:>10.5}");
            }
            if let Some(period) = rep.slow_mode_period {
                println!("  least-damped oscillatory period = {period:.4}");
            }
            println!("  distinct equilibria found = {}", all.len());
            print_metrics(&m);
            Ok(())
        }
        None => {
            let m = metrics(&[("equilibrium_found", 0.0), ("n_equilibria", 0.0)]);
            write_record(
                out,
                "stability",
                net_args.seed,
                serde_json::to_value(&cfg)?,
                m.clone(),
            )?;
            println!(
                "stability: no equilibrium converged from the settled state; \
                 the attractor may be oscillatory or chaotic"
            );
            print_metrics(&m);
            Ok(())
        }
    }
}
