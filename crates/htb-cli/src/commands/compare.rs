use std::path::Path;

use anyhow::Result;
use htb_core::{
    bar_chart, characterize, compare_manifolds, sample_manifold, write_svg, IntegratorConfig,
    Network, NetworkConfig, PALETTE,
};
use serde_json::json;

use crate::common::{metrics, print_metrics, write_record};

pub fn run(n: usize, seed: u64, duration: f64, trials: usize, out: &Path) -> Result<()> {
    let mut ring = NetworkConfig::ring(n);
    ring.p_e = 1.0;
    let mut hierarchical = NetworkConfig::hierarchical(n);
    hierarchical.p_e = 1.0;
    let mut random = NetworkConfig::random(n, seed);
    random.p_e = 1.0;
    let configs: Vec<(&str, NetworkConfig)> = vec![
        ("ring", ring),
        ("hierarchical", hierarchical),
        ("random", random),
        ("single_column", NetworkConfig::stable_column()),
    ];
    let icfg = IntegratorConfig::default();
    let reports: Vec<_> = configs
        .iter()
        .map(|(name, cfg)| characterize(name, cfg, seed, duration, trials, &icfg, 0.3))
        .collect();

    let ring_states = sample_manifold(
        &Network::from_config(&configs[0].1),
        seed,
        trials,
        duration,
        &icfg,
        0.3,
    );
    let hier_states = sample_manifold(
        &Network::from_config(&configs[1].1),
        seed,
        trials,
        duration,
        &icfg,
        0.3,
    );
    let random_states = sample_manifold(
        &Network::from_config(&configs[2].1),
        seed,
        trials,
        duration,
        &icfg,
        0.3,
    );
    let dim_of = |r: &htb_core::ConnectivityReport| {
        r.manifold
            .as_ref()
            .map(|m| m.participation_ratio.round() as usize)
            .unwrap_or(1)
            .max(1)
    };
    let k_rr = 3.min(dim_of(&reports[0])).min(dim_of(&reports[2])).max(1);
    let k_rh = 3.min(dim_of(&reports[0])).min(dim_of(&reports[1])).max(1);
    let ring_random = compare_manifolds(&ring_states, &random_states, k_rr);
    let ring_hier = compare_manifolds(&ring_states, &hier_states, k_rh);

    std::fs::create_dir_all(out)?;
    let doc = json!({
        "cases": reports,
        "comparisons": {
            "ring_vs_random": ring_random,
            "ring_vs_hierarchical": ring_hier,
        }
    });
    htb_core::experiment::write_text(
        &out.join("comparison.json"),
        &serde_json::to_string_pretty(&doc)?,
    )?;

    let labels: Vec<String> = reports.iter().map(|r| r.name.clone()).collect();
    let dims: Vec<f64> = reports
        .iter()
        .map(|r| {
            r.manifold
                .as_ref()
                .map(|m| m.participation_ratio)
                .unwrap_or(0.0)
        })
        .collect();
    let curv: Vec<f64> = reports
        .iter()
        .map(|r| {
            r.manifold
                .as_ref()
                .map(|m| m.local.mean_curvature)
                .unwrap_or(0.0)
        })
        .collect();
    let rho: Vec<f64> = reports
        .iter()
        .map(|r| r.connectivity.spectral_radius)
        .collect();
    let amp: Vec<f64> = reports.iter().map(|r| r.oscillation_amplitude).collect();

    write_svg(
        &out.join("dimension.svg"),
        &bar_chart(
            "Manifold dimensionality by connectivity",
            "participation ratio",
            &labels,
            &dims,
            PALETTE[0],
        ),
    )?;
    write_svg(
        &out.join("curvature.svg"),
        &bar_chart(
            "Mean local curvature by connectivity",
            "curvature",
            &labels,
            &curv,
            PALETTE[4],
        ),
    )?;
    write_svg(
        &out.join("spectral_radius.svg"),
        &bar_chart(
            "Connectivity spectral radius",
            "spectral radius",
            &labels,
            &rho,
            PALETTE[2],
        ),
    )?;
    write_svg(
        &out.join("oscillation.svg"),
        &bar_chart(
            "Oscillation amplitude",
            "std of mean E",
            &labels,
            &amp,
            PALETTE[3],
        ),
    )?;

    let max_dim = dims.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let m = metrics(&[
        ("n_cases", reports.len() as f64),
        ("max_participation_ratio", max_dim),
        (
            "ring_random_mean_angle_deg",
            ring_random.mean_subspace_angle_deg,
        ),
        ("ring_random_chordal", ring_random.chordal_distance),
        (
            "ring_hier_mean_angle_deg",
            ring_hier.mean_subspace_angle_deg,
        ),
        ("ring_hier_chordal", ring_hier.chordal_distance),
    ]);
    write_record(
        out,
        "connectivity_comparison",
        seed,
        serde_json::to_value(
            configs
                .iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect::<std::collections::BTreeMap<_, _>>(),
        )?,
        m.clone(),
    )?;

    println!("connectivity comparison: {} cases", reports.len());
    for r in &reports {
        let dim = r
            .manifold
            .as_ref()
            .map(|m| m.participation_ratio)
            .unwrap_or(0.0);
        let kind = r
            .stability
            .as_ref()
            .map(|s| s.kind.as_str())
            .unwrap_or("no equilibrium");
        println!(
            "  {:<14} n={:<2} dim={:.2} meanE={:.3} amp={:.3} rho={:.2} stability={}",
            r.name,
            r.n,
            dim,
            r.mean_e,
            r.oscillation_amplitude,
            r.connectivity.spectral_radius,
            kind
        );
    }
    println!(
        "  ring vs random: mean principal angle = {:.2} deg, chordal = {:.3}",
        ring_random.mean_subspace_angle_deg, ring_random.chordal_distance
    );
    println!(
        "  ring vs hierarchical: mean principal angle = {:.2} deg, chordal = {:.3}",
        ring_hier.mean_subspace_angle_deg, ring_hier.chordal_distance
    );
    print_metrics(&m);
    Ok(())
}
