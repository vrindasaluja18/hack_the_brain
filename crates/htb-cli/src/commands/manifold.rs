use std::path::Path;

use anyhow::{bail, Result};
use htb_core::{
    local_geometry, pca, sample_manifold, states_to_matrix, write_svg, LocalGeometrySummary,
    ManifoldSummary, Network, Plot, Series, PALETTE,
};
use serde_json::json;

use crate::common::{histogram, metrics, print_metrics, subsample, write_record, NetArgs, SimArgs};

pub fn run(
    net_args: &NetArgs,
    sim: &SimArgs,
    trials: usize,
    knn: usize,
    tangent_dim: usize,
    input_amplitude: f64,
    out: &Path,
) -> Result<()> {
    let cfg = net_args.config()?;
    let net = Network::from_config(&cfg);
    let icfg = sim.integrator();
    let states = sample_manifold(
        &net,
        net_args.seed,
        trials,
        sim.duration,
        &icfg,
        input_amplitude,
    );
    if states.len() < 10 {
        bail!(
            "not enough samples to estimate a manifold (got {})",
            states.len()
        );
    }

    let p = pca(&states);
    let geo_input = subsample(&states, 2000);
    let tangent_dim = if tangent_dim == 0 {
        (p.participation_ratio().round() as usize).clamp(1, p.n_features.saturating_sub(1))
    } else {
        tangent_dim
    };
    let geo = local_geometry(&geo_input, knn, tangent_dim);
    let local = LocalGeometrySummary::from_geometry(&geo);
    let summary = ManifoldSummary {
        n_samples: p.n_samples,
        n_features: p.n_features,
        participation_ratio: p.participation_ratio(),
        dim_90: p.dim_for(0.9),
        dim_95: p.dim_for(0.95),
        top_explained_fraction: p.explained_variance_ratio.first().copied().unwrap_or(0.0),
        local,
    };

    let matrix = states_to_matrix(&states);
    let max_k = p.k().min(10);
    let recon: Vec<(usize, f64)> = (1..=max_k)
        .map(|k| (k, p.reconstruction_rmse(&matrix, k)))
        .collect();
    let mut cumulative = Vec::with_capacity(p.k());
    let mut acc = 0.0;
    for r in &p.explained_variance_ratio {
        acc += r;
        cumulative.push(acc);
    }

    std::fs::create_dir_all(out)?;
    let doc = json!({
        "summary": summary,
        "explained_variance_ratio": p.explained_variance_ratio,
        "cumulative_variance": cumulative,
        "reconstruction_rmse": recon.iter().map(|(k, e)| json!({"k": k, "rmse": e})).collect::<Vec<_>>(),
        "local_geometry": geo.iter().map(|g| json!({
            "index": g.index,
            "participation_ratio": g.participation_ratio,
            "linearity_residual": g.linearity_residual,
            "curvature": g.curvature,
        })).collect::<Vec<_>>(),
    });
    htb_core::experiment::write_text(
        &out.join("manifold.json"),
        &serde_json::to_string_pretty(&doc)?,
    )?;

    let k = p.k();
    let idx: Vec<f64> = (1..=k).map(|i| i as f64).collect();
    let mut variance = Plot::new(
        "PCA spectrum of population states",
        "component",
        "explained variance",
    );
    variance.add_line(
        idx.clone(),
        p.explained_variance_ratio.clone(),
        "per component",
        PALETTE[0],
    );
    variance.add_line(idx, cumulative.clone(), "cumulative", PALETTE[1]);
    write_svg(&out.join("variance.svg"), &variance.render())?;

    if k >= 2 {
        let pc1: Vec<f64> = (0..p.scores.nrows()).map(|i| p.scores[(i, 0)]).collect();
        let pc2: Vec<f64> = (0..p.scores.nrows()).map(|i| p.scores[(i, 1)]).collect();
        let mut proj = Plot::new(
            "Manifold projection (first two principal components)",
            "PC1",
            "PC2",
        );
        proj.add(Series::dots(pc1, pc2, "states", PALETTE[2]));
        write_svg(&out.join("projection.svg"), &proj.render())?;
    }

    let curv: Vec<f64> = geo.iter().map(|g| g.curvature).collect();
    let (centers, counts) = histogram(&curv, 30);
    let mut hist = Plot::new("Local curvature distribution", "curvature", "count");
    hist.add_line(centers, counts, "curvature", PALETTE[4]);
    write_svg(&out.join("curvature.svg"), &hist.render())?;

    let ks: Vec<f64> = recon.iter().map(|(k, _)| *k as f64).collect();
    let rms: Vec<f64> = recon.iter().map(|(_, e)| *e).collect();
    let mut recon_plot = Plot::new("Reconstruction error", "components", "RMSE");
    recon_plot.add_line(ks, rms, "RMSE", PALETTE[3]);
    write_svg(&out.join("reconstruction.svg"), &recon_plot.render())?;

    let m = metrics(&[
        ("n_samples", p.n_samples as f64),
        ("n_features", p.n_features as f64),
        ("participation_ratio", summary.participation_ratio),
        ("dim_90", summary.dim_90 as f64),
        ("dim_95", summary.dim_95 as f64),
        ("top_explained_fraction", summary.top_explained_fraction),
        ("mean_curvature", summary.local.mean_curvature),
        ("median_curvature", summary.local.median_curvature),
        (
            "mean_linearity_residual",
            summary.local.mean_linearity_residual,
        ),
        ("mean_knn_radius", summary.local.mean_knn_radius),
    ]);
    write_record(
        out,
        "manifold",
        net_args.seed,
        serde_json::to_value(&cfg)?,
        m.clone(),
    )?;

    println!(
        "manifold: kind={} n={} states={} features={}",
        cfg.kind.as_str(),
        net.n,
        p.n_samples,
        p.n_features
    );
    println!(
        "  participation ratio = {:.3}, dim90 = {}, dim95 = {}",
        summary.participation_ratio, summary.dim_90, summary.dim_95
    );
    println!(
        "  local curvature mean = {:.3}, linearity residual = {:.4}",
        summary.local.mean_curvature, summary.local.mean_linearity_residual
    );
    print_metrics(&m);
    Ok(())
}
