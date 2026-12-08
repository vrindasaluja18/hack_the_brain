//! End-to-end state-space pipeline: load trials, reconstruct rates, estimate
//! geometry, topology and dynamics per context, then compare contexts.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use htb_core::dynamics::prediction_curve;
use htb_core::{
    analyze_context, compare_contexts, prepare, write_html_index, write_svg, ContextAnalysis,
    ContextComparison, Dataset, Plot, PreparedDataset, PreprocessConfig, PALETTE,
};
use serde::Serialize;
use serde_json::json;

use crate::common::write_record;

#[derive(Clone, Debug)]
pub struct Options {
    pub seed: u64,
    pub smooth: f64,
    pub sqrt: bool,
    pub zscore: bool,
    pub test_every: usize,
    pub horizon: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: 42,
            smooth: 1.5,
            sqrt: true,
            zscore: true,
            test_every: 5,
            horizon: 20,
        }
    }
}

fn load_dataset(path: &Path) -> Result<Dataset> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();
    let ds = if ext == "json" {
        Dataset::from_json(path)
    } else {
        Dataset::from_csv(path)
    };
    ds.map_err(anyhow::Error::msg)
        .with_context(|| format!("loading {}", path.display()))
}

#[derive(Serialize)]
struct DatasetSummary {
    neurons: usize,
    bin_size: f64,
    n_trials: usize,
    n_train: usize,
    n_test: usize,
    contexts: Vec<String>,
}

#[derive(Serialize)]
struct PipelineJson<'a> {
    dataset: DatasetSummary,
    preprocess: &'a PreprocessConfig,
    contexts: &'a [ContextAnalysis],
    comparisons: &'a [ContextComparison],
}

pub fn run(input: &Path, out: &Path, opts: &Options) -> Result<()> {
    let ds = load_dataset(input)?;
    let config = PreprocessConfig {
        smooth_sigma_bins: opts.smooth,
        sqrt: opts.sqrt,
        zscore: opts.zscore,
        test_every: opts.test_every.max(2),
    };
    let prep = prepare(&ds, &config)
        .map_err(anyhow::Error::msg)
        .context("preprocessing")?;
    if prep.contexts.is_empty() {
        bail!("dataset has no contexts");
    }
    fs::create_dir_all(out)?;

    let mut analyses = Vec::new();
    for context in &prep.contexts {
        match analyze_context(&prep, context, opts.horizon, opts.seed) {
            Ok(a) => analyses.push(a),
            Err(e) => eprintln!("warning: skipping context `{context}`: {e}"),
        }
    }
    if analyses.is_empty() {
        bail!("no context had enough samples for analysis");
    }
    let mut comparisons = Vec::new();
    for i in 0..analyses.len() {
        for j in (i + 1)..analyses.len() {
            comparisons.push(compare_contexts(&analyses[i], &analyses[j]));
        }
    }

    let n_train = prep
        .trials
        .iter()
        .filter(|t| t.split == htb_core::Split::Train)
        .count();
    let n_test = prep.trials.len().saturating_sub(n_train);
    let summary = DatasetSummary {
        neurons: prep.neurons,
        bin_size: prep.bin_size,
        n_trials: prep.trials.len(),
        n_train,
        n_test,
        contexts: prep.contexts.clone(),
    };
    let payload = PipelineJson {
        dataset: summary,
        preprocess: &config,
        contexts: &analyses,
        comparisons: &comparisons,
    };
    fs::write(
        out.join("pipeline.json"),
        serde_json::to_string_pretty(&payload)?,
    )?;

    let mut metrics = BTreeMap::new();
    for a in &analyses {
        let p = &a.context;
        metrics.insert(
            format!("{p}.participation_ratio"),
            a.geometry.participation_ratio,
        );
        metrics.insert(format!("{p}.dim90"), a.geometry.dim90 as f64);
        metrics.insert(format!("{p}.latent_dim"), a.latent_dim as f64);
        metrics.insert(
            format!("{p}.recon_rmse_k2"),
            a.geometry
                .reconstruction_rmse
                .iter()
                .find(|(k, _)| *k == 2)
                .map(|(_, v)| *v)
                .unwrap_or(f64::NAN),
        );
        metrics.insert(format!("{p}.h1_lifetime"), a.topology.max_h1_lifetime);
        metrics.insert(
            format!("{p}.null_h1_lifetime"),
            a.topology.null_max_h1_lifetime,
        );
        metrics.insert(format!("{p}.max_real"), a.dynamics.stability.max_real);
        metrics.insert(format!("{p}.r2"), a.dynamics.metrics.r2);
        metrics.insert(
            format!("{p}.multi_step_rmse"),
            a.dynamics.metrics.multi_step_rmse,
        );
    }
    for c in &comparisons {
        let p = format!("{}__{}", c.a, c.b);
        metrics.insert(format!("{p}.geometry_similarity"), c.geometry_similarity);
        metrics.insert(format!("{p}.dynamics_similarity"), c.dynamics_similarity);
        metrics.insert(
            format!("{p}.mean_principal_angle"),
            c.mean_principal_angle_deg,
        );
    }
    let record = write_record(
        out,
        "state_space_pipeline",
        opts.seed,
        json!({
            "input": input.display().to_string(),
            "preprocess": config,
            "contexts": prep.contexts,
        }),
        metrics,
    )?;

    write_report(out, input, &prep, &analyses, &comparisons, &record.id)?;
    write_figures(out, &analyses, opts.horizon)?;

    println!("wrote {}", out.join("pipeline.json").display());
    println!("wrote {}", out.join("report.md").display());
    println!("wrote {}", out.join("index.html").display());
    println!("  record {}", &record.id[..12]);
    for c in &comparisons {
        println!(
            "  {} vs {}: geometry {:.2}, dynamics {:.2} -> {}",
            c.a, c.b, c.geometry_similarity, c.dynamics_similarity, c.verdict
        );
    }
    Ok(())
}

fn write_report(
    out: &Path,
    input: &Path,
    prep: &PreparedDataset,
    analyses: &[ContextAnalysis],
    comparisons: &[ContextComparison],
    record_id: &str,
) -> Result<()> {
    let mut md = String::new();
    let _ = writeln!(md, "# State-space pipeline report\n");
    let _ = writeln!(
        md,
        "Input `{}`; {} neurons, {} trials ({} train / {} test), {:.1} ms bins.\n",
        input.display(),
        prep.neurons,
        prep.trials.len(),
        prep.trials
            .iter()
            .filter(|t| t.split == htb_core::Split::Train)
            .count(),
        prep.trials
            .iter()
            .filter(|t| t.split == htb_core::Split::Test)
            .count(),
        prep.bin_size * 1000.0
    );
    let _ = writeln!(
        md,
        "Preprocessing: Gaussian smoothing sigma = {:.2} bins, sqrt = {}, z-score = {}, test every {} trials. Record `{}`.\n",
        prep.config.smooth_sigma_bins,
        prep.config.sqrt,
        prep.config.zscore,
        prep.config.test_every,
        &record_id[..12]
    );

    let _ = writeln!(md, "## Per-context geometry, topology and dynamics\n");
    let _ = writeln!(
        md,
        "| context | train/test | latent dim | participation ratio | dim90 | recon RMSE (k=2) | H1 lifetime | null H1 | max Re(lambda) | prediction R2 |"
    );
    let _ = writeln!(md, "|---|---|---|---|---|---|---|---|---|---|");
    for a in analyses {
        let recon = a
            .geometry
            .reconstruction_rmse
            .iter()
            .find(|(k, _)| *k == 2)
            .map(|(_, v)| *v)
            .unwrap_or(f64::NAN);
        let _ = writeln!(
            md,
            "| {} | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} |",
            a.context,
            a.n_train,
            a.n_test,
            a.latent_dim,
            f(a.geometry.participation_ratio, 2),
            a.geometry.dim90,
            f(recon, 4),
            f(a.topology.max_h1_lifetime, 3),
            f(a.topology.null_max_h1_lifetime, 3),
            f(a.dynamics.stability.max_real, 3),
            f(a.dynamics.metrics.r2, 3)
        );
    }

    let _ = writeln!(md, "\n## Context comparisons\n");
    if comparisons.is_empty() {
        let _ = writeln!(
            md,
            "Only one context was available, so no comparison was run."
        );
    } else {
        let _ = writeln!(
            md,
            "| A | B | principal angle (deg) | geometry similarity | dynamics similarity | verdict |"
        );
        let _ = writeln!(md, "|---|---|---|---|---|---|");
        for c in comparisons {
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {} | {} |",
                c.a,
                c.b,
                f(c.mean_principal_angle_deg, 2),
                f(c.geometry_similarity, 3),
                f(c.dynamics_similarity, 3),
                c.verdict
            );
        }
    }

    let dissociations = comparisons
        .iter()
        .filter(|c| c.verdict == "same geometry, different dynamics")
        .count();
    let _ = writeln!(md, "\n## Interpretation\n");
    if dissociations > 0 {
        let _ = writeln!(
            md,
            "{} comparison(s) show the target dissociation: the low-dimensional geometry is preserved while the fitted dynamics differ. This is a hypothesis, not proof; the null models and held-out predictions below are the tests that can kill it.\n",
            dissociations
        );
    } else {
        let _ = writeln!(
            md,
            "No comparison produced a clean geometry/dynamics dissociation. Either the contexts differ in both, agree in both, or the data are not informative enough. Report the nulls, not just the point estimates.\n"
        );
    }
    let _ = writeln!(
        md,
        "The geometry similarity combines PCA subspace angles and the explained-variance spectrum. The dynamics similarity compares fitted linear eigenvalues. Neither is a causal test.\n"
    );

    let _ = writeln!(md, "\n## What would falsify the result\n");
    let _ = writeln!(
        md,
        "1. **Preprocessing null.** Re-run with different bin widths and smoothing. If the geometry or the verdict flips, the effect is not robust."
    );
    let _ = writeln!(
        md,
        "2. **Shuffled-data null.** H1 lifetimes must exceed the shuffled-cloud null; a loop in noisy PCA scores is not evidence of a ring attractor."
    );
    let _ = writeln!(
        md,
        "3. **Held-out prediction.** A dynamics model that does not beat a persistence baseline on unseen trials is not a model of the dynamics."
    );
    let _ = writeln!(
        md,
        "4. **Alignment confound.** If the two contexts were recorded in different sessions, subspace angles mix genuine geometry with electrode drift. Align sessions first."
    );
    let _ = writeln!(
        md,
        "5. **Linear-model misspecification.** A linear fit can report different eigenvalues because the nonlinear embedding changed, not because the underlying dynamics changed. Compare SINDy and nonlinear baselines before claiming a dynamical difference."
    );
    let _ = writeln!(md, "\n## Next predictions\n");
    let _ = writeln!(
        md,
        "- If geometry is shared, a decoder trained on one context should transfer better than a dynamics model trained on one context and tested on another."
    );
    let _ = writeln!(
        md,
        "- A brief perturbation should relax along the slowest fitted eigenvector; the measured relaxation rate should match the fitted eigenvalue."
    );
    let _ = writeln!(
        md,
        "- Increasing recording duration should sharpen the eigenvalue estimate without changing the subspace, if the manifold is stable."
    );
    fs::write(out.join("report.md"), md)?;
    Ok(())
}

fn write_figures(out: &Path, analyses: &[ContextAnalysis], horizon: usize) -> Result<()> {
    let mut spectrum = Plot::new("Latent spectrum", "component", "fraction of variance");
    for (i, a) in analyses.iter().enumerate() {
        let xs: Vec<f64> = (1..=a.explained_variance.len().min(10))
            .map(|k| k as f64)
            .collect();
        let ys: Vec<f64> = a.explained_variance.iter().take(10).copied().collect();
        spectrum.add_dots(xs, ys, &a.context, PALETTE[i % PALETTE.len()]);
    }
    write_svg(&out.join("spectrum.svg"), &spectrum.render())?;

    let mut embedding = Plot::new("PCA embedding", "PC 1", "PC 2");
    for (i, a) in analyses.iter().enumerate() {
        if a.geometry.pca_embedding.len() < 2 {
            continue;
        }
        let xs: Vec<f64> = a.geometry.pca_embedding.iter().map(|r| r[0]).collect();
        let ys: Vec<f64> = a.geometry.pca_embedding.iter().map(|r| r[1]).collect();
        embedding.add_dots(xs, ys, &a.context, PALETTE[i % PALETTE.len()]);
    }
    write_svg(&out.join("embedding.svg"), &embedding.render())?;

    let mut betti = Plot::new("H1 Betti curve", "filtration radius", "H1 features");
    for (i, a) in analyses.iter().enumerate() {
        if a.topology.betti1.is_empty() {
            continue;
        }
        let xs: Vec<f64> = a.topology.betti1.iter().map(|(e, _)| *e).collect();
        let ys: Vec<f64> = a.topology.betti1.iter().map(|(_, b)| *b as f64).collect();
        betti.add_line(xs, ys, &a.context, PALETTE[i % PALETTE.len()]);
    }
    write_svg(&out.join("betti.svg"), &betti.render())?;

    let mut prediction = Plot::new("Held-out prediction", "horizon (bins)", "RMSE");
    for (i, a) in analyses.iter().enumerate() {
        if a.test_latent.is_empty() {
            continue;
        }
        let curve = prediction_curve(&a.dynamics.model, &a.test_latent, horizon);
        let xs: Vec<f64> = curve.iter().map(|(h, _)| *h as f64).collect();
        let ys: Vec<f64> = curve.iter().map(|(_, e)| *e).collect();
        prediction.add_line(xs, ys, &a.context, PALETTE[i % PALETTE.len()]);
    }
    write_svg(&out.join("prediction.svg"), &prediction.render())?;

    let mut eig = Plot::new("Fitted eigenvalues", "Re(lambda)", "Im(lambda)");
    for (i, a) in analyses.iter().enumerate() {
        let xs: Vec<f64> = a
            .dynamics
            .stability
            .eigenvalues
            .iter()
            .map(|e| e.re)
            .collect();
        let ys: Vec<f64> = a
            .dynamics
            .stability
            .eigenvalues
            .iter()
            .map(|e| e.im)
            .collect();
        eig.add_dots(xs, ys, &a.context, PALETTE[i % PALETTE.len()]);
    }
    eig.hline(0.0, "#999999", 1.0).vline(0.0, "#999999", 1.0);
    write_svg(&out.join("eigenvalues.svg"), &eig.render())?;

    let sections = vec![
        (
            "Latent spectrum".to_string(),
            vec!["spectrum.svg".to_string()],
        ),
        (
            "Population geometry".to_string(),
            vec!["embedding.svg".to_string()],
        ),
        ("Topology".to_string(), vec!["betti.svg".to_string()]),
        (
            "Held-out prediction".to_string(),
            vec!["prediction.svg".to_string()],
        ),
        ("Stability".to_string(), vec!["eigenvalues.svg".to_string()]),
    ];
    write_html_index(
        &out.join("index.html"),
        "hack_the_brain state-space pipeline",
        &sections,
    )?;
    Ok(())
}

fn f(v: f64, digits: usize) -> String {
    if v.is_finite() {
        format!("{v:.digits$}")
    } else {
        "n/a".to_string()
    }
}
