//! Model-to-data bridge: simulate a Wilson-Cowan network, observe it through
//! `H`, then ask whether the state-space pipeline recovers the simulator's
//! geometry and dynamics - and, when `--observed` is given, whether the model
//! reproduces the observed recording's geometry and dynamics.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use htb_core::{
    analyze_context, compare_contexts, prepare, write_html_index, write_svg, ContextAnalysis,
    Dataset, ModelContext, ObservationConfig, ObservationTruth, Plot, PreprocessConfig, PALETTE,
};
use serde::Serialize;
use serde_json::json;

use crate::common::{write_record, NetArgs};

#[derive(Clone, Debug)]
pub struct Options {
    pub seed: u64,
    pub param: String,
    pub context_values: Option<String>,
    pub trials: usize,
    pub steps: usize,
    pub bin_ms: f64,
    pub n_observed: usize,
    pub observed: Option<PathBuf>,
    pub horizon: usize,
    pub smooth: f64,
    pub test_every: usize,
    pub evidence_level: Option<String>,
    pub out: PathBuf,
}

#[derive(Serialize)]
struct DatasetSummary {
    neurons: usize,
    bin_size: f64,
    n_trials: usize,
    contexts: Vec<String>,
}

#[derive(Serialize)]
struct RecoveryRow {
    context: String,
    parameter: f64,
    true_dim90: usize,
    recovered_latent_dim: usize,
    recovered_dim90: usize,
    true_max_real: f64,
    recovered_max_real: f64,
    max_real_error: f64,
    eigenvalue_distance: f64,
    prediction_r2: f64,
    spectral_radius: f64,
}

#[derive(Serialize)]
struct ModelComparison<'a> {
    context: String,
    observed: &'a ContextAnalysis,
    simulated: &'a ContextAnalysis,
    geometry_similarity: f64,
    eigenvalue_similarity: f64,
    vector_field_similarity: f64,
    dynamics_similarity: f64,
    verdict: String,
}

#[derive(Serialize)]
struct ModelToDataJson<'a> {
    network: serde_json::Value,
    observation: &'a ObservationConfig,
    parameter: &'a str,
    truth: &'a [ObservationTruth],
    simulated: DatasetSummary,
    simulated_analyses: &'a [ContextAnalysis],
    observed: Option<DatasetSummary>,
    observed_analyses: &'a [ContextAnalysis],
    comparisons: &'a [ModelComparison<'a>],
    recovery: &'a [RecoveryRow],
    evidence_level: &'a str,
}

pub fn run(net: &NetArgs, opts: &Options) -> Result<()> {
    let cfg = net.config()?;
    let observed_ds = match &opts.observed {
        Some(path) => Some(load_dataset(path)?),
        None => None,
    };
    let (contexts, trials, steps, bin_size, n_observed) = match &observed_ds {
        Some(ds) => {
            let names = ds.contexts();
            if names.is_empty() {
                bail!("observed dataset has no contexts");
            }
            let values = context_values(opts.context_values.as_deref(), names.len())?;
            let contexts: Vec<ModelContext> = names
                .iter()
                .zip(values)
                .map(|(name, value)| ModelContext {
                    name: name.clone(),
                    value,
                })
                .collect();
            let counts = per_context_counts(ds);
            let trials = counts
                .values()
                .copied()
                .min()
                .unwrap_or(1)
                .min(opts.trials)
                .max(2);
            (contexts, trials, median_steps(ds), ds.bin_size, ds.neurons)
        }
        None => {
            let values = context_values(opts.context_values.as_deref(), 2)?;
            let contexts: Vec<ModelContext> = values
                .into_iter()
                .map(|value| ModelContext {
                    name: format!("{}_{value:.2}", opts.param),
                    value,
                })
                .collect();
            (
                contexts,
                opts.trials.max(2),
                opts.steps.max(2),
                opts.bin_ms / 1000.0,
                opts.n_observed,
            )
        }
    };
    let obs = ObservationConfig {
        bin_size,
        n_observed,
        readout_seed: opts.seed ^ 0x5EED,
        ..Default::default()
    };
    let (sim_ds, truth) = htb_core::simulate_observed_dataset(
        &cfg,
        &opts.param,
        &contexts,
        trials,
        steps,
        &obs,
        opts.seed,
    )
    .map_err(anyhow::Error::msg)
    .context("simulating observed dataset")?;

    let config = PreprocessConfig {
        smooth_sigma_bins: opts.smooth,
        sqrt: true,
        zscore: true,
        test_every: opts.test_every.max(2),
    };
    let sim_prep = prepare(&sim_ds, &config).map_err(anyhow::Error::msg)?;
    let sim_analyses = analyze_all(&sim_prep, opts.horizon, opts.seed)?;

    let observed_ds = observed_ds.map(|ds| cap_dataset(&ds, trials));
    let (obs_prep, obs_analyses) = match &observed_ds {
        Some(ds) => {
            let prep = prepare(ds, &config).map_err(anyhow::Error::msg)?;
            let analyses = analyze_all(&prep, opts.horizon, opts.seed)?;
            (Some(prep), analyses)
        }
        None => (None, Vec::new()),
    };

    let mut comparisons = Vec::new();
    if obs_prep.is_some() {
        for sim in &sim_analyses {
            if let Some(obs) = obs_analyses.iter().find(|a| a.context == sim.context) {
                let cmp = compare_contexts(obs, sim);
                comparisons.push(ModelComparison {
                    context: sim.context.clone(),
                    observed: obs,
                    simulated: sim,
                    geometry_similarity: cmp.geometry_similarity,
                    eigenvalue_similarity: cmp.eigenvalue_similarity,
                    vector_field_similarity: cmp.vector_field_similarity,
                    dynamics_similarity: cmp.dynamics_similarity,
                    verdict: cmp.verdict,
                });
            }
        }
    }

    let recovery: Vec<RecoveryRow> = truth
        .iter()
        .filter_map(|t| {
            let a = sim_analyses.iter().find(|a| a.context == t.context)?;
            Some(RecoveryRow {
                context: t.context.clone(),
                parameter: t.parameter,
                true_dim90: t.true_dim90,
                recovered_latent_dim: a.latent_dim,
                recovered_dim90: a.geometry.dim90,
                true_max_real: t.equilibrium_max_real,
                recovered_max_real: a.dynamics.stability.max_real,
                max_real_error: (a.dynamics.stability.max_real - t.equilibrium_max_real).abs(),
                eigenvalue_distance: eigenvalue_distance(
                    &a.dynamics.stability.eigenvalues,
                    &t.eigenvalues,
                ),
                prediction_r2: a.dynamics.metrics.r2,
                spectral_radius: t.spectral_radius,
            })
        })
        .collect();

    fs::create_dir_all(&opts.out)?;
    let sim_summary = summary(&sim_ds);
    let obs_summary = observed_ds.as_ref().map(summary);
    let evidence_level = opts.evidence_level.clone().unwrap_or_else(|| {
        if obs_summary.is_some() {
            "model-vs-observed".into()
        } else {
            "model-simulated".into()
        }
    });
    let payload = ModelToDataJson {
        network: serde_json::to_value(&cfg)?,
        observation: &obs,
        parameter: &opts.param,
        truth: &truth,
        simulated: sim_summary,
        simulated_analyses: &sim_analyses,
        observed: obs_summary,
        observed_analyses: &obs_analyses,
        comparisons: &comparisons,
        recovery: &recovery,
        evidence_level: &evidence_level,
    };
    fs::write(
        opts.out.join("model_to_data.json"),
        serde_json::to_string_pretty(&payload)?,
    )?;

    let mut metrics = BTreeMap::new();
    for r in &recovery {
        metrics.insert(
            format!("recovery.{}.max_real_error", r.context),
            r.max_real_error,
        );
        metrics.insert(
            format!("recovery.{}.eigenvalue_distance", r.context),
            r.eigenvalue_distance,
        );
        metrics.insert(
            format!("recovery.{}.dim_error", r.context),
            (r.recovered_latent_dim as f64 - r.true_dim90 as f64).abs(),
        );
        metrics.insert(
            format!("recovery.{}.selected_dim", r.context),
            r.recovered_latent_dim as f64,
        );
        metrics.insert(
            format!("recovery.{}.true_dim90", r.context),
            r.true_dim90 as f64,
        );
        metrics.insert(
            format!("recovery.{}.true_max_real", r.context),
            r.true_max_real,
        );
        metrics.insert(
            format!("recovery.{}.recovered_max_real", r.context),
            r.recovered_max_real,
        );
        metrics.insert(
            format!("recovery.{}.prediction_r2", r.context),
            r.prediction_r2,
        );
    }
    for c in &comparisons {
        metrics.insert(
            format!("observed__simulated.{}.geometry_similarity", c.context),
            c.geometry_similarity,
        );
        metrics.insert(
            format!("observed__simulated.{}.dynamics_similarity", c.context),
            c.dynamics_similarity,
        );
        metrics.insert(
            format!("observed__simulated.{}.vector_field_similarity", c.context),
            c.vector_field_similarity,
        );
    }
    let record = write_record(
        &opts.out,
        "model_to_data",
        opts.seed,
        json!({
            "network": cfg,
            "parameter": opts.param,
            "contexts": contexts,
            "observation": obs,
            "evidence_level": evidence_level,
            "observed": opts.observed.as_ref().map(|p| p.display().to_string()),
        }),
        metrics,
    )?;

    write_report(
        &opts.out,
        &sim_ds,
        &truth,
        &recovery,
        &comparisons,
        observed_ds.as_ref(),
        &obs,
        &opts.param,
        &evidence_level,
        &record.id,
    )?;
    write_figures(&opts.out, &recovery, &comparisons)?;

    println!("wrote {}", opts.out.join("model_to_data.json").display());
    println!("wrote {}", opts.out.join("report.md").display());
    println!("  record {}", &record.id[..12]);
    for r in &recovery {
        println!(
            "  {}: true dim90 {} / recovered {}; true max Re {:.3} / recovered {:.3}",
            r.context, r.true_dim90, r.recovered_latent_dim, r.true_max_real, r.recovered_max_real
        );
    }
    for c in &comparisons {
        println!(
            "  {} observed vs simulated: geometry {:.2}, dynamics {:.2} -> {}",
            c.context, c.geometry_similarity, c.dynamics_similarity, c.verdict
        );
    }
    Ok(())
}

fn analyze_all(
    prep: &htb_core::PreparedDataset,
    horizon: usize,
    seed: u64,
) -> Result<Vec<ContextAnalysis>> {
    let mut analyses = Vec::new();
    for context in &prep.contexts {
        match analyze_context(prep, context, horizon, seed) {
            Ok(a) => analyses.push(a),
            Err(e) => eprintln!("warning: skipping context `{context}`: {e}"),
        }
    }
    if analyses.is_empty() {
        bail!("no context had enough samples for analysis");
    }
    Ok(analyses)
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

fn context_values(raw: Option<&str>, n: usize) -> Result<Vec<f64>> {
    if let Some(raw) = raw {
        let values: Vec<f64> = raw
            .split(',')
            .map(|s| s.trim().parse::<f64>())
            .collect::<Result<_, _>>()
            .map_err(|_| anyhow::anyhow!("could not parse --context-values `{raw}`"))?;
        if values.is_empty() {
            bail!("--context-values is empty");
        }
        if values.len() == n {
            Ok(values)
        } else if values.len() == 1 {
            Ok(vec![values[0]; n])
        } else {
            bail!(
                "--context-values has {} values but {} contexts are needed",
                values.len(),
                n
            )
        }
    } else if n == 2 {
        Ok(vec![0.8, 1.2])
    } else {
        Ok((0..n).map(|i| 0.8 + 0.4 * i as f64).collect())
    }
}

fn per_context_counts(ds: &Dataset) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for t in &ds.trials {
        *counts.entry(t.context.clone()).or_insert(0) += 1;
    }
    counts
}

fn median_steps(ds: &Dataset) -> usize {
    let mut lengths: Vec<usize> = ds.trials.iter().map(|t| t.rates.len()).collect();
    lengths.sort_unstable();
    lengths.get(lengths.len() / 2).copied().unwrap_or(1).max(2)
}

fn cap_dataset(ds: &Dataset, per_context: usize) -> Dataset {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let trials = ds
        .trials
        .iter()
        .filter(|t| {
            let c = counts.entry(t.context.clone()).or_insert(0);
            *c += 1;
            *c <= per_context
        })
        .cloned()
        .collect();
    Dataset {
        neurons: ds.neurons,
        bin_size: ds.bin_size,
        trials,
    }
}

fn summary(ds: &Dataset) -> DatasetSummary {
    DatasetSummary {
        neurons: ds.neurons,
        bin_size: ds.bin_size,
        n_trials: ds.trials.len(),
        contexts: ds.contexts(),
    }
}

fn eigenvalue_distance(recovered: &[htb_core::Eigenvalue], truth: &[(f64, f64)]) -> f64 {
    if recovered.is_empty() || truth.is_empty() {
        return f64::NAN;
    }
    let mut total = 0.0;
    for z in recovered {
        let best = truth
            .iter()
            .map(|(re, im)| ((z.re - re).powi(2) + (z.im - im).powi(2)).sqrt())
            .fold(f64::INFINITY, f64::min);
        total += best / (1.0 + (z.re * z.re + z.im * z.im).sqrt());
    }
    total / recovered.len() as f64
}

#[allow(clippy::too_many_arguments)]
fn write_report(
    out: &Path,
    sim_ds: &Dataset,
    truth: &[ObservationTruth],
    recovery: &[RecoveryRow],
    comparisons: &[ModelComparison],
    observed: Option<&Dataset>,
    obs: &ObservationConfig,
    param: &str,
    evidence_level: &str,
    record_id: &str,
) -> Result<()> {
    let mut md = String::new();
    let _ = writeln!(md, "# Model-to-data report\n");
    let _ = writeln!(
        md,
        "**Evidence level:** `{evidence_level}`. The simulated side is model-generated; this report does not by itself establish that a biological recording has the same properties.\n"
    );
    let _ = writeln!(
        md,
        "Simulated {} trials per context, {} bins of {:.1} ms, {} observed channels. Record `{}`.\n",
        sim_ds.trials.len() / sim_ds.contexts().len().max(1),
        sim_ds.trials.first().map(|t| t.rates.len()).unwrap_or(0),
        obs.bin_size * 1000.0,
        sim_ds.neurons,
        &record_id[..12]
    );
    let _ = writeln!(md, "## Observation model H\n");
    let _ = writeln!(
        md,
        "Simulated states are projected through a non-negative readout and then sampled as Poisson spike counts. Gain {:.1} Hz, baseline {:.1} Hz, rate noise {:.2}, Poisson = {}.\n",
        obs.gain_hz, obs.baseline_hz, obs.rate_noise, obs.poisson
    );
    let _ = writeln!(md, "## Ground truth vs recovered\n");
    let _ = writeln!(
        md,
        "| context | parameter | spectral radius | true dim90 | selected dim | dim90 (descriptive) | true max Re | recovered max Re | eigenvalue distance | prediction R2 |"
    );
    let _ = writeln!(md, "|---|---|---|---|---|---|---|---|---|---|");
    for r in recovery {
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            r.context,
            f(r.parameter, 3),
            f(r.spectral_radius, 3),
            r.true_dim90,
            r.recovered_latent_dim,
            r.recovered_dim90,
            f(r.true_max_real, 3),
            f(r.recovered_max_real, 3),
            f(r.eigenvalue_distance, 3),
            f(r.prediction_r2, 3)
        );
    }
    let _ = writeln!(md, "\nThe truth is the Jacobian of the Wilson-Cowan network at its tail mean; the recovered value is the linear fit in PCA coordinates. `selected dim` is the parallel-analysis estimate; `dim90` is descriptive and is inflated by independent Poisson noise. A large eigenvalue distance means the observation and reconstruction changed the effective dynamics. For oscillatory or limit-cycle regimes, the equilibrium Jacobian is not the right ground truth: compare oscillation frequency and amplitude instead.\n");

    if let Some(observed) = observed {
        let _ = writeln!(md, "## Observed vs simulated\n");
        let _ = writeln!(
            md,
            "Observed: {} neurons, {} trials, {} contexts. Simulated data were matched to the observed trial count and bin width before comparison.\n",
            observed.neurons,
            observed.trials.len(),
            observed.contexts().len()
        );
        let _ = writeln!(
            md,
            "| context | geometry similarity | eigenvalue similarity | vector-field similarity | composite dynamics | verdict |"
        );
        let _ = writeln!(md, "|---|---|---|---|---|---|");
        for c in comparisons {
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {} | {} |",
                c.context,
                f(c.geometry_similarity, 3),
                f(c.eigenvalue_similarity, 3),
                f(c.vector_field_similarity, 3),
                f(c.dynamics_similarity, 3),
                c.verdict
            );
        }
        let _ = writeln!(md, "\nThis is the model-to-data comparison: `Y_observed` and `H(X_simulated)` are analysed by the same pipeline. A high geometry similarity says the model reproduces the observed latent geometry; a high vector-field similarity says it reproduces the local dynamics. The model was not fitted to the data, so disagreement is informative, not a failure of optimisation.\n");
    } else {
        let _ = writeln!(md, "## No observed dataset\n");
        let _ = writeln!(
            md,
            "This run is a **ground-truth recovery test**, not a model-to-data comparison. It asks whether the observation model and pipeline recover the simulator's latent dimension and Jacobian spectrum. Pass `--observed <csv|json>` to compare against a recording.\n"
        );
    }

    let _ = writeln!(md, "## What this does and does not establish\n");
    let _ = writeln!(
        md,
        "- It establishes that the simulator can be pushed through an observation model into the same data contract as a recording."
    );
    let _ = writeln!(
        md,
        "- It establishes whether the pipeline recovers the simulator's dimension and eigenvalues after Poisson observation."
    );
    let _ = writeln!(
        md,
        "- It does **not** establish that the Wilson-Cowan model is the true generator of any biological recording. That requires held-out trials, perturbation validation and model comparison against alternatives."
    );
    let _ = writeln!(
        md,
        "- The parameter-to-context mapping is a modelling choice. With `--observed`, the same parameter values are assigned to the observed contexts; this is an evaluation, not a fit."
    );
    let _ = writeln!(md, "\nParameter swept: `{param}`.\n");
    let _ = writeln!(md, "Ground-truth rows: {}.\n", truth.len());
    fs::write(out.join("report.md"), md)?;
    Ok(())
}

fn write_figures(
    out: &Path,
    recovery: &[RecoveryRow],
    comparisons: &[ModelComparison],
) -> Result<()> {
    if !recovery.is_empty() {
        let xs: Vec<f64> = recovery.iter().map(|r| r.true_max_real).collect();
        let ys: Vec<f64> = recovery.iter().map(|r| r.recovered_max_real).collect();
        let lo = xs
            .iter()
            .chain(ys.iter())
            .copied()
            .fold(f64::INFINITY, f64::min);
        let hi = xs
            .iter()
            .chain(ys.iter())
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut plot = Plot::new("Recovered vs true max Re(lambda)", "true", "recovered");
        plot.add_line(vec![lo, hi], vec![lo, hi], "identity", "#999999");
        plot.add_dots(xs, ys, "contexts", PALETTE[0]);
        write_svg(&out.join("recovery.svg"), &plot.render())?;
    }
    if !comparisons.is_empty() {
        let xs: Vec<f64> = comparisons.iter().map(|c| c.geometry_similarity).collect();
        let ys: Vec<f64> = comparisons.iter().map(|c| c.dynamics_similarity).collect();
        let mut plot = Plot::new(
            "Observed vs simulated",
            "geometry similarity",
            "dynamics similarity",
        );
        plot.hline(0.75, "#cccccc", 1.0).vline(0.60, "#cccccc", 1.0);
        plot.add_dots(xs, ys, "contexts", PALETTE[1]);
        write_svg(&out.join("model_comparison.svg"), &plot.render())?;
    }
    let mut sections = Vec::new();
    if out.join("recovery.svg").exists() {
        sections.push((
            "Ground-truth recovery".to_string(),
            vec!["recovery.svg".to_string()],
        ));
    }
    if out.join("model_comparison.svg").exists() {
        sections.push((
            "Observed vs simulated".to_string(),
            vec!["model_comparison.svg".to_string()],
        ));
    }
    write_html_index(
        &out.join("index.html"),
        "hack_the_brain model-to-data",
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
