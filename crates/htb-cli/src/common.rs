//! Shared CLI arguments and small output helpers.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Result};
use clap::Args;
use htb_core::{ExperimentRecord, IntegratorConfig, NetworkConfig, NetworkKind};
use nalgebra::DVector;

#[derive(Args, Clone, Debug)]
pub struct NetArgs {
    /// Named preset: classic, stable, ring, hierarchical, random.
    #[arg(long)]
    pub preset: Option<String>,
    /// Network template when no preset is given.
    #[arg(long, default_value = "single_column")]
    pub kind: String,
    /// Number of excitatory/inhibitory pairs.
    #[arg(long)]
    pub n: Option<usize>,
    #[arg(long)]
    pub w_ee: Option<f64>,
    #[arg(long)]
    pub w_ei: Option<f64>,
    #[arg(long)]
    pub w_ie: Option<f64>,
    #[arg(long)]
    pub w_ii: Option<f64>,
    #[arg(long)]
    pub long_range: Option<f64>,
    #[arg(long)]
    pub ring_sigma: Option<f64>,
    #[arg(long)]
    pub density: Option<f64>,
    #[arg(long)]
    pub p_e: Option<f64>,
    #[arg(long)]
    pub p_i: Option<f64>,
    #[arg(long)]
    pub tau_e: Option<f64>,
    #[arg(long)]
    pub tau_i: Option<f64>,
    #[arg(long)]
    pub a_e: Option<f64>,
    #[arg(long)]
    pub theta_e: Option<f64>,
    #[arg(long)]
    pub a_i: Option<f64>,
    #[arg(long)]
    pub theta_i: Option<f64>,
    /// Rescale the connectivity to this spectral radius.
    #[arg(long)]
    pub target_spectral_radius: Option<f64>,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

impl NetArgs {
    pub fn config(&self) -> Result<NetworkConfig> {
        let mut cfg = if let Some(preset) = &self.preset {
            match preset.as_str() {
                "classic" => NetworkConfig::default(),
                "stable" => NetworkConfig::stable_column(),
                "ring" => NetworkConfig::ring(self.n.unwrap_or(6)),
                "hierarchical" => NetworkConfig::hierarchical(self.n.unwrap_or(6)),
                "random" => NetworkConfig::random(self.n.unwrap_or(8), self.seed),
                other => match NetworkKind::parse(other) {
                    Some(kind) => NetworkConfig {
                        kind,
                        n: self.n.unwrap_or(1),
                        ..Default::default()
                    },
                    None => bail!("unknown preset or kind `{other}`"),
                },
            }
        } else {
            match NetworkKind::parse(&self.kind) {
                Some(kind) => NetworkConfig {
                    kind,
                    n: self.n.unwrap_or(if kind == NetworkKind::SingleColumn {
                        1
                    } else {
                        6
                    }),
                    ..Default::default()
                },
                None => bail!("unknown network kind `{}`", self.kind),
            }
        };
        if let Some(v) = self.n {
            cfg.n = v.max(1);
        }
        macro_rules! set {
            ($field:ident) => {
                if let Some(v) = self.$field {
                    cfg.$field = v;
                }
            };
        }
        set!(w_ee);
        set!(w_ei);
        set!(w_ie);
        set!(w_ii);
        set!(long_range);
        set!(ring_sigma);
        set!(density);
        set!(p_e);
        set!(p_i);
        set!(tau_e);
        set!(tau_i);
        set!(a_e);
        set!(theta_e);
        set!(a_i);
        set!(theta_i);
        if let Some(v) = self.target_spectral_radius {
            cfg.target_spectral_radius = if v > 0.0 { Some(v) } else { None };
        }
        Ok(cfg)
    }
}

#[derive(Args, Clone, Debug)]
pub struct SimArgs {
    #[arg(long, default_value_t = 200.0)]
    pub duration: f64,
    #[arg(long, default_value_t = 0.01)]
    pub dt: f64,
    #[arg(long, default_value_t = 0.1)]
    pub sample_dt: f64,
    #[arg(long, default_value_t = 0.0)]
    pub noise: f64,
    /// Initial activity of every population.
    #[arg(long, default_value_t = 0.1)]
    pub init: f64,
    #[arg(long, default_value_t = 0)]
    pub sim_seed: u64,
}

impl SimArgs {
    pub fn integrator(&self) -> IntegratorConfig {
        IntegratorConfig {
            dt: self.dt,
            sample_dt: self.sample_dt,
            noise_sigma: self.noise,
            seed: self.sim_seed,
            clamp: true,
        }
    }

    pub fn initial(&self, dim: usize) -> DVector<f64> {
        DVector::from_element(dim, self.init)
    }
}

/// Mean excitatory activity of a state.
pub fn mean_e(n: usize, state: &DVector<f64>) -> f64 {
    if n == 0 {
        return 0.0;
    }
    state.rows(0, n).iter().sum::<f64>() / n as f64
}

pub fn mean_i(n: usize, state: &DVector<f64>) -> f64 {
    if n == 0 {
        return 0.0;
    }
    state.rows(n, n).iter().sum::<f64>() / n as f64
}

pub fn metrics(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
    pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
}

pub fn print_metrics(metrics: &BTreeMap<String, f64>) {
    for (k, v) in metrics {
        println!("  {k:<28} {v:.6}");
    }
}

pub fn write_record(
    out: &Path,
    name: &str,
    seed: u64,
    config: serde_json::Value,
    metrics: BTreeMap<String, f64>,
) -> Result<ExperimentRecord> {
    let record = ExperimentRecord::new(name, seed, config, metrics);
    record.write(&out.join("record.json"))?;
    Ok(record)
}

impl Default for NetArgs {
    fn default() -> Self {
        Self {
            preset: None,
            kind: "single_column".to_string(),
            n: None,
            w_ee: None,
            w_ei: None,
            w_ie: None,
            w_ii: None,
            long_range: None,
            ring_sigma: None,
            density: None,
            p_e: None,
            p_i: None,
            tau_e: None,
            tau_i: None,
            a_e: None,
            theta_e: None,
            a_i: None,
            theta_i: None,
            target_spectral_radius: None,
            seed: 42,
        }
    }
}

impl NetArgs {
    pub fn from_preset(preset: &str, n: Option<usize>, seed: u64) -> Self {
        Self {
            preset: Some(preset.to_string()),
            n,
            seed,
            ..Default::default()
        }
    }
}

impl Default for SimArgs {
    fn default() -> Self {
        Self {
            duration: 200.0,
            dt: 0.01,
            sample_dt: 0.1,
            noise: 0.0,
            init: 0.1,
            sim_seed: 0,
        }
    }
}

/// Mean excitatory activity at every sample of a trajectory.
pub fn mean_e_series(traj: &htb_core::Trajectory, n: usize) -> Vec<f64> {
    traj.states.iter().map(|s| mean_e(n, s)).collect()
}

pub fn mean_i_series(traj: &htb_core::Trajectory, n: usize) -> Vec<f64> {
    traj.states.iter().map(|s| mean_i(n, s)).collect()
}

/// Standard plot of mean excitatory and inhibitory activity over time.
pub fn activity_plot(traj: &htb_core::Trajectory, n: usize, title: &str) -> htb_core::Plot {
    let mut plot = htb_core::Plot::new(title, "time", "mean activity");
    plot.add_line(
        traj.t.clone(),
        mean_e_series(traj, n),
        "mean E",
        htb_core::PALETTE[0],
    );
    plot.add_line(
        traj.t.clone(),
        mean_i_series(traj, n),
        "mean I",
        htb_core::PALETTE[1],
    );
    plot
}

/// Estimate the dominant oscillation period from upward mean crossings.
pub fn estimate_period(series: &[f64], dt: f64) -> f64 {
    if series.len() < 4 {
        return -1.0;
    }
    let mean = series.iter().sum::<f64>() / series.len() as f64;
    let mut crossings = Vec::new();
    for i in 1..series.len() {
        if series[i - 1] < mean && series[i] >= mean {
            crossings.push(i as f64 * dt);
        }
    }
    if crossings.len() < 2 {
        return -1.0;
    }
    let mut total = 0.0;
    let mut count = 0;
    for w in crossings.windows(2) {
        total += w[1] - w[0];
        count += 1;
    }
    if count == 0 {
        -1.0
    } else {
        total / count as f64
    }
}

/// Evenly spaced subset of at most `max` states.
pub fn subsample(states: &[DVector<f64>], max: usize) -> Vec<DVector<f64>> {
    if states.len() <= max || max == 0 {
        return states.to_vec();
    }
    let step = states.len() as f64 / max as f64;
    (0..max)
        .map(|i| states[((i as f64) * step) as usize].clone())
        .collect()
}

/// Histogram with `bins` equal-width bins. Returns bin centres and counts.
pub fn histogram(values: &[f64], bins: usize) -> (Vec<f64>, Vec<f64>) {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() || bins == 0 {
        return (Vec::new(), Vec::new());
    }
    let lo = finite.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = finite.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let span = (hi - lo).max(1e-12);
    let mut counts = vec![0.0; bins];
    for v in &finite {
        let mut idx = (((v - lo) / span) * bins as f64).floor() as isize;
        if idx < 0 {
            idx = 0;
        }
        if idx >= bins as isize {
            idx = bins as isize - 1;
        }
        counts[idx as usize] += 1.0;
    }
    let centers = (0..bins)
        .map(|i| lo + span * (i as f64 + 0.5) / bins as f64)
        .collect();
    (centers, counts)
}
