//! High-level analyses built on the model, integrator and manifold engine:
//! perturbation responses, parameter sensitivity and connectivity comparison.

use std::collections::BTreeMap;

use nalgebra::DVector;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bifurcation::Parameter;
use crate::equilibrium::newton;
use crate::integrate::{simulate, IntegratorConfig, Trajectory};
use crate::manifold::{self, LocalGeometrySummary, Pca};
use crate::network::{ConnectivityMetrics, Network, NetworkConfig};
use crate::stability::{analyze, StabilityReport};
use crate::stats;
use crate::stimulus::{Stimulus, StimulusTrain};

/// Metrics describing the response to a controlled perturbation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PerturbationMetrics {
    pub peak_deviation: f64,
    pub recovery_time: f64,
    pub response_participation_ratio: f64,
    pub response_top_component_fraction: f64,
    pub baseline_norm: f64,
    pub relative_peak: f64,
}

/// Run a baseline to steady state, apply a pulse, and summarize the response.
pub fn perturbation_response(
    net: &Network,
    x0: &DVector<f64>,
    settle_time: f64,
    record_time: f64,
    icfg: &IntegratorConfig,
    stimulus: &Stimulus,
) -> (DVector<f64>, Trajectory, PerturbationMetrics) {
    let baseline = simulate(net, x0, settle_time, icfg, None);
    let x_ss = baseline.final_state();
    let train = StimulusTrain::new(vec![stimulus.clone()]);
    let post = simulate(net, &x_ss, record_time, icfg, Some(&train));

    let deviations: Vec<DVector<f64>> = post.states.iter().map(|s| s - &x_ss).collect();
    let peak = deviations.iter().map(|d| d.norm()).fold(0.0, f64::max);
    let threshold = 0.05 * peak.max(1e-12);
    let mut last_above: Option<usize> = None;
    for (i, d) in deviations.iter().enumerate() {
        if d.norm() >= threshold {
            last_above = Some(i);
        }
    }
    let recovery_time = match last_above {
        Some(i) if i + 1 < post.t.len() => post.t[i + 1],
        Some(_) => *post.t.last().unwrap_or(&0.0),
        None => 0.0,
    };

    let (response_pr, top_fraction) = if deviations.len() > 2 {
        let p = manifold::pca(&deviations);
        (
            p.participation_ratio(),
            p.explained_variance_ratio.first().copied().unwrap_or(0.0),
        )
    } else {
        (0.0, 0.0)
    };

    let metrics = PerturbationMetrics {
        peak_deviation: peak,
        recovery_time,
        response_participation_ratio: response_pr,
        response_top_component_fraction: top_fraction,
        baseline_norm: x_ss.norm(),
        relative_peak: peak / (x_ss.norm() + 1e-12),
    };
    (x_ss, post, metrics)
}

/// Metrics collected along a one-parameter sensitivity scan.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SensitivityPoint {
    pub param: f64,
    pub metrics: BTreeMap<String, f64>,
}

/// One-at-a-time parameter scan. Each point integrates a fixed-duration trial
/// and reports equilibrium stability and population statistics.
pub fn sensitivity_scan(
    cfg: &NetworkConfig,
    parameter: Parameter,
    values: &[f64],
    icfg: &IntegratorConfig,
    duration: f64,
) -> Vec<SensitivityPoint> {
    let x0 = DVector::from_element(cfg.dim(), 0.1);
    let out: Vec<SensitivityPoint> = values
        .par_iter()
        .map(|&value| {
            let mut local = cfg.clone();
            parameter.set(&mut local, value);
            let net = Network::from_config(&local);
            let traj = simulate(&net, &x0, duration, icfg, None);
            let tail = traj.tail_mean(0.2);
            let e_mean = {
                let (e, _) = net.activity(&tail);
                e_mean_of(&e)
            };
            let e_series: Vec<f64> = traj
                .states
                .iter()
                .rev()
                .take((traj.len() / 5).max(2))
                .map(|s| {
                    let (e, _) = net.activity(s);
                    e_mean_of(&e)
                })
                .collect();
            let amplitude = stats::std_dev(&e_series);
            let dim = if traj.len() > 5 {
                manifold::pca(&traj.states).participation_ratio()
            } else {
                0.0
            };
            let (max_real, stable) = match newton(&net, &tail, 1e-9, 100) {
                Some(eq) => {
                    let rep = analyze(&net, &eq.as_vector());
                    (rep.max_real, if rep.stable { 1.0 } else { 0.0 })
                }
                None => (f64::NAN, 0.0),
            };
            let mut metrics = BTreeMap::new();
            metrics.insert("mean_e".to_string(), e_mean);
            metrics.insert("oscillation_amplitude".to_string(), amplitude);
            metrics.insert("max_real_eigenvalue".to_string(), max_real);
            metrics.insert("stable".to_string(), stable);
            metrics.insert("participation_ratio".to_string(), dim);
            metrics.insert(
                "spectral_radius".to_string(),
                net.connectivity_metrics().spectral_radius,
            );
            SensitivityPoint {
                param: value,
                metrics,
            }
        })
        .collect();
    out
}

pub fn e_mean_of(e: &DVector<f64>) -> f64 {
    if e.is_empty() {
        0.0
    } else {
        e.iter().sum::<f64>() / e.len() as f64
    }
}

/// Summary of a sampled manifold.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManifoldSummary {
    pub n_samples: usize,
    pub n_features: usize,
    pub participation_ratio: f64,
    pub dim_90: usize,
    pub dim_95: usize,
    pub top_explained_fraction: f64,
    pub local: LocalGeometrySummary,
}

pub fn summarize_manifold(
    states: &[DVector<f64>],
    knn: usize,
    tangent_dim: usize,
) -> ManifoldSummary {
    let p: Pca = manifold::pca(states);
    let geo = manifold::local_geometry(states, knn, tangent_dim);
    ManifoldSummary {
        n_samples: p.n_samples,
        n_features: p.n_features,
        participation_ratio: p.participation_ratio(),
        dim_90: p.dim_for(0.9),
        dim_95: p.dim_for(0.95),
        top_explained_fraction: p.explained_variance_ratio.first().copied().unwrap_or(0.0),
        local: LocalGeometrySummary::from_geometry(&geo),
    }
}

/// Sample the manifold of steady-state population responses to a family of
/// spatially patterned inputs. Each trial uses an independent random spatial
/// pattern and initial condition, which probes the task manifold rather than a
/// single attractor.
pub fn sample_manifold(
    net: &Network,
    seed: u64,
    n_trials: usize,
    duration: f64,
    icfg: &IntegratorConfig,
    input_amplitude: f64,
) -> Vec<DVector<f64>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut states = Vec::with_capacity(n_trials);
    let mut local_net = net.clone();
    for _ in 0..n_trials {
        let x0 = DVector::from_fn(net.dim(), |_, _| rng.gen_range(0.0..0.3));
        let white: Vec<f64> = (0..net.n).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let pattern = smooth_pattern(&white, 1.5);
        for i in 0..net.n {
            local_net.p_e[i] = net.p_e[i] + input_amplitude * pattern[i];
            local_net.p_i[i] = net.p_i[i];
        }
        let traj = simulate(&local_net, &x0, duration, icfg, None);
        states.push(traj.tail_mean(0.1));
    }
    states
}

/// Circularly smooth a white-noise pattern with a Gaussian kernel, producing a
/// spatially correlated field on the population ring.
fn smooth_pattern(white: &[f64], sigma: f64) -> Vec<f64> {
    let n = white.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0; n];
    let mut max_abs: f64 = 0.0;
    for (i, out_i) in out.iter_mut().enumerate() {
        let mut acc = 0.0;
        let mut wsum = 0.0;
        for (j, white_j) in white.iter().enumerate() {
            let delta = (i as isize - j as isize).unsigned_abs();
            let dist = delta.min(n - delta) as f64;
            let w = (-(dist * dist) / (2.0 * sigma * sigma)).exp();
            acc += w * white_j;
            wsum += w;
        }
        *out_i = acc / wsum;
        max_abs = max_abs.max(out_i.abs());
    }
    if max_abs > 1e-12 {
        for v in &mut out {
            *v /= max_abs;
        }
    }
    out
}

/// Full characterization of one connectivity configuration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConnectivityReport {
    pub name: String,
    pub kind: String,
    pub n: usize,
    pub connectivity: ConnectivityMetrics,
    pub equilibrium_found: bool,
    pub equilibrium: Option<Vec<f64>>,
    pub stability: Option<StabilityReport>,
    pub mean_e: f64,
    pub oscillation_amplitude: f64,
    pub manifold: Option<ManifoldSummary>,
    pub transient_dimension: f64,
}

/// Run the standard characterization pipeline for a configuration.
pub fn characterize(
    name: &str,
    cfg: &NetworkConfig,
    seed: u64,
    duration: f64,
    n_trials: usize,
    icfg: &IntegratorConfig,
    input_amplitude: f64,
) -> ConnectivityReport {
    let net = Network::from_config(cfg);
    let x0 = DVector::from_element(net.dim(), 0.1);
    let traj = simulate(&net, &x0, duration, icfg, None);
    let tail = traj.tail_mean(0.2);
    let (e_tail, _) = net.activity(&tail);
    let e_series: Vec<f64> = traj
        .states
        .iter()
        .rev()
        .take((traj.len() / 5).max(2))
        .map(|s| {
            let (e, _) = net.activity(s);
            e_mean_of(&e)
        })
        .collect();
    let (equilibrium, stability) = match newton(&net, &tail, 1e-9, 200) {
        Some(eq) => {
            let v = eq.as_vector();
            let rep = analyze(&net, &v);
            (Some(v.iter().copied().collect::<Vec<_>>()), Some(rep))
        }
        None => (None, None),
    };
    let states = sample_manifold(&net, seed, n_trials, duration, icfg, input_amplitude);
    let manifold = if states.len() > 10 {
        Some(summarize_manifold(&states, 12, 2.min(net.dim())))
    } else {
        None
    };
    let transient_dimension = manifold::pca(&traj.states).participation_ratio();
    ConnectivityReport {
        name: name.to_string(),
        kind: cfg.kind.as_str().to_string(),
        n: net.n,
        connectivity: net.connectivity_metrics(),
        equilibrium_found: equilibrium.is_some(),
        equilibrium,
        stability,
        mean_e: e_mean_of(&e_tail),
        oscillation_amplitude: stats::std_dev(&e_series),
        manifold,
        transient_dimension,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perturbation_produces_a_response_that_recovers() {
        let net = Network::from_config(&NetworkConfig::stable_column());
        let x0 = DVector::from_vec(vec![0.1, 0.05]);
        let stim = Stimulus {
            onset: 20.0,
            duration: 4.0,
            amplitude: 5.0,
            ..Default::default()
        };
        let (_, _, m) =
            perturbation_response(&net, &x0, 200.0, 200.0, &IntegratorConfig::default(), &stim);
        assert!(m.peak_deviation > 1e-3, "peak={}", m.peak_deviation);
        assert!(m.recovery_time > 20.0);
        assert!(m.recovery_time <= 200.0);
        assert!(m.response_participation_ratio >= 1.0);
    }

    #[test]
    fn sensitivity_scan_returns_one_row_per_value() {
        let cfg = NetworkConfig::stable_column();
        let values = vec![0.2, 0.4, 0.6];
        let rows = sensitivity_scan(
            &cfg,
            Parameter::Pe,
            &values,
            &IntegratorConfig::default(),
            60.0,
        );
        assert_eq!(rows.len(), 3);
        assert!(rows[0].metrics["mean_e"].is_finite());
    }

    #[test]
    fn manifold_sampling_is_deterministic_for_a_seed() {
        let net = Network::from_config(&NetworkConfig::ring(4));
        let icfg = IntegratorConfig::default();
        let a = sample_manifold(&net, 5, 3, 30.0, &icfg, 0.6);
        let b = sample_manifold(&net, 5, 3, 30.0, &icfg, 0.6);
        assert_eq!(a.len(), b.len());
        assert_eq!(a[0], b[0]);
    }
}
