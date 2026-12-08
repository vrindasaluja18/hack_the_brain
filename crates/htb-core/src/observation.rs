//! Observation model `H`: map Wilson-Cowan population states to the kind of
//! signal an experiment records.
//!
//! A simulated state is a vector of excitatory and inhibitory population
//! activities. A recording is a set of spike counts (or rates) on observed
//! channels. The bridge is a non-negative readout matrix followed by a
//! Poisson (or Gaussian) observation model.

use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal, Poisson};
use serde::{Deserialize, Serialize};

use crate::data::{DataResult, Dataset, Trial};
use crate::integrate::{simulate, IntegratorConfig, Trajectory};
use crate::manifold::pca_from_matrix;
use crate::network::{complex_eigenvalues, Network, NetworkConfig};

/// Parameters of the observation model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObservationConfig {
    /// Bin width in seconds.
    pub bin_size: f64,
    /// Number of observed channels; 0 means one channel per state dimension.
    pub n_observed: usize,
    pub readout_seed: u64,
    /// Hz per unit of readout activity.
    pub gain_hz: f64,
    /// Baseline firing rate in Hz.
    pub baseline_hz: f64,
    pub poisson: bool,
    /// Multiplicative rate noise (0 disables).
    pub rate_noise: f64,
}

impl Default for ObservationConfig {
    fn default() -> Self {
        Self {
            bin_size: 0.05,
            n_observed: 0,
            readout_seed: 7,
            gain_hz: 100.0,
            baseline_hz: 2.0,
            poisson: true,
            rate_noise: 0.05,
        }
    }
}

/// A non-negative linear map from population states to observed channels.
#[derive(Clone, Debug)]
pub struct Readout {
    pub matrix: DMatrix<f64>,
}

impl Readout {
    pub fn new(state_dim: usize, n_observed: usize, seed: u64) -> Self {
        let n_observed = if n_observed == 0 {
            state_dim
        } else {
            n_observed
        };
        if n_observed == state_dim {
            return Self {
                matrix: DMatrix::identity(state_dim, state_dim),
            };
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let mut matrix = DMatrix::zeros(n_observed, state_dim);
        for i in 0..n_observed {
            let row: Vec<f64> = (0..state_dim)
                .map(|_| {
                    let v: f64 = normal.sample(&mut rng);
                    v.abs() + 1e-6
                })
                .collect();
            let total: f64 = row.iter().sum();
            for j in 0..state_dim {
                matrix[(i, j)] = row[j] / total;
            }
        }
        Self { matrix }
    }

    pub fn project(&self, state: &DVector<f64>) -> DVector<f64> {
        &self.matrix * state
    }
}

/// Ground truth retained from the simulator for model-to-data checks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObservationTruth {
    pub context: String,
    pub parameter: f64,
    pub n_states: usize,
    pub n_observed: usize,
    pub spectral_radius: f64,
    pub true_dim90: usize,
    pub equilibrium_max_real: f64,
    pub eigenvalues: Vec<(f64, f64)>,
}

/// One model context: a name and the value of the swept parameter.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelContext {
    pub name: String,
    pub value: f64,
}

fn set_param(cfg: &mut NetworkConfig, param: &str, value: f64) -> DataResult<()> {
    match param {
        "p_e" => cfg.p_e = value,
        "p_i" => cfg.p_i = value,
        "w_ee" => cfg.w_ee = value,
        "w_ei" => cfg.w_ei = value,
        "w_ie" => cfg.w_ie = value,
        "w_ii" => cfg.w_ii = value,
        "long_range" => cfg.long_range = value,
        "tau_e" => cfg.tau_e = value,
        "tau_i" => cfg.tau_i = value,
        other => return Err(format!("unsupported context parameter `{other}`")),
    }
    Ok(())
}

/// Apply the observation model to one trajectory.
pub fn observe_trajectory(
    traj: &Trajectory,
    readout: &Readout,
    cfg: &ObservationConfig,
    trial_id: &str,
    context: &str,
    seed: u64,
) -> Trial {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let mut rates = Vec::with_capacity(traj.len());
    let mut behavior = Vec::with_capacity(traj.len());
    for state in &traj.states {
        let projected = readout.project(state);
        let mut row = Vec::with_capacity(projected.len());
        for x in projected.iter() {
            let mut rate = cfg.baseline_hz + cfg.gain_hz * x.max(0.0);
            if cfg.rate_noise > 0.0 {
                rate *= (1.0 + cfg.rate_noise * normal.sample(&mut rng)).max(0.0);
            }
            let count = if cfg.poisson {
                let lambda = (rate * cfg.bin_size).max(1e-6);
                Poisson::new(lambda).unwrap().sample(&mut rng)
            } else {
                (rate * cfg.bin_size + normal.sample(&mut rng)).max(0.0)
            };
            row.push(count);
        }
        rates.push(row);
        let n = state.len() / 2;
        let mean_e = if n > 0 {
            state.rows(0, n).iter().sum::<f64>() / n as f64
        } else {
            0.0
        };
        let mean_i = if n > 0 {
            state.rows(n, n).iter().sum::<f64>() / n as f64
        } else {
            0.0
        };
        behavior.push(vec![mean_e, mean_i]);
    }
    let input = vec![0.0; rates.len()];
    Trial {
        id: trial_id.to_string(),
        context: context.to_string(),
        rates,
        behavior,
        input,
    }
}

/// Simulate one network context and observe it through `H`.
pub fn simulate_observed_dataset(
    cfg: &NetworkConfig,
    param: &str,
    contexts: &[ModelContext],
    trials: usize,
    time_steps: usize,
    obs: &ObservationConfig,
    seed: u64,
) -> DataResult<(Dataset, Vec<ObservationTruth>)> {
    if contexts.is_empty() {
        return Err("at least one model context is required".into());
    }
    if trials == 0 || time_steps < 2 {
        return Err("trials and time_steps must be positive".into());
    }
    let mut all_trials = Vec::new();
    let mut truths = Vec::new();
    let mut n_observed = 0usize;
    for (ci, context) in contexts.iter().enumerate() {
        let mut local = cfg.clone();
        set_param(&mut local, param, context.value)?;
        let net = Network::from_config(&local);
        let state_dim = net.dim();
        n_observed = if obs.n_observed == 0 {
            state_dim
        } else {
            obs.n_observed
        };
        let readout = Readout::new(state_dim, n_observed, obs.readout_seed + ci as u64);
        let dt = (obs.bin_size / 10.0).clamp(1e-4, 0.01);
        let icfg = IntegratorConfig {
            dt,
            sample_dt: obs.bin_size,
            noise_sigma: 0.0,
            seed,
            clamp: true,
        };
        let mut context_states = Vec::new();
        for ti in 0..trials {
            let mut rng = StdRng::seed_from_u64(seed + ci as u64 * 10_000 + ti as u64);
            let x0 = DVector::from_fn(state_dim, |_, _| 0.05 + 0.10 * rng.gen::<f64>());
            let traj = simulate(&net, &x0, time_steps as f64 * obs.bin_size, &icfg, None);
            let mut traj = traj;
            traj.t.truncate(time_steps);
            traj.states.truncate(time_steps);
            context_states.extend(traj.states.iter().cloned());
            let trial = observe_trajectory(
                &traj,
                &readout,
                obs,
                &format!("{}-{:03}", context.name, ti),
                &context.name,
                seed + ci as u64 * 10_000 + ti as u64,
            );
            all_trials.push(trial);
        }
        let tail = if context_states.is_empty() {
            DVector::zeros(state_dim)
        } else {
            let start = context_states.len() * 4 / 5;
            let mut acc = DVector::zeros(state_dim);
            for s in &context_states[start..] {
                acc += s;
            }
            acc / (context_states.len() - start) as f64
        };
        let jac = net.jacobian(&tail);
        let eigenvalues = complex_eigenvalues(&jac)
            .into_iter()
            .map(|z| (z.re, z.im))
            .collect::<Vec<_>>();
        let max_real = eigenvalues
            .iter()
            .map(|(re, _)| *re)
            .fold(f64::NEG_INFINITY, f64::max);
        let state_matrix =
            DMatrix::from_fn(context_states.len(), state_dim, |i, j| context_states[i][j]);
        let pca = pca_from_matrix(&state_matrix);
        truths.push(ObservationTruth {
            context: context.name.clone(),
            parameter: context.value,
            n_states: state_dim,
            n_observed,
            spectral_radius: net.connectivity_metrics().spectral_radius,
            true_dim90: pca.dim_for(0.90),
            equilibrium_max_real: max_real,
            eigenvalues,
        });
    }
    let dataset = Dataset {
        neurons: n_observed,
        bin_size: obs.bin_size,
        trials: all_trials,
    };
    dataset.validate()?;
    Ok((dataset, truths))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readout_with_equal_widths_is_identity() {
        let r = Readout::new(4, 4, 1);
        let x = DVector::from_row_slice(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(r.project(&x), x);
    }

    #[test]
    fn observation_bridge_produces_a_valid_dataset_and_truth() {
        let cfg = NetworkConfig::ring(6);
        let contexts = vec![
            ModelContext {
                name: "low".into(),
                value: 0.8,
            },
            ModelContext {
                name: "high".into(),
                value: 1.2,
            },
        ];
        let obs = ObservationConfig {
            bin_size: 0.05,
            n_observed: 12,
            ..Default::default()
        };
        let (ds, truth) =
            simulate_observed_dataset(&cfg, "p_e", &contexts, 6, 80, &obs, 42).unwrap();
        assert_eq!(ds.neurons, 12);
        assert_eq!(ds.trials.len(), 12);
        assert_eq!(ds.contexts(), vec!["high".to_string(), "low".to_string()]);
        assert_eq!(truth.len(), 2);
        assert!(truth.iter().all(|t| t.true_dim90 >= 1));
        assert!(ds
            .trials
            .iter()
            .flat_map(|t| t.rates.iter().flatten())
            .all(|v| v.is_finite() && *v >= 0.0));
    }
}
