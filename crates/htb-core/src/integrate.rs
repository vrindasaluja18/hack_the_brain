//! Numerical integration of Wilson-Cowan networks.
//!
//! Deterministic integration uses classical fourth-order Runge-Kutta.
//! Optional additive noise uses an Euler-Maruyama step.

use nalgebra::DVector;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

use crate::network::Network;
use crate::stimulus::StimulusTrain;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntegratorConfig {
    /// Integration step.
    pub dt: f64,
    /// Interval between stored samples.
    pub sample_dt: f64,
    /// Standard deviation of additive Gaussian noise (0 disables noise).
    pub noise_sigma: f64,
    pub seed: u64,
    /// Keep states inside the biological range [0, 1].
    pub clamp: bool,
}

impl Default for IntegratorConfig {
    fn default() -> Self {
        Self {
            dt: 0.01,
            sample_dt: 0.1,
            noise_sigma: 0.0,
            seed: 0,
            clamp: true,
        }
    }
}

/// A sampled trajectory. `states[i]` is the population state at `t[i]`.
#[derive(Clone, Debug)]
pub struct Trajectory {
    pub t: Vec<f64>,
    pub states: Vec<DVector<f64>>,
}

impl Trajectory {
    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    pub fn dim(&self) -> usize {
        self.states.first().map(|s| s.len()).unwrap_or(0)
    }

    pub fn final_state(&self) -> DVector<f64> {
        self.states
            .last()
            .cloned()
            .unwrap_or_else(|| DVector::zeros(self.dim()))
    }

    /// State matrix with one row per sample and one column per dimension.
    pub fn to_matrix(&self) -> nalgebra::DMatrix<f64> {
        let t = self.len();
        let d = self.dim();
        let mut m = nalgebra::DMatrix::zeros(t, d);
        for (i, s) in self.states.iter().enumerate() {
            for j in 0..d {
                m[(i, j)] = s[j];
            }
        }
        m
    }

    /// Mean state over the last `fraction` of the trajectory.
    pub fn tail_mean(&self, fraction: f64) -> DVector<f64> {
        if self.states.is_empty() {
            return DVector::zeros(self.dim());
        }
        let start = ((1.0 - fraction.clamp(0.0, 1.0)) * self.len() as f64).floor() as usize;
        let start = start.min(self.len() - 1);
        let tail = &self.states[start..];
        let mut acc = DVector::zeros(self.dim());
        for s in tail {
            acc += s;
        }
        acc / tail.len() as f64
    }

    /// Peak absolute deviation from a reference state over the trajectory.
    pub fn max_deviation(&self, reference: &DVector<f64>) -> f64 {
        self.states
            .iter()
            .map(|s| (s - reference).norm())
            .fold(0.0, f64::max)
    }
}

fn rk4_step<F>(net: &Network, x: &DVector<f64>, t: f64, dt: f64, drive: &F) -> DVector<f64>
where
    F: Fn(f64) -> DVector<f64>,
{
    let k1 = net.deriv(x, Some(&drive(t)));
    let k2 = net.deriv(&(x + &k1 * (dt / 2.0)), Some(&drive(t + dt / 2.0)));
    let k3 = net.deriv(&(x + &k2 * (dt / 2.0)), Some(&drive(t + dt / 2.0)));
    let k4 = net.deriv(&(x + &k3 * dt), Some(&drive(t + dt)));
    x + (k1 + 2.0 * k2 + 2.0 * k3 + k4) * (dt / 6.0)
}

fn clamp_state(x: &mut DVector<f64>) {
    for v in x.iter_mut() {
        *v = v.clamp(0.0, 1.0);
    }
}

/// Integrate `net` from `x0` over `[0, t_end]`.
pub fn simulate(
    net: &Network,
    x0: &DVector<f64>,
    t_end: f64,
    cfg: &IntegratorConfig,
    stimuli: Option<&StimulusTrain>,
) -> Trajectory {
    assert_eq!(x0.len(), net.dim(), "initial state has wrong dimension");
    assert!(cfg.dt > 0.0 && t_end >= 0.0);
    let n = net.n;
    let drive = |t: f64| -> DVector<f64> {
        stimuli
            .map(|s| s.drive(t, n))
            .unwrap_or_else(|| DVector::zeros(2 * n))
    };
    let sample_every = ((cfg.sample_dt / cfg.dt).round() as usize).max(1);
    let steps = (t_end / cfg.dt).ceil() as usize;

    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let normal = Normal::new(0.0, 1.0).expect("valid normal");

    let mut x = x0.clone();
    let mut t = 0.0;
    let mut traj = Trajectory {
        t: vec![0.0],
        states: vec![x.clone()],
    };
    for step in 1..=steps {
        let t_next = (step as f64) * cfg.dt;
        let dt = (t_next - t).min(cfg.dt);
        if cfg.noise_sigma > 0.0 {
            let f = net.deriv(&x, Some(&drive(t)));
            let noise = DVector::from_fn(x.len(), |_, _| normal.sample(&mut rng));
            x += f * dt + noise * (cfg.noise_sigma * dt.sqrt());
        } else {
            x = rk4_step(net, &x, t, dt, &drive);
        }
        if cfg.clamp {
            clamp_state(&mut x);
        }
        t = t_next;
        if step % sample_every == 0 || step == steps {
            traj.t.push(t);
            traj.states.push(x.clone());
        }
    }
    traj
}

/// Integrate until `t_end` and return only the final state.
pub fn settle(
    net: &Network,
    x0: &DVector<f64>,
    t_end: f64,
    cfg: &IntegratorConfig,
) -> DVector<f64> {
    simulate(net, x0, t_end, cfg, None).final_state()
}

/// Run a baseline to a steady state, then apply a stimulus train and record
/// the response. Returns `(baseline_state, trajectory)` where the trajectory
/// starts at the perturbation onset.
pub fn perturb(
    net: &Network,
    x0: &DVector<f64>,
    settle_time: f64,
    record_time: f64,
    cfg: &IntegratorConfig,
    stimuli: &StimulusTrain,
) -> (DVector<f64>, Trajectory) {
    let baseline = simulate(net, x0, settle_time, cfg, None);
    let x_ss = baseline.final_state();
    let mut post = cfg.clone();
    post.seed = cfg.seed.wrapping_add(1);
    let traj = simulate(net, &x_ss, record_time, &post, Some(stimuli));
    (x_ss, traj)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::NetworkConfig;

    #[test]
    fn deterministic_reproducibility() {
        let net = Network::from_config(&NetworkConfig::stable_column());
        let x0 = DVector::from_vec(vec![0.1, 0.05]);
        let cfg = IntegratorConfig::default();
        let a = simulate(&net, &x0, 20.0, &cfg, None);
        let b = simulate(&net, &x0, 20.0, &cfg, None);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.states.iter().zip(b.states.iter()) {
            assert_eq!(x, y);
        }
    }

    #[test]
    fn states_stay_in_biological_range() {
        let net = Network::from_config(&NetworkConfig::default());
        let x0 = DVector::from_vec(vec![0.2, 0.2]);
        let cfg = IntegratorConfig::default();
        let traj = simulate(&net, &x0, 50.0, &cfg, None);
        for s in &traj.states {
            for v in s.iter() {
                assert!(*v >= -1e-9 && *v <= 1.0 + 1e-9, "v={v}");
            }
        }
    }

    #[test]
    fn zero_input_quiescent_state_stays_quiescent() {
        let cfg = NetworkConfig {
            p_e: 0.0,
            p_i: 0.0,
            ..Default::default()
        };
        let net = Network::from_config(&cfg);
        let x0 = DVector::zeros(2);
        let traj = simulate(&net, &x0, 10.0, &IntegratorConfig::default(), None);
        assert!(traj.final_state().norm() < 1e-12);
    }

    #[test]
    fn rk4_converges_to_stable_equilibrium() {
        let net = Network::from_config(&NetworkConfig::stable_column());
        let x0 = DVector::from_vec(vec![0.05, 0.05]);
        let traj = simulate(&net, &x0, 400.0, &IntegratorConfig::default(), None);
        let tail = traj.tail_mean(0.2);
        let drift = (&traj.final_state() - &tail).norm();
        assert!(drift < 1e-3, "drift={drift}");
    }
}
