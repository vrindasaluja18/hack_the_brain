//! Wilson-Cowan population networks: configuration, connectivity templates,
//! right-hand side and analytic Jacobian.

use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

use crate::sigmoid::{sigmoid, sigmoid_deriv};

/// Anatomical template used to build the connectivity matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetworkKind {
    /// A single excitatory/inhibitory pair (the classic Wilson-Cowan column).
    SingleColumn,
    /// `n` columns on a ring with distance-dependent long-range excitation.
    Ring,
    /// `n` columns arranged in a three-level feed-forward/feedback hierarchy.
    Hierarchical,
    /// `n` columns with sparse, sign-structured random connectivity.
    Random,
}

impl NetworkKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "single" | "single_column" | "column" => Some(Self::SingleColumn),
            "ring" => Some(Self::Ring),
            "hierarchical" | "hierarchy" => Some(Self::Hierarchical),
            "random" => Some(Self::Random),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SingleColumn => "single_column",
            Self::Ring => "ring",
            Self::Hierarchical => "hierarchical",
            Self::Random => "random",
        }
    }
}

/// Serializable description of a network and its local dynamics.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NetworkConfig {
    pub kind: NetworkKind,
    /// Number of excitatory/inhibitory pairs (columns).
    pub n: usize,
    pub w_ee: f64,
    pub w_ei: f64,
    pub w_ie: f64,
    pub w_ii: f64,
    /// Long-range E->E gain for ring / hierarchical templates.
    pub long_range: f64,
    /// Spatial width of the ring template.
    pub ring_sigma: f64,
    /// Fraction of non-zero long-range connections in the random template.
    pub density: f64,
    pub random_seed: u64,
    /// If set, the connectivity is rescaled so its spectral radius equals this.
    pub target_spectral_radius: Option<f64>,
    pub tau_e: f64,
    pub tau_i: f64,
    pub a_e: f64,
    pub theta_e: f64,
    pub a_i: f64,
    pub theta_i: f64,
    /// Constant excitatory and inhibitory background input.
    pub p_e: f64,
    pub p_i: f64,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        // Classic Wilson & Cowan (1972) column, which produces a limit cycle.
        Self {
            kind: NetworkKind::SingleColumn,
            n: 1,
            w_ee: 16.0,
            w_ei: 12.0,
            w_ie: 15.0,
            w_ii: 3.0,
            long_range: 0.0,
            ring_sigma: 1.5,
            density: 0.5,
            random_seed: 42,
            target_spectral_radius: None,
            tau_e: 1.0,
            tau_i: 2.0,
            a_e: 1.3,
            theta_e: 4.0,
            a_i: 2.0,
            theta_i: 3.7,
            p_e: 2.0,
            p_i: 0.0,
        }
    }
}

impl NetworkConfig {
    /// Single column with a stable equilibrium (weak recurrent excitation).
    pub fn stable_column() -> Self {
        Self {
            w_ee: 8.0,
            w_ei: 10.0,
            w_ie: 8.0,
            w_ii: 2.0,
            p_e: 0.6,
            ..Default::default()
        }
    }

    /// Ring of `n` columns with long-range excitation.
    pub fn ring(n: usize) -> Self {
        Self {
            kind: NetworkKind::Ring,
            n: n.max(1),
            w_ee: 6.0,
            w_ei: 8.0,
            w_ie: 6.0,
            w_ii: 2.0,
            long_range: 2.0,
            ring_sigma: 1.5,
            p_e: 0.8,
            ..Default::default()
        }
    }

    /// Three-level feed-forward chain of `n` columns.
    pub fn hierarchical(n: usize) -> Self {
        Self {
            kind: NetworkKind::Hierarchical,
            n: n.max(3),
            w_ee: 5.0,
            w_ei: 8.0,
            w_ie: 6.0,
            w_ii: 2.0,
            long_range: 2.5,
            p_e: 0.9,
            ..Default::default()
        }
    }

    /// Sparse random network of `n` columns.
    pub fn random(n: usize, seed: u64) -> Self {
        Self {
            kind: NetworkKind::Random,
            n: n.max(2),
            w_ee: 5.0,
            w_ei: 7.0,
            w_ie: 5.0,
            w_ii: 2.0,
            density: 0.35,
            random_seed: seed,
            target_spectral_radius: Some(4.0),
            p_e: 0.8,
            ..Default::default()
        }
    }

    pub fn dim(&self) -> usize {
        2 * self.n.max(1)
    }
}

/// A concrete network: connectivity plus per-population parameters.
#[derive(Clone, Debug)]
pub struct Network {
    pub kind: NetworkKind,
    pub n: usize,
    /// Full signed connectivity, shape `2n x 2n`.
    /// Rows/columns `0..n` are excitatory, `n..2n` inhibitory.
    pub w: DMatrix<f64>,
    pub tau_e: DVector<f64>,
    pub tau_i: DVector<f64>,
    pub a_e: DVector<f64>,
    pub theta_e: DVector<f64>,
    pub a_i: DVector<f64>,
    pub theta_i: DVector<f64>,
    pub p_e: DVector<f64>,
    pub p_i: DVector<f64>,
    pub labels: Vec<String>,
}

/// Structural summary of a connectivity matrix.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConnectivityMetrics {
    pub spectral_radius: f64,
    pub excitatory_mass: f64,
    pub inhibitory_mass: f64,
    pub e_i_ratio: f64,
    pub mean_degree: f64,
    pub symmetry: f64,
}

impl Network {
    pub fn from_config(cfg: &NetworkConfig) -> Self {
        let n = cfg.n.max(1);
        let mut w = build_connectivity(cfg, n);
        if let Some(target) = cfg.target_spectral_radius {
            let rho = spectral_radius(&w);
            if rho > 0.0 && target > 0.0 {
                w *= target / rho;
            }
        }
        let vec_of = |v: f64| DVector::from_element(n, v);
        let labels = (0..n).map(|i| format!("pop{i}")).collect();
        Self {
            kind: cfg.kind,
            n,
            w,
            tau_e: vec_of(cfg.tau_e),
            tau_i: vec_of(cfg.tau_i),
            a_e: vec_of(cfg.a_e),
            theta_e: vec_of(cfg.theta_e),
            a_i: vec_of(cfg.a_i),
            theta_i: vec_of(cfg.theta_i),
            p_e: vec_of(cfg.p_e),
            p_i: vec_of(cfg.p_i),
            labels,
        }
    }

    pub fn dim(&self) -> usize {
        2 * self.n
    }

    pub fn e(&self, i: usize) -> usize {
        i
    }

    pub fn inh(&self, i: usize) -> usize {
        self.n + i
    }

    /// Total synaptic input to every population at state `x`.
    /// Optional `drive` is added to the background input.
    pub fn total_input(&self, x: &DVector<f64>, drive: Option<&DVector<f64>>) -> DVector<f64> {
        let mut u = &self.w * x;
        for i in 0..self.n {
            u[i] += self.p_e[i];
            u[self.n + i] += self.p_i[i];
        }
        if let Some(d) = drive {
            assert_eq!(d.len(), u.len());
            u += d;
        }
        u
    }

    /// Right-hand side of the Wilson-Cowan equations.
    pub fn deriv(&self, x: &DVector<f64>, drive: Option<&DVector<f64>>) -> DVector<f64> {
        let u = self.total_input(x, drive);
        let mut dx = DVector::zeros(self.dim());
        for i in 0..self.n {
            let e = x[i];
            let s_e = sigmoid(u[i], self.a_e[i], self.theta_e[i]);
            dx[i] = (-e + (1.0 - e) * s_e) / self.tau_e[i];
            let idx = self.n + i;
            let inh = x[idx];
            let s_i = sigmoid(u[idx], self.a_i[i], self.theta_i[i]);
            dx[idx] = (-inh + (1.0 - inh) * s_i) / self.tau_i[i];
        }
        dx
    }

    /// Analytic Jacobian `df/dx` at state `x`.
    pub fn jacobian(&self, x: &DVector<f64>) -> DMatrix<f64> {
        let u = self.total_input(x, None);
        let d = self.dim();
        let mut j = DMatrix::zeros(d, d);
        for i in 0..self.n {
            let e = x[i];
            let s_e = sigmoid(u[i], self.a_e[i], self.theta_e[i]);
            let ds_e = sigmoid_deriv(u[i], self.a_e[i], self.theta_e[i]);
            let te = self.tau_e[i];
            for k in 0..d {
                let diag = if k == i { 1.0 } else { 0.0 };
                j[(i, k)] = (-diag * (1.0 + s_e) + (1.0 - e) * ds_e * self.w[(i, k)]) / te;
            }
            let idx = self.n + i;
            let inh = x[idx];
            let s_i = sigmoid(u[idx], self.a_i[i], self.theta_i[i]);
            let ds_i = sigmoid_deriv(u[idx], self.a_i[i], self.theta_i[i]);
            let ti = self.tau_i[i];
            for k in 0..d {
                let diag = if k == idx { 1.0 } else { 0.0 };
                j[(idx, k)] = (-diag * (1.0 + s_i) + (1.0 - inh) * ds_i * self.w[(idx, k)]) / ti;
            }
        }
        j
    }

    /// Split a state into excitatory and inhibitory activity vectors.
    pub fn activity(&self, x: &DVector<f64>) -> (DVector<f64>, DVector<f64>) {
        (
            x.rows(0, self.n).into_owned(),
            x.rows(self.n, self.n).into_owned(),
        )
    }

    pub fn connectivity_metrics(&self) -> ConnectivityMetrics {
        let mut exc = 0.0;
        let mut inh = 0.0;
        let mut nonzero = 0usize;
        for i in 0..self.dim() {
            for j in 0..self.dim() {
                let v = self.w[(i, j)];
                if v.abs() > 1e-12 {
                    nonzero += 1;
                    if v > 0.0 {
                        exc += v;
                    } else {
                        inh += -v;
                    }
                }
            }
        }
        let d = self.dim() as f64;
        let sym = (&self.w - self.w.transpose()).norm() / (2.0 * self.w.norm() + 1e-12);
        ConnectivityMetrics {
            spectral_radius: spectral_radius(&self.w),
            excitatory_mass: exc,
            inhibitory_mass: inh,
            e_i_ratio: exc / (inh + 1e-12),
            mean_degree: nonzero as f64 / d,
            symmetry: sym,
        }
    }
}

fn build_connectivity(cfg: &NetworkConfig, n: usize) -> DMatrix<f64> {
    let d = 2 * n;
    let mut w = DMatrix::zeros(d, d);
    match cfg.kind {
        NetworkKind::SingleColumn => {
            w[(0, 0)] = cfg.w_ee;
            w[(0, 1)] = -cfg.w_ei;
            w[(1, 0)] = cfg.w_ie;
            w[(1, 1)] = -cfg.w_ii;
        }
        NetworkKind::Ring => {
            for i in 0..n {
                for j in 0..n {
                    let delta = (i as isize - j as isize).unsigned_abs();
                    let dist = delta.min(n - delta) as f64;
                    let ee = if i == j {
                        cfg.w_ee
                    } else {
                        cfg.long_range * (-(dist * dist) / (2.0 * cfg.ring_sigma.powi(2))).exp()
                    };
                    w[(i, j)] = ee;
                    if i == j {
                        w[(i, n + j)] = -cfg.w_ei;
                        w[(n + i, j)] = cfg.w_ie;
                        w[(n + i, n + j)] = -cfg.w_ii;
                    }
                }
            }
        }
        NetworkKind::Hierarchical => {
            let layers = 3.min(n);
            let layer_of = |i: usize| -> usize {
                if n <= 1 {
                    0
                } else {
                    i * layers / n
                }
            };
            for i in 0..n {
                for j in 0..n {
                    let li = layer_of(i);
                    let lj = layer_of(j);
                    let ee = if i == j {
                        cfg.w_ee
                    } else if lj == li + 1 {
                        cfg.long_range
                    } else if li == lj + 1 {
                        0.5 * cfg.long_range
                    } else {
                        0.0
                    };
                    w[(i, j)] = ee;
                    if i == j {
                        w[(i, n + j)] = -cfg.w_ei;
                        w[(n + i, j)] = cfg.w_ie;
                        w[(n + i, n + j)] = -cfg.w_ii;
                    }
                }
            }
        }
        NetworkKind::Random => {
            let mut rng = StdRng::seed_from_u64(cfg.random_seed);
            let normal: Normal<f64> = Normal::new(0.0, 1.0).expect("valid normal");
            let density = cfg.density.clamp(0.0, 1.0);
            for i in 0..n {
                for j in 0..n {
                    let ee = if i == j {
                        cfg.w_ee
                    } else if rng.gen::<f64>() < density {
                        cfg.w_ee + cfg.long_range.abs() * normal.sample(&mut rng).abs()
                    } else {
                        0.0
                    };
                    w[(i, j)] = ee;
                    let ei = if i == j {
                        cfg.w_ei
                    } else if rng.gen::<f64>() < density {
                        cfg.w_ei * (1.0 + 0.3 * normal.sample(&mut rng).abs())
                    } else {
                        0.0
                    };
                    w[(i, n + j)] = -ei;
                    let ie = if i == j {
                        cfg.w_ie
                    } else if rng.gen::<f64>() < density {
                        cfg.w_ie * (1.0 + 0.3 * normal.sample(&mut rng).abs())
                    } else {
                        0.0
                    };
                    w[(n + i, j)] = ie;
                    let ii = if i == j {
                        cfg.w_ii
                    } else if rng.gen::<f64>() < density {
                        cfg.w_ii * normal.sample(&mut rng).abs()
                    } else {
                        0.0
                    };
                    w[(n + i, n + j)] = -ii;
                }
            }
        }
    }
    w
}

/// Largest modulus of the eigenvalues of a real matrix.
pub fn spectral_radius(m: &DMatrix<f64>) -> f64 {
    complex_eigenvalues(m)
        .iter()
        .map(|z| z.norm())
        .fold(0.0, f64::max)
}

/// Eigenvalues of a real matrix as `(re, im)` pairs.
pub fn complex_eigenvalues(m: &DMatrix<f64>) -> Vec<nalgebra::Complex<f64>> {
    let mc = m.map(|x| nalgebra::Complex::new(x, 0.0));
    mc.eigenvalues()
        .map(|v| v.iter().copied().collect())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_column_layout_has_expected_signs() {
        let net = Network::from_config(&NetworkConfig::default());
        assert_eq!(net.dim(), 2);
        assert!(net.w[(0, 0)] > 0.0); // E->E excitatory
        assert!(net.w[(0, 1)] < 0.0); // E->I inhibitory
        assert!(net.w[(1, 0)] > 0.0); // I->E excitatory
        assert!(net.w[(1, 1)] < 0.0); // I->I inhibitory
    }

    #[test]
    fn zero_input_zero_state_is_a_fixed_point() {
        let cfg = NetworkConfig {
            p_e: 0.0,
            p_i: 0.0,
            ..Default::default()
        };
        let net = Network::from_config(&cfg);
        let x = DVector::zeros(net.dim());
        assert!(net.deriv(&x, None).norm() < 1e-15);
    }

    #[test]
    fn analytic_jacobian_matches_finite_differences() {
        let net = Network::from_config(&NetworkConfig::default());
        let x = DVector::from_vec(vec![0.3, 0.1]);
        let j = net.jacobian(&x);
        let h = 1e-6;
        for k in 0..net.dim() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[k] += h;
            xm[k] -= h;
            let fd = (net.deriv(&xp, None) - net.deriv(&xm, None)) / (2.0 * h);
            for i in 0..net.dim() {
                assert!(
                    (j[(i, k)] - fd[i]).abs() < 1e-6,
                    "J[{i},{k}]={} fd={}",
                    j[(i, k)],
                    fd[i]
                );
            }
        }
    }

    #[test]
    fn ring_connectivity_is_symmetric_in_e_to_e() {
        let cfg = NetworkConfig::ring(6);
        let net = Network::from_config(&cfg);
        for i in 0..6 {
            for j in 0..6 {
                assert!((net.w[(i, j)] - net.w[(j, i)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn target_spectral_radius_is_respected() {
        let cfg = NetworkConfig::random(8, 7);
        let net = Network::from_config(&cfg);
        let rho = spectral_radius(&net.w);
        assert!((rho - 4.0).abs() < 1e-9, "rho={rho}");
    }

    #[test]
    fn connectivity_metrics_are_finite() {
        for cfg in [
            NetworkConfig::default(),
            NetworkConfig::ring(5),
            NetworkConfig::hierarchical(6),
            NetworkConfig::random(6, 1),
        ] {
            let m = Network::from_config(&cfg).connectivity_metrics();
            assert!(m.spectral_radius.is_finite());
            assert!(m.e_i_ratio.is_finite());
            assert!(m.mean_degree >= 1.0);
        }
    }
}
