//! Parameter sweeps and bifurcation detection by numerical continuation.
//!
//! Each parameter value is solved with Newton iteration seeded by the previous
//! equilibrium. Stability changes are classified as saddle-node (a real
//! eigenvalue crosses zero) or Hopf (a complex pair crosses the imaginary
//! axis).

use nalgebra::DVector;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::equilibrium::{newton, Equilibrium};
use crate::network::{Network, NetworkConfig};
use crate::stability::analyze;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Parameter {
    Pe,
    Pi,
    Wee,
    Wei,
    Wie,
    Wii,
    LongRange,
    TauE,
    TauI,
}

impl Parameter {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "p_e" | "pe" | "input" => Some(Self::Pe),
            "p_i" | "pi" => Some(Self::Pi),
            "w_ee" | "wee" => Some(Self::Wee),
            "w_ei" | "wei" => Some(Self::Wei),
            "w_ie" | "wie" => Some(Self::Wie),
            "w_ii" | "wii" => Some(Self::Wii),
            "long_range" | "longrange" => Some(Self::LongRange),
            "tau_e" | "taue" => Some(Self::TauE),
            "tau_i" | "taui" => Some(Self::TauI),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pe => "p_e",
            Self::Pi => "p_i",
            Self::Wee => "w_ee",
            Self::Wei => "w_ei",
            Self::Wie => "w_ie",
            Self::Wii => "w_ii",
            Self::LongRange => "long_range",
            Self::TauE => "tau_e",
            Self::TauI => "tau_i",
        }
    }

    pub fn get(&self, cfg: &NetworkConfig) -> f64 {
        match self {
            Self::Pe => cfg.p_e,
            Self::Pi => cfg.p_i,
            Self::Wee => cfg.w_ee,
            Self::Wei => cfg.w_ei,
            Self::Wie => cfg.w_ie,
            Self::Wii => cfg.w_ii,
            Self::LongRange => cfg.long_range,
            Self::TauE => cfg.tau_e,
            Self::TauI => cfg.tau_i,
        }
    }

    pub fn set(&self, cfg: &mut NetworkConfig, value: f64) {
        match self {
            Self::Pe => cfg.p_e = value,
            Self::Pi => cfg.p_i = value,
            Self::Wee => cfg.w_ee = value,
            Self::Wei => cfg.w_ei = value,
            Self::Wie => cfg.w_ie = value,
            Self::Wii => cfg.w_ii = value,
            Self::LongRange => cfg.long_range = value,
            Self::TauE => cfg.tau_e = value,
            Self::TauI => cfg.tau_i = value,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BifurcationPoint {
    pub param: f64,
    pub state: Vec<f64>,
    pub max_real: f64,
    pub stable: bool,
    pub kind: String,
    /// Imaginary part of the eigenvalue closest to the imaginary axis.
    pub critical_im: f64,
    pub residual: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BifurcationType {
    SaddleNode,
    Hopf,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BifurcationEvent {
    pub param: f64,
    pub kind: BifurcationType,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BifurcationDiagram {
    pub parameter: String,
    pub points: Vec<BifurcationPoint>,
    pub events: Vec<BifurcationEvent>,
    pub failed_params: Vec<f64>,
}

impl BifurcationDiagram {
    pub fn has_event(&self, kind: BifurcationType) -> bool {
        self.events.iter().any(|e| e.kind == kind)
    }
}

fn critical_imaginary(eq: &Equilibrium, net: &Network) -> f64 {
    let rep = analyze(net, &eq.as_vector());
    let mut best = (f64::INFINITY, 0.0);
    for (re, im) in rep.eigenvalues_re.iter().zip(rep.eigenvalues_im.iter()) {
        if re.abs() < best.0 {
            best = (re.abs(), im.abs());
        }
    }
    best.1
}

/// Sweep a parameter using continuation from the previous equilibrium.
pub fn sweep_parameter(
    cfg: &NetworkConfig,
    parameter: Parameter,
    values: &[f64],
    x0: &DVector<f64>,
    tol: f64,
) -> BifurcationDiagram {
    let mut points: Vec<BifurcationPoint> = Vec::new();
    let mut failed_params: Vec<f64> = Vec::new();
    let mut seed = x0.clone();
    for &value in values {
        let mut local = cfg.clone();
        parameter.set(&mut local, value);
        let net = Network::from_config(&local);
        let found = newton(&net, &seed, tol, 200)
            .or_else(|| newton(&net, x0, tol, 200))
            .or_else(|| newton(&net, &DVector::from_element(net.dim(), 0.5), tol, 200))
            .or_else(|| {
                // After a fold the surviving branch can be far from the previous
                // equilibrium, so fall back to deterministic random restarts.
                let mut rng =
                    rand::rngs::StdRng::seed_from_u64(value.to_bits() ^ 0x9E37_79B9_7F4A_7C15);
                for _ in 0..12 {
                    let guess = DVector::from_fn(net.dim(), |_, _| rng.gen_range(0.0..1.0));
                    if let Some(e) = newton(&net, &guess, tol, 200) {
                        return Some(e);
                    }
                }
                None
            });
        match found {
            Some(eq) => {
                let v = eq.as_vector();
                let rep = analyze(&net, &v);
                let crit_im = critical_imaginary(&eq, &net);
                points.push(BifurcationPoint {
                    param: value,
                    state: v.iter().copied().collect(),
                    max_real: rep.max_real,
                    stable: rep.stable,
                    kind: rep.kind,
                    critical_im: crit_im,
                    residual: eq.residual,
                });
                seed = v.clone();
            }
            None => {
                failed_params.push(value);
            }
        }
    }

    let mut events = Vec::new();
    for w in points.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if a.stable != b.stable {
            let crit = if a.max_real.abs() < b.max_real.abs() {
                a.critical_im
            } else {
                b.critical_im
            };
            let kind = if crit > 1e-4 {
                BifurcationType::Hopf
            } else {
                BifurcationType::SaddleNode
            };
            events.push(BifurcationEvent {
                param: 0.5 * (a.param + b.param),
                kind,
                detail: format!(
                    "stability change {} -> {}; max_real {:.4} -> {:.4}; critical |Im| = {:.4}",
                    a.kind, b.kind, a.max_real, b.max_real, crit
                ),
            });
        } else {
            let jump = a
                .state
                .iter()
                .zip(b.state.iter())
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt();
            if jump > 0.15 {
                // A discontinuous jump between two stable branches is the
                // signature of a fold (saddle-node) whose unstable branch was
                // not resolved by the continuation.
                events.push(BifurcationEvent {
                    param: 0.5 * (a.param + b.param),
                    kind: BifurcationType::SaddleNode,
                    detail: format!(
                        "fold: equilibrium branch jumped by {jump:.3} (stable -> stable)"
                    ),
                });
            }
        }
    }
    BifurcationDiagram {
        parameter: parameter.as_str().to_string(),
        points,
        events,
        failed_params,
    }
}

/// Convenience: linearly spaced parameter values.
pub fn linspace(min: f64, max: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![min];
    }
    (0..n)
        .map(|i| min + (max - min) * i as f64 / (n - 1) as f64)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_sweep_finds_a_transition() {
        let cfg = NetworkConfig::default();
        let values = linspace(0.0, 12.0, 61);
        let diag = sweep_parameter(
            &cfg,
            Parameter::Pe,
            &values,
            &DVector::from_vec(vec![0.05, 0.02]),
            1e-9,
        );
        assert!(diag.points.len() > 40, "points={}", diag.points.len());
        assert!(!diag.events.is_empty(), "expected a stability change");
    }

    #[test]
    fn weak_input_has_stable_quiescent_equilibrium() {
        let cfg = NetworkConfig::default();
        let values = linspace(0.0, 1.0, 5);
        let diag = sweep_parameter(
            &cfg,
            Parameter::Pe,
            &values,
            &DVector::from_vec(vec![0.0, 0.0]),
            1e-10,
        );
        assert!(diag.points.iter().all(|p| p.stable));
    }
}
