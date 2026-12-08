//! Equilibrium computation by damped Newton iteration.

use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::network::Network;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Equilibrium {
    pub state: Vec<f64>,
    pub residual: f64,
    pub iterations: usize,
}

impl Equilibrium {
    pub fn as_vector(&self) -> DVector<f64> {
        DVector::from_vec(self.state.clone())
    }
}

fn solve_linear(j: &DMatrix<f64>, b: &DVector<f64>) -> DVector<f64> {
    let lu = j.clone().lu();
    if let Some(x) = lu.solve(b) {
        if x.iter().all(|v| v.is_finite()) {
            return x;
        }
    }
    let svd = j.clone().svd(true, true);
    svd.solve(b, 1e-12)
        .unwrap_or_else(|_| DVector::zeros(b.len()))
}

fn clamp01(x: &mut DVector<f64>) {
    for v in x.iter_mut() {
        *v = v.clamp(0.0, 1.0);
    }
}

/// Damped Newton iteration `J dx = -f` with backtracking line search and a
/// Levenberg-Marquardt fallback. The fallback makes continuation robust close
/// to a bifurcation, where the plain Newton step can overshoot.
pub fn newton(net: &Network, x0: &DVector<f64>, tol: f64, max_iter: usize) -> Option<Equilibrium> {
    let mut x = x0.clone();
    clamp01(&mut x);
    let mut best = x.clone();
    let mut best_res = net.deriv(&best, None).norm();
    for iter in 0..max_iter {
        let f = net.deriv(&x, None);
        let res = f.norm();
        if res < best_res {
            best_res = res;
            best = x.clone();
        }
        if res < tol {
            return Some(Equilibrium {
                state: x.iter().copied().collect(),
                residual: res,
                iterations: iter,
            });
        }
        let j = net.jacobian(&x);
        let dx = solve_linear(&j, &(-&f));
        if dx.iter().any(|v| !v.is_finite()) {
            break;
        }
        // Limit the step to the diameter of the state box.
        let scale = 1.0 / dx.norm().max(1.0);
        let mut alpha = scale.min(1.0);
        let mut accepted = false;
        for _ in 0..40 {
            let mut xn = &x + &dx * alpha;
            clamp01(&mut xn);
            let rn = net.deriv(&xn, None).norm();
            if rn < res || rn < tol {
                x = xn;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            // Levenberg-Marquardt: (J + mu I) dx = -f with increasing damping.
            for k in 0..7 {
                let mu = 10f64.powi(k - 2);
                let mut a = j.clone();
                for i in 0..a.nrows() {
                    a[(i, i)] += mu;
                }
                let dxd = solve_linear(&a, &(-&f));
                let mut xn = &x + &dxd;
                clamp01(&mut xn);
                let rn = net.deriv(&xn, None).norm();
                if rn < res {
                    x = xn;
                    accepted = true;
                    break;
                }
            }
        }
        if !accepted {
            break;
        }
    }
    if best_res < tol {
        Some(Equilibrium {
            state: best.iter().copied().collect(),
            residual: best_res,
            iterations: max_iter,
        })
    } else {
        None
    }
}

/// Search for equilibria from `n_starts` random initial states.
/// Duplicates closer than `merge_tol` are merged.
pub fn find_equilibria(
    net: &Network,
    n_starts: usize,
    seed: u64,
    tol: f64,
    merge_tol: f64,
) -> Vec<Equilibrium> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut found: Vec<Equilibrium> = Vec::new();
    for _ in 0..n_starts {
        let x0 = DVector::from_fn(net.dim(), |_, _| rng.gen::<f64>());
        if let Some(eq) = newton(net, &x0, tol, 200) {
            let v = eq.as_vector();
            let duplicate = found
                .iter()
                .any(|e| (e.as_vector() - &v).norm() < merge_tol);
            if !duplicate {
                found.push(eq);
            }
        }
    }
    found.sort_by(|a, b| {
        a.residual
            .partial_cmp(&b.residual)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::NetworkConfig;

    #[test]
    fn finds_stable_equilibrium_of_single_column() {
        let net = Network::from_config(&NetworkConfig::stable_column());
        let x0 = DVector::from_vec(vec![0.1, 0.05]);
        let eq = newton(&net, &x0, 1e-10, 100).expect("equilibrium");
        assert!(eq.residual < 1e-9);
        assert!(eq.state.iter().all(|v| *v > 0.0 && *v < 1.0));
    }

    #[test]
    fn quiescent_state_is_found_without_input() {
        let cfg = NetworkConfig {
            p_e: 0.0,
            p_i: 0.0,
            ..Default::default()
        };
        let net = Network::from_config(&cfg);
        let x0 = DVector::from_vec(vec![0.4, 0.4]);
        let eq = newton(&net, &x0, 1e-12, 100).expect("equilibrium");
        assert!(eq.as_vector().norm() < 1e-10);
    }

    #[test]
    fn random_search_finds_at_least_one_equilibrium() {
        let net = Network::from_config(&NetworkConfig::ring(5));
        let eqs = find_equilibria(&net, 30, 3, 1e-9, 1e-5);
        assert!(!eqs.is_empty());
        for e in &eqs {
            assert!(e.residual < 1e-8);
        }
    }
}
