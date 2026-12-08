//! Linear stability analysis, fixed-point classification and invariant
//! subspace construction from the Jacobian.

use nalgebra::{Complex, DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::network::Network;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StabilityReport {
    pub state: Vec<f64>,
    /// Eigenvalue real parts.
    pub eigenvalues_re: Vec<f64>,
    /// Eigenvalue imaginary parts.
    pub eigenvalues_im: Vec<f64>,
    pub max_real: f64,
    pub spectral_radius: f64,
    pub stable: bool,
    pub kind: String,
    pub stable_dim: usize,
    pub unstable_dim: usize,
    /// Period `2*pi/|Im|` of the least-damped complex pair, if any.
    pub slow_mode_period: Option<f64>,
    /// Residual of the fixed-point equation at `state`.
    pub residual: f64,
}

impl StabilityReport {
    pub fn dominant_real(&self) -> f64 {
        self.max_real
    }
}

/// Orthonormalize a set of real vectors with modified Gram-Schmidt.
/// Returns the basis (`d x r`) and the numerical rank.
pub fn orthonormalize(vectors: &[DVector<f64>], tol: f64) -> (DMatrix<f64>, usize) {
    let d = vectors.first().map(|v| v.len()).unwrap_or(0);
    let mut basis: Vec<DVector<f64>> = Vec::new();
    for v in vectors {
        let mut q = v.clone();
        for b in &basis {
            q -= b * q.dot(b);
        }
        // Re-orthogonalize once for numerical stability.
        for b in &basis {
            q -= b * q.dot(b);
        }
        let norm = q.norm();
        if norm > tol {
            basis.push(q / norm);
        }
    }
    let r = basis.len();
    let mut m = DMatrix::zeros(d, r.max(1));
    for (j, b) in basis.iter().enumerate() {
        for i in 0..d {
            m[(i, j)] = b[i];
        }
    }
    (m, r)
}

fn nullspace_vector(j: &DMatrix<f64>, lambda: Complex<f64>) -> Option<DVector<Complex<f64>>> {
    let mut shifted = j.map(|x| Complex::new(x, 0.0));
    for i in 0..shifted.nrows() {
        shifted[(i, i)] -= lambda;
    }
    let svd = shifted.svd(true, true);
    let vt = svd.v_t?;
    let d = vt.nrows();
    if d == 0 {
        return None;
    }
    let row = vt.row(d - 1).transpose();
    Some(row.into_owned())
}

/// Orthonormal real basis of the invariant subspace spanned by eigenvalues
/// selected by `select(re, im)`.
pub fn eigenspace_basis<F>(j: &DMatrix<f64>, select: F, tol: f64) -> (DMatrix<f64>, usize)
where
    F: Fn(f64, f64) -> bool,
{
    let eigs = crate::network::complex_eigenvalues(j);
    let mut vectors: Vec<DVector<f64>> = Vec::new();
    for lam in eigs {
        if !select(lam.re, lam.im) {
            continue;
        }
        if let Some(v) = nullspace_vector(j, lam) {
            if lam.im.abs() < 1e-8 {
                vectors.push(DVector::from_iterator(v.len(), v.iter().map(|z| z.re)));
            } else {
                vectors.push(DVector::from_iterator(v.len(), v.iter().map(|z| z.re)));
                vectors.push(DVector::from_iterator(v.len(), v.iter().map(|z| z.im)));
            }
        }
    }
    orthonormalize(&vectors, tol)
}

pub fn stable_subspace(j: &DMatrix<f64>, tol: f64) -> (DMatrix<f64>, usize) {
    eigenspace_basis(j, |re, _| re < -tol, 1e-9)
}

pub fn unstable_subspace(j: &DMatrix<f64>, tol: f64) -> (DMatrix<f64>, usize) {
    eigenspace_basis(j, |re, _| re > tol, 1e-9)
}

/// Classify and quantify the stability of the fixed point `state`.
pub fn analyze(net: &Network, state: &DVector<f64>) -> StabilityReport {
    let j = net.jacobian(state);
    let eigs = crate::network::complex_eigenvalues(&j);
    let eigenvalues_re: Vec<f64> = eigs.iter().map(|z| z.re).collect();
    let eigenvalues_im: Vec<f64> = eigs.iter().map(|z| z.im).collect();
    let max_real = eigenvalues_re
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let spectral_radius = eigs.iter().map(|z| z.norm()).fold(0.0, f64::max);
    let tol = 1e-7;
    let stable_dim = eigenvalues_re.iter().filter(|r| **r < -tol).count();
    let unstable_dim = eigenvalues_re.iter().filter(|r| **r > tol).count();
    let has_imag = eigenvalues_im.iter().any(|i| i.abs() > 1e-7);
    let kind = if max_real.abs() <= tol {
        "center".to_string()
    } else if stable_dim > 0 && unstable_dim > 0 {
        "saddle".to_string()
    } else if unstable_dim > 0 {
        if has_imag {
            "unstable_focus".to_string()
        } else {
            "unstable_node".to_string()
        }
    } else if stable_dim > 0 {
        if has_imag {
            "stable_focus".to_string()
        } else {
            "stable_node".to_string()
        }
    } else {
        "degenerate".to_string()
    };
    // Least-damped complex pair.
    let slow_mode_period = eigs
        .iter()
        .filter(|z| z.im.abs() > 1e-8)
        .max_by(|a, b| a.re.partial_cmp(&b.re).unwrap_or(std::cmp::Ordering::Equal))
        .map(|z| 2.0 * std::f64::consts::PI / z.im.abs());
    StabilityReport {
        state: state.iter().copied().collect(),
        eigenvalues_re,
        eigenvalues_im,
        max_real,
        spectral_radius,
        stable: max_real < -tol,
        kind,
        stable_dim,
        unstable_dim,
        slow_mode_period,
        residual: net.deriv(state, None).norm(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::equilibrium::newton;
    use crate::network::NetworkConfig;

    #[test]
    fn stable_column_has_all_negative_eigenvalues() {
        let net = Network::from_config(&NetworkConfig::stable_column());
        let eq = newton(&net, &DVector::from_vec(vec![0.1, 0.05]), 1e-10, 100).unwrap();
        let rep = analyze(&net, &eq.as_vector());
        assert!(rep.stable, "kind={} max_real={}", rep.kind, rep.max_real);
        assert_eq!(rep.stable_dim, 2);
        assert_eq!(rep.unstable_dim, 0);
    }

    #[test]
    fn classic_column_has_unstable_focus_or_saddle() {
        let net = Network::from_config(&NetworkConfig::default());
        let eq = newton(&net, &DVector::from_vec(vec![0.2, 0.1]), 1e-10, 200).unwrap();
        let rep = analyze(&net, &eq.as_vector());
        assert!(!rep.stable, "classic column should be unstable: {rep:?}");
    }

    #[test]
    fn eigenspaces_are_orthonormal_and_complementary() {
        let net = Network::from_config(&NetworkConfig::default());
        let eq = newton(&net, &DVector::from_vec(vec![0.2, 0.1]), 1e-10, 200).unwrap();
        let j = net.jacobian(&eq.as_vector());
        let (su, ru) = unstable_subspace(&j, 1e-7);
        let (_ss, rs) = stable_subspace(&j, 1e-7);
        assert_eq!(ru + rs, net.dim());
        if ru > 0 {
            let gram = su.transpose() * &su;
            for i in 0..ru {
                for k in 0..ru {
                    let expected = if i == k { 1.0 } else { 0.0 };
                    assert!((gram[(i, k)] - expected).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn orthonormalize_drops_dependent_vectors() {
        let v = vec![
            DVector::from_vec(vec![1.0, 0.0]),
            DVector::from_vec(vec![0.0, 1.0]),
            DVector::from_vec(vec![1.0, 1.0]),
        ];
        let (_, r) = orthonormalize(&v, 1e-10);
        assert_eq!(r, 2);
    }
}
