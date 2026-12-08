//! Dynamics engine: linear / DMD and polynomial SINDy models, local stability,
//! multi-step prediction and held-out-trial evaluation.

use nalgebra::{Complex, DMatrix, DVector};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};
use serde::{Deserialize, Serialize};

use crate::network::complex_eigenvalues;

/// Continuous-time linear model `dz/dt = A z + B u`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinearModel {
    pub a: Vec<Vec<f64>>,
    /// `d x k` input matrix; empty when no input was supplied.
    pub b: Vec<Vec<f64>>,
    pub dt: f64,
}

impl LinearModel {
    pub fn a_matrix(&self) -> DMatrix<f64> {
        matrix_from_rows(&self.a)
    }

    pub fn b_matrix(&self) -> DMatrix<f64> {
        if self.b.is_empty() {
            DMatrix::zeros(self.a.len(), 0)
        } else {
            matrix_from_rows(&self.b)
        }
    }
}

/// Polynomial SINDy model `dz/dt = Xi^T theta(z)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SindyModel {
    /// `terms x d` coefficients.
    pub coefficients: Vec<Vec<f64>>,
    pub terms: Vec<String>,
    pub degree: usize,
    pub dt: f64,
}

impl SindyModel {
    pub fn dim(&self) -> usize {
        self.coefficients.first().map(Vec::len).unwrap_or(0)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum DynamicsModel {
    Linear(LinearModel),
    Sindy(SindyModel),
}

impl DynamicsModel {
    pub fn dt(&self) -> f64 {
        match self {
            DynamicsModel::Linear(m) => m.dt,
            DynamicsModel::Sindy(m) => m.dt,
        }
    }

    pub fn dim(&self) -> usize {
        match self {
            DynamicsModel::Linear(m) => m.a.len(),
            DynamicsModel::Sindy(m) => m.coefficients.first().map(Vec::len).unwrap_or(0),
        }
    }

    pub fn deriv(&self, z: &DVector<f64>, input: Option<f64>) -> DVector<f64> {
        match self {
            DynamicsModel::Linear(m) => {
                let a = m.a_matrix();
                let mut dz = &a * z;
                if let Some(u) = input {
                    let b = m.b_matrix();
                    if b.ncols() > 0 {
                        dz += b.column(0) * u;
                    }
                }
                dz
            }
            DynamicsModel::Sindy(m) => {
                let specs = term_specs(m.dim(), m.degree);
                let theta = library_values(z, &specs);
                let xi = matrix_from_rows(&m.coefficients);
                xi.transpose() * theta
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Eigenvalue {
    pub re: f64,
    pub im: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StabilityReport {
    pub eigenvalues: Vec<Eigenvalue>,
    pub max_real: f64,
    pub spectral_radius: f64,
    pub stable: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictionMetrics {
    pub one_step_rmse: f64,
    pub multi_step_rmse: f64,
    pub baseline_rmse: f64,
    pub r2: f64,
    pub horizon: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DynamicsReport {
    pub model: DynamicsModel,
    pub stability: StabilityReport,
    pub metrics: PredictionMetrics,
}

/// Fit `dz/dt = A z + B u` by ridge regression on finite differences.
pub fn fit_linear(
    trials: &[DMatrix<f64>],
    inputs: Option<&[DVector<f64>]>,
    dt: f64,
    ridge: f64,
) -> Result<LinearModel, String> {
    let d = trials.first().map(|t| t.ncols()).unwrap_or(0);
    if d == 0 {
        return Err("no latent dimensions".into());
    }
    let use_input = inputs.is_some();
    let mut xrows: Vec<f64> = Vec::new();
    let mut yrows: Vec<f64> = Vec::new();
    let mut m = 0usize;
    for (ti, tr) in trials.iter().enumerate() {
        if tr.nrows() < 2 || tr.ncols() != d {
            continue;
        }
        let input = inputs.and_then(|u| u.get(ti));
        for t in 0..(tr.nrows() - 1) {
            for j in 0..d {
                xrows.push(tr[(t, j)]);
            }
            if use_input {
                xrows.push(input.and_then(|u| u.get(t)).copied().unwrap_or(0.0));
            }
            for j in 0..d {
                yrows.push((tr[(t + 1, j)] - tr[(t, j)]) / dt);
            }
            m += 1;
        }
    }
    if m == 0 {
        return Err("not enough samples to fit dynamics".into());
    }
    let p = d + usize::from(use_input);
    let x = DMatrix::from_row_slice(m, p, &xrows);
    let y = DMatrix::from_row_slice(m, d, &yrows);
    let mut xtx = x.transpose() * &x;
    for i in 0..p {
        xtx[(i, i)] += ridge;
    }
    let xty = x.transpose() * &y;
    let beta = xtx
        .clone()
        .lu()
        .solve(&xty)
        .or_else(|| xtx.svd(true, true).solve(&xty, 1e-10).ok())
        .ok_or("linear solve failed")?;
    let mut a = vec![vec![0.0; d]; d];
    for i in 0..d {
        for j in 0..d {
            a[j][i] = beta[(i, j)];
        }
    }
    let b = if use_input {
        let mut b = vec![vec![0.0; 1]; d];
        for j in 0..d {
            b[j][0] = beta[(d, j)];
        }
        b
    } else {
        Vec::new()
    };
    Ok(LinearModel { a, b, dt })
}

/// Fit a polynomial SINDy model of degree 1 or 2.
pub fn fit_sindy(
    trials: &[DMatrix<f64>],
    dt: f64,
    degree: usize,
    ridge: f64,
) -> Result<SindyModel, String> {
    let d = trials.first().map(|t| t.ncols()).unwrap_or(0);
    if d == 0 {
        return Err("no latent dimensions".into());
    }
    let specs = term_specs(d, degree);
    let p = specs.len();
    let mut theta_rows: Vec<f64> = Vec::new();
    let mut y_rows: Vec<f64> = Vec::new();
    let mut m = 0usize;
    for tr in trials {
        if tr.nrows() < 2 || tr.ncols() != d {
            continue;
        }
        for t in 0..(tr.nrows() - 1) {
            let z = DVector::from_row_slice(&(0..d).map(|j| tr[(t, j)]).collect::<Vec<_>>());
            let theta = library_values(&z, &specs);
            theta_rows.extend_from_slice(theta.as_slice());
            for j in 0..d {
                y_rows.push((tr[(t + 1, j)] - tr[(t, j)]) / dt);
            }
            m += 1;
        }
    }
    if m == 0 {
        return Err("not enough samples to fit dynamics".into());
    }
    let theta = DMatrix::from_row_slice(m, p, &theta_rows);
    let y = DMatrix::from_row_slice(m, d, &y_rows);
    let mut ttt = theta.transpose() * &theta;
    for i in 0..p {
        ttt[(i, i)] += ridge;
    }
    let tty = theta.transpose() * &y;
    let xi = ttt
        .clone()
        .lu()
        .solve(&tty)
        .or_else(|| ttt.svd(true, true).solve(&tty, 1e-10).ok())
        .ok_or("SINDy solve failed")?;
    let mut coefficients = vec![vec![0.0; d]; p];
    for i in 0..p {
        for j in 0..d {
            coefficients[i][j] = xi[(i, j)];
        }
    }
    let terms = specs.iter().map(|s| term_name(*s)).collect();
    Ok(SindyModel {
        coefficients,
        terms,
        degree,
        dt,
    })
}

#[derive(Clone, Copy, Debug)]
enum Term {
    Const,
    Linear(usize),
    Quad(usize, usize),
}

fn term_specs(d: usize, degree: usize) -> Vec<Term> {
    let mut specs = vec![Term::Const];
    for i in 0..d {
        specs.push(Term::Linear(i));
    }
    if degree >= 2 {
        for i in 0..d {
            for j in i..d {
                specs.push(Term::Quad(i, j));
            }
        }
    }
    specs
}

fn term_name(t: Term) -> String {
    match t {
        Term::Const => "1".to_string(),
        Term::Linear(i) => format!("z{i}"),
        Term::Quad(i, j) => format!("z{i}*z{j}"),
    }
}

fn library_values(z: &DVector<f64>, specs: &[Term]) -> DVector<f64> {
    DVector::from_fn(specs.len(), |k, _| match specs[k] {
        Term::Const => 1.0,
        Term::Linear(i) => z[i],
        Term::Quad(i, j) => z[i] * z[j],
    })
}

fn library_jacobian(z: &DVector<f64>, specs: &[Term], d: usize) -> DMatrix<f64> {
    let mut jac = DMatrix::zeros(specs.len(), d);
    for (k, term) in specs.iter().enumerate() {
        match *term {
            Term::Const => {}
            Term::Linear(i) => jac[(k, i)] = 1.0,
            Term::Quad(i, j) => {
                if i == j {
                    jac[(k, i)] = 2.0 * z[i];
                } else {
                    jac[(k, i)] = z[j];
                    jac[(k, j)] = z[i];
                }
            }
        }
    }
    jac
}

fn matrix_from_rows(rows: &[Vec<f64>]) -> DMatrix<f64> {
    if rows.is_empty() || rows[0].is_empty() {
        return DMatrix::zeros(rows.len(), 0);
    }
    let n = rows.len();
    let m = rows[0].len();
    let mut flat = Vec::with_capacity(n * m);
    for r in rows {
        flat.extend_from_slice(r);
    }
    DMatrix::from_row_slice(n, m, &flat)
}

/// Departure from normality `||A A^T - A^T A||_F / ||A||_F^2`.
///
/// Zero for normal matrices. Large values mean that eigenvalues alone can
/// mislead: eigenvectors are far from orthogonal and transients can grow even
/// when every eigenvalue has negative real part.
pub fn nonnormality(a: &DMatrix<f64>) -> f64 {
    let denom = a.norm_squared();
    if denom <= 1e-15 {
        return 0.0;
    }
    let commutator = a * a.transpose() - a.transpose() * a;
    commutator.norm() / denom
}

/// Matrix exponential by scaling and squaring with a truncated Taylor series.
pub fn matrix_exp(a: &DMatrix<f64>, t: f64) -> DMatrix<f64> {
    let d = a.nrows();
    if d == 0 {
        return DMatrix::zeros(0, 0);
    }
    let mut x = a * t;
    let norm = x.norm();
    let squarings = if norm > 0.5 {
        (norm.log2().ceil() as i32).max(0)
    } else {
        0
    };
    if squarings > 0 {
        x /= 2f64.powi(squarings);
    }
    let mut result = DMatrix::identity(d, d);
    let mut term = DMatrix::identity(d, d);
    for k in 1..=24 {
        term = &term * &x / k as f64;
        result += &term;
    }
    for _ in 0..squarings {
        result = &result * &result;
    }
    result
}

fn spectral_norm(m: &DMatrix<f64>) -> f64 {
    if m.nrows() == 0 || m.ncols() == 0 {
        return 0.0;
    }
    m.clone()
        .svd(false, false)
        .singular_values
        .iter()
        .copied()
        .fold(0.0, f64::max)
}

/// Largest transient amplification `max_t ||exp(A t)||_2`.
pub fn transient_gain(a: &DMatrix<f64>, t_max: f64, steps: usize) -> f64 {
    if a.nrows() == 0 || steps == 0 {
        return 0.0;
    }
    (0..=steps)
        .map(|k| {
            let t = t_max * k as f64 / steps as f64;
            spectral_norm(&matrix_exp(a, t))
        })
        .fold(0.0, f64::max)
}

/// Peak resolvent norm `max_w ||(i w I - A)^{-1}||_2`, a proxy for
/// pseudospectral amplification.
pub fn resolvent_peak(a: &DMatrix<f64>, w_max: f64, steps: usize) -> f64 {
    let d = a.nrows();
    if d == 0 || steps == 0 {
        return 0.0;
    }
    let identity = DMatrix::<Complex<f64>>::identity(d, d);
    let mut peak = 0.0f64;
    for k in 0..=steps {
        let w = w_max * k as f64 / steps as f64;
        let mut m = DMatrix::<Complex<f64>>::zeros(d, d);
        for i in 0..d {
            for j in 0..d {
                let diagonal = if i == j {
                    Complex::new(0.0, w)
                } else {
                    Complex::new(0.0, 0.0)
                };
                m[(i, j)] = diagonal - Complex::new(a[(i, j)], 0.0);
            }
        }
        if let Some(inv) = m.lu().solve(&identity) {
            peak = peak.max(inv.norm());
        }
    }
    peak
}

/// Orthogonal Procrustes map from the basis `qa` to the basis `qb`.
pub fn orthogonal_procrustes(qa: &DMatrix<f64>, qb: &DMatrix<f64>) -> DMatrix<f64> {
    let m = qb * qa.transpose();
    let svd = m.svd(true, true);
    match (svd.u, svd.v_t) {
        (Some(u), Some(vt)) => u * vt,
        _ => DMatrix::identity(qa.nrows(), qa.nrows()),
    }
}

/// Compare two vector fields on random states after a common coordinate frame.
/// Returns a cosine similarity mapped to `[0, 1]`.
pub fn vector_field_similarity(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    n_samples: usize,
    seed: u64,
) -> f64 {
    let d = a.nrows().min(b.nrows()).min(a.ncols()).min(b.ncols());
    if d == 0 || n_samples == 0 {
        return 0.0;
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let mut total = 0.0;
    for _ in 0..n_samples {
        let z = DVector::from_fn(d, |_, _| normal.sample(&mut rng));
        let va = a.view((0, 0), (d, d)) * &z;
        let vb = b.view((0, 0), (d, d)) * &z;
        let na = va.norm();
        let nb = vb.norm();
        let denom = na * nb;
        if denom > 1e-12 {
            let direction = (va.dot(&vb) / denom + 1.0) * 0.5;
            // Direction alone is scale-free; two rotations at different speeds
            // would look identical. Include magnitude agreement.
            let magnitude = 2.0 * na.min(nb) / (na + nb);
            total += direction * magnitude;
        } else {
            total += 1.0;
        }
    }
    total / n_samples as f64
}

/// Local stability of a linear model, or of a SINDy model at `at`.
pub fn stability(model: &DynamicsModel, at: Option<&DVector<f64>>) -> StabilityReport {
    let a = match model {
        DynamicsModel::Linear(m) => m.a_matrix(),
        DynamicsModel::Sindy(m) => {
            let d = m.dim();
            let z = at.cloned().unwrap_or_else(|| DVector::zeros(d));
            let specs = term_specs(d, m.degree);
            let jac = library_jacobian(&z, &specs, d);
            let xi = matrix_from_rows(&m.coefficients);
            xi.transpose() * jac
        }
    };
    let eigs = complex_eigenvalues(&a);
    let eigenvalues: Vec<Eigenvalue> = eigs
        .iter()
        .map(|z| Eigenvalue { re: z.re, im: z.im })
        .collect();
    let max_real = eigenvalues
        .iter()
        .map(|e| e.re)
        .fold(f64::NEG_INFINITY, f64::max);
    let spectral_radius = eigs.iter().map(|z| z.norm()).fold(0.0, f64::max);
    StabilityReport {
        eigenvalues,
        max_real,
        spectral_radius,
        stable: max_real < -1e-9,
    }
}

/// Integrate a model with RK4, returning `steps + 1` rows including `z0`.
pub fn rollout(
    model: &DynamicsModel,
    z0: &DVector<f64>,
    steps: usize,
    dt: f64,
    input: Option<&[f64]>,
) -> DMatrix<f64> {
    let d = z0.len();
    let mut out = DMatrix::zeros(steps + 1, d);
    let mut z = z0.clone();
    for j in 0..d {
        out[(0, j)] = z[j];
    }
    for k in 0..steps {
        let u = input.and_then(|v| v.get(k)).copied();
        let k1 = model.deriv(&z, u);
        let k2 = model.deriv(&(&z + &k1 * (dt / 2.0)), u);
        let k3 = model.deriv(&(&z + &k2 * (dt / 2.0)), u);
        let k4 = model.deriv(&(&z + &k3 * dt), u);
        z += (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
        if !z.iter().all(|v| v.is_finite()) {
            break;
        }
        for j in 0..d {
            out[(k + 1, j)] = z[j];
        }
    }
    out
}

/// Held-out-trial one-step and multi-step prediction error.
pub fn evaluate(
    model: &DynamicsModel,
    trials: &[DMatrix<f64>],
    horizon: usize,
) -> PredictionMetrics {
    let dt = model.dt();
    let d = model.dim();
    let horizon = horizon.max(1);
    let mut sse = 0.0;
    let mut count = 0usize;
    let mut sse1 = 0.0;
    let mut count1 = 0usize;
    let mut base = 0.0;
    let mut base_count = 0usize;
    for tr in trials {
        if tr.nrows() < 2 || tr.ncols() != d {
            continue;
        }
        for t0 in 0..tr.nrows().saturating_sub(horizon) {
            let z0 = DVector::from_row_slice(&(0..d).map(|j| tr[(t0, j)]).collect::<Vec<_>>());
            let pred = rollout(model, &z0, horizon, dt, None);
            for h in 1..=horizon {
                if t0 + h >= tr.nrows() {
                    break;
                }
                for j in 0..d {
                    let actual = tr[(t0 + h, j)];
                    let p = pred[(h, j)];
                    if !p.is_finite() {
                        continue;
                    }
                    let e = actual - p;
                    sse += e * e;
                    count += 1;
                    if h == 1 {
                        sse1 += e * e;
                        count1 += 1;
                    }
                    let b = actual - z0[j];
                    base += b * b;
                    base_count += 1;
                }
            }
        }
    }
    let rmse = |v: f64, n: usize| {
        if n > 0 {
            (v / n as f64).sqrt()
        } else {
            f64::NAN
        }
    };
    let r2 = if base > 1e-15 {
        1.0 - sse / base
    } else {
        f64::NAN
    };
    PredictionMetrics {
        one_step_rmse: rmse(sse1, count1),
        multi_step_rmse: rmse(sse, count),
        baseline_rmse: rmse(base, base_count),
        r2,
        horizon,
    }
}

/// Multi-step RMSE as a function of prediction horizon.
pub fn prediction_curve(
    model: &DynamicsModel,
    trials: &[DMatrix<f64>],
    max_horizon: usize,
) -> Vec<(usize, f64)> {
    (1..=max_horizon.max(1))
        .map(|h| (h, evaluate(model, trials, h).multi_step_rmse))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotation_trials(n: usize, t: usize, dt: f64) -> Vec<DMatrix<f64>> {
        let a = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
        (0..n)
            .map(|k| {
                let mut m = DMatrix::zeros(t, 2);
                let mut z = DVector::from_vec(vec![(k as f64 * 0.7).cos(), (k as f64 * 0.7).sin()]);
                for i in 0..t {
                    m[(i, 0)] = z[0];
                    m[(i, 1)] = z[1];
                    z += &a * &z * dt;
                }
                m
            })
            .collect()
    }

    #[test]
    fn linear_fit_recovers_a_rotation() {
        let dt = 0.01;
        let trials = rotation_trials(8, 200, dt);
        let model = fit_linear(&trials, None, dt, 1e-10).unwrap();
        let a = model.a_matrix();
        assert!((a[(0, 0)]).abs() < 0.05);
        assert!((a[(0, 1)] + 1.0).abs() < 0.05);
        assert!((a[(1, 0)] - 1.0).abs() < 0.05);
        assert!((a[(1, 1)]).abs() < 0.05);
    }

    #[test]
    fn linear_prediction_is_accurate() {
        let dt = 0.01;
        let trials = rotation_trials(8, 200, dt);
        let model = DynamicsModel::Linear(fit_linear(&trials, None, dt, 1e-10).unwrap());
        let metrics = evaluate(&model, &trials, 20);
        assert!(metrics.r2 > 0.99, "r2 {}", metrics.r2);
        assert!(
            metrics.multi_step_rmse < 0.05,
            "{}",
            metrics.multi_step_rmse
        );
    }

    #[test]
    fn sindy_recovers_a_diagonal_linear_system() {
        let dt = 0.01;
        let mut trials = Vec::new();
        for k in 0..6 {
            let mut m = DMatrix::zeros(150, 2);
            let mut z = DVector::from_vec(vec![1.0 + k as f64 * 0.1, 0.5]);
            for i in 0..150 {
                m[(i, 0)] = z[0];
                m[(i, 1)] = z[1];
                z[0] += -0.5 * z[0] * dt;
                z[1] -= z[1] * dt;
            }
            trials.push(m);
        }
        let model = fit_sindy(&trials, dt, 1, 1e-12).unwrap();
        let c = &model.coefficients;
        // terms: 1, z0, z1
        assert!(c[0][0].abs() < 0.02, "const {}", c[0][0]);
        assert!((c[1][0] + 0.5).abs() < 0.02, "z0 {}", c[1][0]);
        assert!((c[2][1] + 1.0).abs() < 0.02, "z1 {}", c[2][1]);
        assert!(c[1][1].abs() < 0.02);
    }

    #[test]
    fn rotation_is_not_stable() {
        let dt = 0.01;
        let trials = rotation_trials(4, 100, dt);
        let model = DynamicsModel::Linear(fit_linear(&trials, None, dt, 1e-10).unwrap());
        let s = stability(&model, None);
        assert!(!s.stable);
        assert!(s.max_real.abs() < 0.05, "max real {}", s.max_real);
    }

    #[test]
    fn matrix_exponential_of_a_rotation_is_a_rotation() {
        let a = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
        let e = matrix_exp(&a, std::f64::consts::FRAC_PI_2);
        assert!((e[(0, 0)]).abs() < 1e-8);
        assert!((e[(0, 1)] + 1.0).abs() < 1e-8);
        assert!((e[(1, 0)] - 1.0).abs() < 1e-8);
        assert!((e[(1, 1)]).abs() < 1e-8);
    }

    #[test]
    fn same_spectrum_can_have_different_vector_fields() {
        let a = DMatrix::from_row_slice(2, 2, &[-1.0, 10.0, 0.0, -2.0]);
        let b = DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 10.0, -2.0]);
        let sa = stability(
            &DynamicsModel::Linear(LinearModel {
                a: vec![vec![-1.0, 10.0], vec![0.0, -2.0]],
                b: vec![],
                dt: 0.01,
            }),
            None,
        );
        let sb = stability(
            &DynamicsModel::Linear(LinearModel {
                a: vec![vec![-1.0, 0.0], vec![10.0, -2.0]],
                b: vec![],
                dt: 0.01,
            }),
            None,
        );
        assert!((sa.max_real - sb.max_real).abs() < 1e-9);
        let vf = vector_field_similarity(&a, &b, 400, 7);
        assert!(vf < 0.9, "vector field similarity {vf}");
        assert!(nonnormality(&a) > 0.5, "nonnormality {}", nonnormality(&a));
        assert!(transient_gain(&a, 2.0, 80) > 2.0);
        let normal = DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, -2.0]);
        assert!(transient_gain(&normal, 2.0, 80) <= 1.0 + 1e-9);
    }

    #[test]
    fn orthogonal_procrustes_recovers_a_rotation() {
        let qa = DMatrix::identity(2, 2);
        let qb = DMatrix::from_row_slice(2, 2, &[0.0, -1.0, 1.0, 0.0]);
        let r = orthogonal_procrustes(&qa, &qb);
        let err = (&r * &qa - &qb).norm();
        assert!(err < 1e-9, "err {err}");
    }

    #[test]
    fn jacobian_matches_finite_difference() {
        let specs = term_specs(2, 2);
        let z = DVector::from_vec(vec![0.4, -0.7]);
        let jac = library_jacobian(&z, &specs, 2);
        let h = 1e-6;
        for j in 0..2 {
            let mut zp = z.clone();
            let mut zm = z.clone();
            zp[j] += h;
            zm[j] -= h;
            let fp = library_values(&zp, &specs);
            let fm = library_values(&zm, &specs);
            for k in 0..specs.len() {
                let fd = (fp[k] - fm[k]) / (2.0 * h);
                assert!((fd - jac[(k, j)]).abs() < 1e-6, "term {k} dim {j}");
            }
        }
    }
}
