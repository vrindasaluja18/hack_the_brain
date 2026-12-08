//! Context comparison engine: fit geometry, topology and dynamics separately
//! per condition, then ask whether the geometry and the dynamics agree.

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

use crate::data::{PreparedDataset, Split};
use crate::dynamics::{
    evaluate, fit_linear, orthogonal_procrustes, resolvent_peak, stability, transient_gain,
    vector_field_similarity, DynamicsModel, DynamicsReport,
};
use crate::geometry::{self, GeometryReport};
use crate::manifold::{pca_from_matrix, principal_angles_deg};
use crate::stats;
use crate::topology::{self, TopologyReport};

/// Everything measured in one experimental context.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContextAnalysis {
    pub context: String,
    pub n_train: usize,
    pub n_test: usize,
    pub latent_dim: usize,
    pub mean: Vec<f64>,
    /// First `latent_dim` PCA loadings (`latent_dim x N`).
    pub components: Vec<Vec<f64>>,
    pub explained_variance: Vec<f64>,
    pub geometry: GeometryReport,
    pub topology: TopologyReport,
    pub dynamics: DynamicsReport,
    /// Non-normality of the fitted linear generator.
    pub nonnormality: f64,
    /// Largest transient amplification of the fitted linear generator.
    pub transient_gain: f64,
    /// Peak resolvent norm of the fitted linear generator.
    pub resolvent_peak: f64,
    /// Held-out latent trajectories, kept for prediction curves but not serialised.
    #[serde(skip)]
    pub test_latent: Vec<DMatrix<f64>>,
}

impl ContextAnalysis {
    pub fn a_matrix(&self) -> DMatrix<f64> {
        match &self.dynamics.model {
            DynamicsModel::Linear(m) => m.a_matrix(),
            DynamicsModel::Sindy(_) => DMatrix::zeros(self.latent_dim, self.latent_dim),
        }
    }

    /// Project a raw `T x N` trial into this context's latent coordinates.
    pub fn project_trial(&self, rates: &[Vec<f64>]) -> DMatrix<f64> {
        let comp = self.components_matrix(self.latent_dim);
        let mean = nalgebra::DVector::from_vec(self.mean.clone());
        let mut z = DMatrix::zeros(rates.len(), self.latent_dim);
        for (i, row) in rates.iter().enumerate() {
            let x = nalgebra::DVector::from_row_slice(row) - &mean;
            let zi = &comp * x;
            for j in 0..self.latent_dim {
                z[(i, j)] = zi[j];
            }
        }
        z
    }

    pub fn components_matrix(&self, k: usize) -> DMatrix<f64> {
        let k = k.min(self.components.len());
        if k == 0 {
            return DMatrix::zeros(0, self.mean.len());
        }
        let d = self.components[0].len();
        let mut flat = Vec::with_capacity(k * d);
        for row in self.components.iter().take(k) {
            flat.extend_from_slice(row);
        }
        DMatrix::from_row_slice(k, d, &flat)
    }
}

/// Pairwise comparison of two contexts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContextComparison {
    pub a: String,
    pub b: String,
    pub k: usize,
    pub principal_angles_deg: Vec<f64>,
    pub mean_principal_angle_deg: f64,
    pub subspace_similarity: f64,
    pub spectrum_similarity: f64,
    pub geometry_similarity: f64,
    pub eigenvalue_distance: f64,
    pub eigenvalue_similarity: f64,
    pub vector_field_similarity: f64,
    pub dynamics_similarity: f64,
    pub dimension_match: bool,
    pub nonnormality_a: f64,
    pub nonnormality_b: f64,
    pub transient_gain_a: f64,
    pub transient_gain_b: f64,
    pub verdict: String,
}

/// Fit the full per-context pipeline.
pub fn analyze_context(
    prep: &PreparedDataset,
    context: &str,
    horizon: usize,
    seed: u64,
) -> Result<ContextAnalysis, String> {
    let train = prep.stack(context, Split::Train);
    let test = prep.stack(context, Split::Test);
    if train.nrows() < 3 || train.ncols() < 2 {
        return Err(format!("context `{context}` has too few training samples"));
    }
    let pca = pca_from_matrix(&train);
    let latent_dim = geometry::select_dimension(&train, 6, 8, seed);
    let geometry = geometry::analyze(&train, &test, seed);
    let latent_train = prep.latent_trials(&pca, context, Split::Train, latent_dim);
    let latent_test = prep.latent_trials(&pca, context, Split::Test, latent_dim);

    let topology_points = if test.nrows() >= 12 {
        prep.latent_stack(&pca, context, Split::Test, latent_dim)
    } else {
        prep.latent_stack(&pca, context, Split::Train, latent_dim)
    };
    let topology = topology::analyze(&topology_points, 48, 8, seed);

    let model = fit_linear(&latent_train, None, prep.bin_size, 1e-6)?;
    let dyn_model = DynamicsModel::Linear(model);
    let stability = stability(&dyn_model, None);
    let metrics = evaluate(&dyn_model, &latent_test, horizon);
    let dynamics = DynamicsReport {
        model: dyn_model,
        stability,
        metrics,
    };
    let a = match &dynamics.model {
        DynamicsModel::Linear(m) => m.a_matrix(),
        DynamicsModel::Sindy(_) => DMatrix::zeros(latent_dim, latent_dim),
    };
    let nonnormality = crate::dynamics::nonnormality(&a);
    let transient_gain = transient_gain(&a, 4.0, 40);
    let resolvent_peak = resolvent_peak(&a, 4.0, 40);

    let mean = pca.mean.clone();
    let components = pca.components.iter().take(latent_dim).cloned().collect();
    Ok(ContextAnalysis {
        context: context.to_string(),
        n_train: prep.context_trials(context, Split::Train).len(),
        n_test: prep.context_trials(context, Split::Test).len(),
        latent_dim,
        mean,
        components,
        explained_variance: pca.explained_variance_ratio.clone(),
        geometry,
        topology,
        dynamics,
        nonnormality,
        transient_gain,
        resolvent_peak,
        test_latent: latent_test,
    })
}

/// Compare geometry and dynamics between two fitted contexts.
pub fn compare(a: &ContextAnalysis, b: &ContextAnalysis) -> ContextComparison {
    let k = a.components.len().min(b.components.len()).clamp(1, 4);
    let qa = a.components_matrix(k);
    let qb = b.components_matrix(k);
    let angles = principal_angles_deg(&qa, &qb);
    let mean_angle = stats::mean(&angles);
    let subspace_sim = (1.0 - mean_angle / 90.0).clamp(0.0, 1.0);
    let spectrum_sim = spectrum_similarity(&a.explained_variance, &b.explained_variance);
    let geometry_similarity = 0.5 * subspace_sim + 0.5 * spectrum_sim;

    let eig_a = &a.dynamics.stability.eigenvalues;
    let eig_b = &b.dynamics.stability.eigenvalues;
    let (eigenvalue_distance, eigenvalue_similarity) = eigenvalue_similarity(eig_a, eig_b);
    let k_dyn = a.latent_dim.min(b.latent_dim).clamp(1, 4);
    let aa = a.a_matrix();
    let bb = b.a_matrix();
    let aa_k = aa.view((0, 0), (k_dyn, k_dyn)).into_owned();
    let bb_k = bb.view((0, 0), (k_dyn, k_dyn)).into_owned();
    let rotation = orthogonal_procrustes(&a.components_matrix(k_dyn), &b.components_matrix(k_dyn));
    let aa_aligned = &rotation * &aa_k * rotation.transpose();
    let vector_field_similarity = vector_field_similarity(&aa_aligned, &bb_k, 256, 17);
    // The vector field is the object the claim is about; eigenvalues are one
    // projection of it. Weight the direct field comparison higher.
    let dynamics_similarity = 0.4 * eigenvalue_similarity + 0.6 * vector_field_similarity;

    let same_geo = geometry_similarity >= 0.75;
    // A vector field on a 1-D manifold cannot be the same object as one on a
    // 2-D manifold, even if the first mode looks similar.
    let dimension_match = a.latent_dim == b.latent_dim;
    let same_dyn = dimension_match && dynamics_similarity >= 0.60;
    let verdict = match (same_geo, same_dyn) {
        (true, true) => "same geometry, same dynamics",
        (true, false) => "same geometry, different dynamics",
        (false, true) => "different geometry, same dynamics",
        (false, false) => "different geometry, different dynamics",
    }
    .to_string();

    ContextComparison {
        a: a.context.clone(),
        b: b.context.clone(),
        k,
        principal_angles_deg: angles,
        mean_principal_angle_deg: mean_angle,
        subspace_similarity: subspace_sim,
        spectrum_similarity: spectrum_sim,
        geometry_similarity,
        eigenvalue_distance,
        eigenvalue_similarity,
        vector_field_similarity,
        dynamics_similarity,
        dimension_match,
        nonnormality_a: a.nonnormality,
        nonnormality_b: b.nonnormality,
        transient_gain_a: a.transient_gain,
        transient_gain_b: b.transient_gain,
        verdict,
    }
}

fn spectrum_similarity(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len()).min(10);
    if n == 0 {
        return 0.0;
    }
    let l1: f64 = (0..n).map(|i| (a[i] - b[i]).abs()).sum();
    (1.0 - 0.5 * l1).clamp(0.0, 1.0)
}

fn eigenvalue_similarity(
    a: &[crate::dynamics::Eigenvalue],
    b: &[crate::dynamics::Eigenvalue],
) -> (f64, f64) {
    if a.is_empty() || b.is_empty() {
        return (f64::INFINITY, 0.0);
    }
    let mut total = 0.0;
    for ea in a {
        let nearest = b
            .iter()
            .map(|eb| ((ea.re - eb.re).powi(2) + (ea.im - eb.im).powi(2)).sqrt())
            .fold(f64::INFINITY, f64::min);
        total += nearest;
    }
    let mean_dist = total / a.len() as f64;
    let scale = 1.0
        + stats::mean(
            &a.iter()
                .map(|e| (e.re * e.re + e.im * e.im).sqrt())
                .collect::<Vec<_>>(),
        );
    let normalized = mean_dist / scale;
    (normalized, (-2.0 * normalized).exp())
}

/// Does the topology channel add predictive information beyond PCA geometry?
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopologyValueReport {
    pub n_trials: usize,
    pub r2_geometry: f64,
    pub r2_geometry_topology: f64,
    pub delta_r2: f64,
    pub h1_target_correlation: f64,
    pub h1_beats_null_fraction: f64,
    pub note: String,
}

/// Leave-one-trial-out test: does H1 lifetime improve prediction of the
/// context model's one-step error beyond participation ratio and dim90?
pub fn topology_incremental_value(
    prep: &PreparedDataset,
    analyses: &[ContextAnalysis],
) -> TopologyValueReport {
    let mut rows: Vec<(Vec<f64>, f64, f64)> = Vec::new(); // (geom, h1, target)
    for a in analyses {
        for trial in prep.trials.iter().filter(|t| t.context == a.context) {
            if trial.rates.len() < 12 {
                continue;
            }
            let z = a.project_trial(&trial.rates);
            let h1 = topology::rips(&z, 32).max_h1_lifetime;
            let pr = latent_participation_ratio(&z);
            let dim90 = pca_from_matrix(&z).dim_for(0.90) as f64;
            let error = one_step_error(a, &z);
            if error.is_finite() {
                rows.push((vec![pr, dim90], h1, error));
            }
        }
    }
    let n = rows.len();
    if n < 6 {
        return TopologyValueReport {
            n_trials: n,
            r2_geometry: f64::NAN,
            r2_geometry_topology: f64::NAN,
            delta_r2: f64::NAN,
            h1_target_correlation: f64::NAN,
            h1_beats_null_fraction: h1_null_fraction(analyses),
            note: "too few trials for a leave-one-out topology test".into(),
        };
    }
    let y: Vec<f64> = rows.iter().map(|r| r.2).collect();
    let mut geom: Vec<Vec<f64>> = rows.iter().map(|r| r.0.clone()).collect();
    let mut with_topo: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| {
            let mut v = r.0.clone();
            v.push(r.1);
            v
        })
        .collect();
    standardize_features(&mut geom);
    standardize_features(&mut with_topo);
    let r2_geometry = ridge_loo(&geom, &y, 1e-6);
    let r2_geometry_topology = ridge_loo(&with_topo, &y, 1e-6);
    let h1: Vec<f64> = rows.iter().map(|r| r.1).collect();
    let corr = stats::pearson(&h1, &y);
    TopologyValueReport {
        n_trials: n,
        r2_geometry,
        r2_geometry_topology,
        delta_r2: r2_geometry_topology - r2_geometry,
        h1_target_correlation: corr,
        h1_beats_null_fraction: h1_null_fraction(analyses),
        note: if r2_geometry_topology > r2_geometry {
            "Topology added predictive information beyond PCA geometry in this dataset.".into()
        } else {
            "Topology did not add predictive information beyond PCA geometry in this dataset; treat it as descriptive, not independent evidence.".into()
        },
    }
}

fn h1_null_fraction(analyses: &[ContextAnalysis]) -> f64 {
    if analyses.is_empty() {
        return 0.0;
    }
    let hits = analyses
        .iter()
        .filter(|a| {
            a.topology.max_h1_lifetime > a.topology.null_p95_h1_lifetime
                && a.topology.null_p95_h1_lifetime > 0.0
        })
        .count();
    hits as f64 / analyses.len() as f64
}

fn latent_participation_ratio(z: &DMatrix<f64>) -> f64 {
    let n = z.nrows();
    if n < 2 || z.ncols() == 0 {
        return 0.0;
    }
    let variances: Vec<f64> = (0..z.ncols())
        .map(|j| {
            let col: Vec<f64> = (0..n).map(|i| z[(i, j)]).collect();
            stats::variance(&col)
        })
        .collect();
    let sum: f64 = variances.iter().sum();
    let sum_sq: f64 = variances.iter().map(|v| v * v).sum();
    if sum_sq > 0.0 {
        sum * sum / sum_sq
    } else {
        0.0
    }
}

fn one_step_error(a: &ContextAnalysis, z: &DMatrix<f64>) -> f64 {
    let dt = a.dynamics.model.dt();
    let mut sse = 0.0;
    let mut count = 0usize;
    for t in 0..z.nrows().saturating_sub(1) {
        let zt = nalgebra::DVector::from_row_slice(
            &(0..z.ncols()).map(|j| z[(t, j)]).collect::<Vec<_>>(),
        );
        let pred = a.dynamics.model.deriv(&zt, None);
        for j in 0..z.ncols() {
            let actual = (z[(t + 1, j)] - z[(t, j)]) / dt;
            let e = actual - pred[j];
            if e.is_finite() {
                sse += e * e;
                count += 1;
            }
        }
    }
    if count > 0 {
        (sse / count as f64).sqrt()
    } else {
        f64::NAN
    }
}

fn standardize_features(features: &mut [Vec<f64>]) {
    if features.is_empty() {
        return;
    }
    let p = features[0].len();
    for j in 0..p {
        let col: Vec<f64> = features.iter().map(|r| r[j]).collect();
        let mean = stats::mean(&col);
        let sd = stats::std_dev(&col);
        let sd = if sd > 1e-12 { sd } else { 1.0 };
        for row in features.iter_mut() {
            row[j] = (row[j] - mean) / sd;
        }
    }
}

fn ridge_loo(features: &[Vec<f64>], y: &[f64], lambda: f64) -> f64 {
    let n = features.len();
    if n < 3 || features[0].is_empty() {
        return f64::NAN;
    }
    let p = features[0].len() + 1;
    let mut sse = 0.0;
    for i in 0..n {
        let mut rows = Vec::with_capacity(n - 1);
        let mut target = Vec::with_capacity(n - 1);
        for j in 0..n {
            if j == i {
                continue;
            }
            let mut row = vec![1.0];
            row.extend_from_slice(&features[j]);
            rows.push(row);
            target.push(y[j]);
        }
        let x = DMatrix::from_row_slice(n - 1, p, &rows.concat());
        let yv = nalgebra::DVector::from_row_slice(&target);
        let mut xtx = x.transpose() * &x;
        for k in 1..p {
            xtx[(k, k)] += lambda;
        }
        let xty = x.transpose() * &yv;
        let beta = xtx
            .clone()
            .lu()
            .solve(&xty)
            .or_else(|| xtx.svd(true, true).solve(&xty, 1e-10).ok());
        if let Some(beta) = beta {
            let mut row = vec![1.0];
            row.extend_from_slice(&features[i]);
            let pred = beta.dot(&nalgebra::DVector::from_row_slice(&row));
            sse += (y[i] - pred).powi(2);
        }
    }
    let mean = stats::mean(y);
    let sst: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
    if sst > 1e-15 {
        1.0 - sse / sst
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{prepare, synthetic_demo, PreprocessConfig};

    #[test]
    fn same_ring_geometry_different_rotation_speed() {
        let ds = synthetic_demo(4, 12, 10, 200, 0.05);
        let prep = prepare(
            &ds,
            &PreprocessConfig {
                smooth_sigma_bins: 2.0,
                ..Default::default()
            },
        )
        .unwrap();
        let fast = analyze_context(&prep, "ring_fast", 10, 4).unwrap();
        let slow = analyze_context(&prep, "ring_slow", 10, 4).unwrap();
        let cmp = compare(&fast, &slow);
        assert!(
            cmp.geometry_similarity > 0.7,
            "geometry {}",
            cmp.geometry_similarity
        );
        assert!(
            cmp.dynamics_similarity < 0.6,
            "dynamics {}",
            cmp.dynamics_similarity
        );
        assert_eq!(cmp.verdict, "same geometry, different dynamics");
    }

    #[test]
    fn self_comparison_is_identity() {
        let ds = synthetic_demo(5, 10, 6, 60, 0.02);
        let prep = prepare(&ds, &PreprocessConfig::default()).unwrap();
        let a = analyze_context(&prep, "ring_fast", 8, 5).unwrap();
        let cmp = compare(&a, &a);
        assert!((cmp.geometry_similarity - 1.0).abs() < 1e-9);
        assert!(cmp.dynamics_similarity > 0.99);
        assert_eq!(cmp.verdict, "same geometry, same dynamics");
    }

    #[test]
    fn topology_incremental_value_is_reported() {
        let ds = synthetic_demo(7, 8, 10, 80, 0.02);
        let prep = prepare(
            &ds,
            &PreprocessConfig {
                smooth_sigma_bins: 2.0,
                ..Default::default()
            },
        )
        .unwrap();
        let analyses: Vec<ContextAnalysis> = ["ring_fast", "ring_slow", "line"]
            .iter()
            .map(|c| analyze_context(&prep, c, 6, 7).unwrap())
            .collect();
        let report = topology_incremental_value(&prep, &analyses);
        assert_eq!(report.n_trials, 30);
        assert!(report.r2_geometry.is_finite());
        assert!(report.r2_geometry_topology.is_finite());
        assert!(report.delta_r2.is_finite());
        assert!((0.0..=1.0).contains(&report.h1_beats_null_fraction));
    }

    #[test]
    fn line_context_has_different_geometry() {
        let ds = synthetic_demo(6, 12, 8, 80, 0.02);
        let prep = prepare(&ds, &PreprocessConfig::default()).unwrap();
        let fast = analyze_context(&prep, "ring_fast", 10, 6).unwrap();
        let line = analyze_context(&prep, "line", 10, 6).unwrap();
        let cmp = compare(&fast, &line);
        assert!(cmp.geometry_similarity < 0.9);
    }
}
