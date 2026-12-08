//! Context comparison engine: fit geometry, topology and dynamics separately
//! per condition, then ask whether the geometry and the dynamics agree.

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

use crate::data::{PreparedDataset, Split};
use crate::dynamics::{evaluate, fit_linear, stability, DynamicsModel, DynamicsReport};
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
    /// Held-out latent trajectories, kept for prediction curves but not serialised.
    #[serde(skip)]
    pub test_latent: Vec<DMatrix<f64>>,
}

impl ContextAnalysis {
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
    pub dynamics_similarity: f64,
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
    let (eigenvalue_distance, dynamics_similarity) = eigenvalue_similarity(eig_a, eig_b);

    let same_geo = geometry_similarity >= 0.75;
    let same_dyn = dynamics_similarity >= 0.60;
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
        dynamics_similarity,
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
    fn line_context_has_different_geometry() {
        let ds = synthetic_demo(6, 12, 8, 80, 0.02);
        let prep = prepare(&ds, &PreprocessConfig::default()).unwrap();
        let fast = analyze_context(&prep, "ring_fast", 10, 6).unwrap();
        let line = analyze_context(&prep, "line", 10, 6).unwrap();
        let cmp = compare(&fast, &line);
        assert!(cmp.geometry_similarity < 0.9);
    }
}
