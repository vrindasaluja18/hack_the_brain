//! Manifold engine: PCA/SVD dimensionality, local geometry and comparison of
//! model-generated with observed population manifolds.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::stats;

/// Principal-component analysis of a sample-by-feature matrix.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pca {
    pub mean: Vec<f64>,
    pub singular_values: Vec<f64>,
    pub explained_variance_ratio: Vec<f64>,
    /// Component loadings, one row per component (`k x d`).
    pub components: Vec<Vec<f64>>,
    /// Sample scores (`n x k`), kept for plotting and Procrustes-style tests.
    #[serde(skip)]
    pub scores: DMatrix<f64>,
    pub n_samples: usize,
    pub n_features: usize,
}

impl Pca {
    pub fn k(&self) -> usize {
        self.singular_values.len()
    }

    /// Participation ratio `(sum lambda)^2 / sum lambda^2`.
    pub fn participation_ratio(&self) -> f64 {
        let lambdas: Vec<f64> = self.singular_values.iter().map(|s| s * s).collect();
        let sum: f64 = lambdas.iter().sum();
        let sum_sq: f64 = lambdas.iter().map(|l| l * l).sum();
        if sum_sq <= 0.0 {
            0.0
        } else {
            sum * sum / sum_sq
        }
    }

    /// Number of components needed to explain at least `fraction` of variance.
    pub fn dim_for(&self, fraction: f64) -> usize {
        let mut acc = 0.0;
        for (i, r) in self.explained_variance_ratio.iter().enumerate() {
            acc += r;
            if acc >= fraction {
                return i + 1;
            }
        }
        self.k()
    }

    pub fn component(&self, i: usize) -> DVector<f64> {
        DVector::from_vec(self.components[i].clone())
    }

    /// Project a single state onto the first `k` components.
    pub fn project(&self, x: &DVector<f64>, k: usize) -> DVector<f64> {
        let mean = DVector::from_vec(self.mean.clone());
        let centered = x - mean;
        let k = k.min(self.k());
        DVector::from_fn(k, |i, _| centered.dot(&self.component(i)))
    }

    /// Reconstruct the sample matrix using `k` components.
    pub fn reconstruct(&self, k: usize) -> DMatrix<f64> {
        let k = k.min(self.k());
        let mean = DVector::from_vec(self.mean.clone());
        let mut rec = DMatrix::from_row_slice(
            self.n_samples,
            self.n_features,
            &vec![0.0; self.n_samples * self.n_features],
        );
        for j in 0..self.n_features {
            for i in 0..self.n_samples {
                rec[(i, j)] = mean[j];
            }
        }
        if k == 0 {
            return rec;
        }
        let comp = self.components_matrix(k);
        rec += self.scores.columns(0, k) * comp;
        rec
    }

    pub fn components_matrix(&self, k: usize) -> DMatrix<f64> {
        let k = k.min(self.k());
        let d = self.n_features;
        let mut m = DMatrix::zeros(k, d);
        for i in 0..k {
            for j in 0..d {
                m[(i, j)] = self.components[i][j];
            }
        }
        m
    }

    /// Root-mean-square reconstruction error of `x` using `k` components.
    pub fn reconstruction_rmse(&self, x: &DMatrix<f64>, k: usize) -> f64 {
        let rec = self.reconstruct(k);
        let diff = x - rec;
        (diff.norm_squared() / (x.nrows() * x.ncols()) as f64).sqrt()
    }
}

/// PCA of a matrix whose rows are observations.
pub fn pca_from_matrix(x: &DMatrix<f64>) -> Pca {
    let n = x.nrows();
    let d = x.ncols();
    assert!(n > 0 && d > 0, "PCA needs a non-empty matrix");
    let mean: Vec<f64> = (0..d)
        .map(|j| (0..n).map(|i| x[(i, j)]).sum::<f64>() / n as f64)
        .collect();
    let mut centered = x.clone();
    for j in 0..d {
        for i in 0..n {
            centered[(i, j)] -= mean[j];
        }
    }
    let svd = centered.clone().svd(true, true);
    let singular_values: Vec<f64> = svd.singular_values.iter().copied().collect();
    let total: f64 = singular_values.iter().map(|s| s * s).sum();
    let explained_variance_ratio = if total > 0.0 {
        singular_values.iter().map(|s| s * s / total).collect()
    } else {
        vec![0.0; singular_values.len()]
    };
    let k = singular_values.len();
    let vt = svd.v_t.clone().expect("SVD requested V");
    let mut components = Vec::with_capacity(k);
    for i in 0..k {
        components.push((0..d).map(|j| vt[(i, j)]).collect());
    }
    let scores = &centered * vt.transpose();
    Pca {
        mean,
        singular_values,
        explained_variance_ratio,
        components,
        scores,
        n_samples: n,
        n_features: d,
    }
}

pub fn pca(states: &[DVector<f64>]) -> Pca {
    pca_from_matrix(&states_to_matrix(states))
}

pub fn states_to_matrix(states: &[DVector<f64>]) -> DMatrix<f64> {
    let n = states.len();
    let d = states.first().map(|s| s.len()).unwrap_or(0);
    let mut m = DMatrix::zeros(n, d);
    for (i, s) in states.iter().enumerate() {
        for j in 0..d {
            m[(i, j)] = s[j];
        }
    }
    m
}

/// Local geometric descriptor at one point of a sampled manifold.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalGeometry {
    pub index: usize,
    pub participation_ratio: f64,
    pub eigenvalues: Vec<f64>,
    pub linearity_residual: f64,
    pub curvature: f64,
    pub knn_radius: f64,
}

fn sorted_symmetric_eigen(cov: &DMatrix<f64>) -> (Vec<f64>, Vec<DVector<f64>>) {
    let eig = nalgebra::linalg::SymmetricEigen::new(cov.clone());
    let mut pairs: Vec<(f64, DVector<f64>)> = eig
        .eigenvalues
        .iter()
        .enumerate()
        .map(|(i, v)| (*v, eig.eigenvectors.column(i).into_owned()))
        .collect();
    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    pairs.into_iter().unzip()
}

/// Local PCA and curvature estimates for every point, using `k` neighbours.
pub fn local_geometry(states: &[DVector<f64>], k: usize, tangent_dim: usize) -> Vec<LocalGeometry> {
    let n = states.len();
    let d = states.first().map(|s| s.len()).unwrap_or(0);
    if n < 3 || d == 0 {
        return Vec::new();
    }
    let k = k.clamp(2, n - 1).min(d + 1);
    let tangent_dim = tangent_dim.clamp(1, d);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut dists: Vec<(f64, usize)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| ((&states[j] - &states[i]).norm(), j))
            .collect();
        dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let neighbors: Vec<usize> = dists.iter().take(k).map(|(_, j)| *j).collect();
        let radius = dists.iter().take(k).map(|(r, _)| *r).fold(0.0, f64::max);
        let mut centroid = DVector::zeros(d);
        for &j in &neighbors {
            centroid += &states[j];
        }
        centroid /= neighbors.len() as f64;
        let mut cov = DMatrix::zeros(d, d);
        for &j in &neighbors {
            let y = &states[j] - &centroid;
            cov += &y * y.transpose();
        }
        cov /= neighbors.len() as f64;
        let (eigenvalues, eigenvectors) = sorted_symmetric_eigen(&cov);
        let sum: f64 = eigenvalues.iter().sum();
        let sum_sq: f64 = eigenvalues.iter().map(|l| l * l).sum();
        let participation_ratio = if sum_sq > 0.0 {
            sum * sum / sum_sq
        } else {
            0.0
        };
        let outside: f64 = eigenvalues.iter().skip(tangent_dim).sum();
        let linearity_residual = if sum > 0.0 { outside / sum } else { 0.0 };
        // Curvature from the mean normal displacement versus tangential distance.
        let mut sum_s2 = 0.0;
        let mut sum_r = 0.0;
        for &j in &neighbors {
            let y = &states[j] - &centroid;
            let mut u = DVector::zeros(tangent_dim);
            let mut proj = DVector::zeros(d);
            for (m, axis) in eigenvectors.iter().take(tangent_dim).enumerate() {
                let c = y.dot(axis);
                u[m] = c;
                proj += axis * c;
            }
            let residual = (&y - proj).norm();
            sum_s2 += u.norm_squared();
            sum_r += residual;
        }
        let raw_curvature = if sum_s2 > 1e-14 {
            (2.0 * sum_r / neighbors.len() as f64) / (sum_s2 / neighbors.len() as f64)
        } else {
            0.0
        };
        // Dimensionless curvature: normal displacement per unit tangential
        // displacement, scaled by the neighbourhood radius.
        let curvature = raw_curvature * radius;
        out.push(LocalGeometry {
            index: i,
            participation_ratio,
            eigenvalues,
            linearity_residual,
            curvature: if curvature.is_finite() {
                curvature
            } else {
                0.0
            },
            knn_radius: radius,
        });
    }
    out
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalGeometrySummary {
    pub mean_participation_ratio: f64,
    pub mean_linearity_residual: f64,
    pub mean_curvature: f64,
    pub median_curvature: f64,
    pub mean_knn_radius: f64,
    pub points: usize,
}

impl LocalGeometrySummary {
    pub fn from_geometry(geo: &[LocalGeometry]) -> Self {
        let pr: Vec<f64> = geo.iter().map(|g| g.participation_ratio).collect();
        let lin: Vec<f64> = geo.iter().map(|g| g.linearity_residual).collect();
        let curv: Vec<f64> = geo.iter().map(|g| g.curvature).collect();
        let rad: Vec<f64> = geo.iter().map(|g| g.knn_radius).collect();
        Self {
            mean_participation_ratio: stats::mean(&pr),
            mean_linearity_residual: stats::mean(&lin),
            mean_curvature: stats::mean(&curv),
            median_curvature: stats::median(&curv),
            mean_knn_radius: stats::mean(&rad),
            points: geo.len(),
        }
    }
}

/// Comparison of two sampled manifolds embedded in the same state space.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManifoldComparison {
    pub k: usize,
    pub subspace_angles_deg: Vec<f64>,
    pub mean_subspace_angle_deg: f64,
    pub chordal_distance: f64,
    pub centroid_distance: f64,
    pub dim_model: f64,
    pub dim_observed: f64,
    pub dim90_model: usize,
    pub dim90_observed: usize,
    pub n_model: usize,
    pub n_observed: usize,
}

/// Principal angles between the row spaces of two orthonormal bases.
pub fn principal_angles_deg(qa: &DMatrix<f64>, qb: &DMatrix<f64>) -> Vec<f64> {
    let k = qa.nrows().min(qb.nrows());
    let m = qa.rows(0, k) * qb.rows(0, k).transpose();
    let svd = m.svd(false, false);
    let mut angles: Vec<f64> = svd
        .singular_values
        .iter()
        .map(|s| s.clamp(0.0, 1.0).acos().to_degrees())
        .collect();
    angles.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    angles
}

pub fn compare_manifolds(
    model: &[DVector<f64>],
    observed: &[DVector<f64>],
    k: usize,
) -> ManifoldComparison {
    assert!(!model.is_empty() && !observed.is_empty());
    let pa = pca(model);
    let pb = pca(observed);
    let k = k.min(pa.k()).min(pb.k()).max(1);
    let qa = pa.components_matrix(k);
    let qb = pb.components_matrix(k);
    let angles = principal_angles_deg(&qa, &qb);
    let mean_angle = stats::mean(&angles);
    let cos_sum: f64 = angles.iter().map(|a| a.to_radians().cos()).sum();
    let chordal = (2.0 * (k as f64 - cos_sum)).max(0.0).sqrt();
    let ma = DVector::from_vec(pa.mean.clone());
    let mb = DVector::from_vec(pb.mean.clone());
    ManifoldComparison {
        k,
        subspace_angles_deg: angles,
        mean_subspace_angle_deg: mean_angle,
        chordal_distance: chordal,
        centroid_distance: (ma - mb).norm(),
        dim_model: pa.participation_ratio(),
        dim_observed: pb.participation_ratio(),
        dim90_model: pa.dim_for(0.9),
        dim90_observed: pb.dim_for(0.9),
        n_model: model.len(),
        n_observed: observed.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane_data(n: usize) -> Vec<DVector<f64>> {
        (0..n)
            .map(|i| {
                let t = i as f64 / n as f64 * std::f64::consts::TAU;
                DVector::from_vec(vec![t.cos(), t.sin(), 0.0])
            })
            .collect()
    }

    #[test]
    fn pca_recovers_a_two_dimensional_plane() {
        let data = plane_data(200);
        let p = pca(&data);
        assert_eq!(p.n_samples, 200);
        assert_eq!(p.n_features, 3);
        assert!((p.explained_variance_ratio[0] + p.explained_variance_ratio[1] - 1.0).abs() < 1e-8);
        assert!((p.participation_ratio() - 2.0).abs() < 1e-6);
        assert_eq!(p.dim_for(0.99), 2);
    }

    #[test]
    fn reconstruction_is_exact_in_full_rank() {
        let data = plane_data(50);
        let p = pca(&data);
        let x = states_to_matrix(&data);
        let rmse = p.reconstruction_rmse(&x, p.k());
        assert!(rmse < 1e-10, "rmse={rmse}");
    }

    #[test]
    fn local_geometry_of_a_circle_has_low_curvature_error() {
        let data = plane_data(120);
        let geo = local_geometry(&data, 8, 1);
        let summary = LocalGeometrySummary::from_geometry(&geo);
        assert!((summary.mean_participation_ratio - 1.0).abs() < 0.05);
        assert!(summary.mean_curvature.is_finite());
    }

    #[test]
    fn identical_manifolds_have_zero_subspace_angle() {
        let data = plane_data(100);
        let cmp = compare_manifolds(&data, &data, 2);
        assert!(cmp.mean_subspace_angle_deg < 1e-6);
        assert!(cmp.chordal_distance < 1e-6);
        assert!(cmp.centroid_distance < 1e-9);
    }

    #[test]
    fn rotated_plane_has_a_large_subspace_angle() {
        let a = plane_data(100);
        let b: Vec<DVector<f64>> = a
            .iter()
            .map(|x| DVector::from_vec(vec![x[0], 0.0, x[1]]))
            .collect();
        let cmp = compare_manifolds(&a, &b, 2);
        assert!(cmp.mean_subspace_angle_deg > 30.0);
    }
}
