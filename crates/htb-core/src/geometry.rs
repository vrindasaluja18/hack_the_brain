//! Geometry engine: linear and nonlinear latent representations, dimensionality,
//! reconstruction error, null models and subspace comparison.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::manifold::{pca_from_matrix, Pca};
use crate::stats;

/// Summary of the geometry of one population-activity matrix.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GeometryReport {
    pub n_samples: usize,
    pub n_features: usize,
    pub participation_ratio: f64,
    pub dim90: usize,
    pub dim95: usize,
    pub explained_variance: Vec<f64>,
    /// `(k, rmse)` on held-out samples.
    pub reconstruction_rmse: Vec<(usize, f64)>,
    pub null_participation_ratio: f64,
    pub null_pr_z: f64,
    /// First two PCA scores (subsampled for the report).
    pub pca_embedding: Vec<Vec<f64>>,
    pub diffusion_embedding: Vec<Vec<f64>>,
    pub isomap_embedding: Vec<Vec<f64>>,
    pub points_used: usize,
}

impl GeometryReport {
    pub fn empty() -> Self {
        Self {
            n_samples: 0,
            n_features: 0,
            participation_ratio: 0.0,
            dim90: 0,
            dim95: 0,
            explained_variance: Vec::new(),
            reconstruction_rmse: Vec::new(),
            null_participation_ratio: 0.0,
            null_pr_z: 0.0,
            pca_embedding: Vec::new(),
            diffusion_embedding: Vec::new(),
            isomap_embedding: Vec::new(),
            points_used: 0,
        }
    }
}

/// Fit PCA on `train`, evaluate reconstruction on `test`, and compare
/// dimensionality against circular-shift surrogates.
pub fn analyze(train: &DMatrix<f64>, test: &DMatrix<f64>, seed: u64) -> GeometryReport {
    if train.nrows() < 2 || train.ncols() < 2 {
        return GeometryReport::empty();
    }
    let pca = pca_from_matrix(train);
    let participation_ratio = pca.participation_ratio();
    let dim90 = pca.dim_for(0.90);
    let dim95 = pca.dim_for(0.95);
    let explained_variance = pca
        .explained_variance_ratio
        .iter()
        .take(10)
        .copied()
        .collect();

    let max_k = pca.k().min(10);
    let mut reconstruction_rmse = Vec::new();
    for k in 1..=max_k {
        let rmse = if test.nrows() > 0 && test.ncols() == pca.n_features {
            let z = project_matrix(&pca, test, k);
            let rec = reconstruct_matrix(&pca, &z, k);
            rms(&(test - rec))
        } else {
            f64::NAN
        };
        reconstruction_rmse.push((k, rmse));
    }

    let (null_mean, null_std) = null_participation_ratio(train, 24, seed);
    let null_pr_z = if null_std > 1e-12 {
        (participation_ratio - null_mean) / null_std
    } else {
        0.0
    };

    let scores = subsample_rows(&pca.scores, 300);
    let points_used = scores.nrows();
    let pca_embedding = matrix_to_vecs(&scores, 2);
    let feature_dim = scores.ncols().clamp(1, 6);
    let cloud = scores.columns(0, feature_dim).into_owned();
    let diffusion = diffusion_map(&cloud, 2, None);
    let isomap_emb = isomap(&cloud, 8, 2);

    GeometryReport {
        n_samples: train.nrows(),
        n_features: train.ncols(),
        participation_ratio,
        dim90,
        dim95,
        explained_variance,
        reconstruction_rmse,
        null_participation_ratio: null_mean,
        null_pr_z,
        pca_embedding,
        diffusion_embedding: matrix_to_vecs(&diffusion, 2),
        isomap_embedding: matrix_to_vecs(&isomap_emb, 2),
        points_used,
    }
}

/// Project rows of `x` onto the first `k` components of a fitted PCA.
pub fn project_matrix(pca: &Pca, x: &DMatrix<f64>, k: usize) -> DMatrix<f64> {
    let k = k.min(pca.k()).min(pca.n_features);
    let comp = pca.components_matrix(k);
    let mean = DVector::from_vec(pca.mean.clone());
    let mut z = DMatrix::zeros(x.nrows(), k);
    for i in 0..x.nrows() {
        let row = DVector::from_row_slice(&x.row(i).iter().copied().collect::<Vec<_>>());
        let zi = &comp * (row - &mean);
        for j in 0..k {
            z[(i, j)] = zi[j];
        }
    }
    z
}

/// Reconstruct from latent scores using the first `k` components.
pub fn reconstruct_matrix(pca: &Pca, z: &DMatrix<f64>, k: usize) -> DMatrix<f64> {
    let k = k.min(pca.k()).min(pca.n_features);
    let comp = pca.components_matrix(k);
    let mean = DVector::from_vec(pca.mean.clone());
    let mut out = DMatrix::zeros(z.nrows(), pca.n_features);
    for i in 0..z.nrows() {
        let mut row = mean.clone();
        for l in 0..k {
            for j in 0..pca.n_features {
                row[j] += z[(i, l)] * comp[(l, j)];
            }
        }
        for j in 0..pca.n_features {
            out[(i, j)] = row[j];
        }
    }
    out
}

fn rms(m: &DMatrix<f64>) -> f64 {
    if m.nrows() == 0 || m.ncols() == 0 {
        return f64::NAN;
    }
    (m.norm_squared() / (m.nrows() * m.ncols()) as f64).sqrt()
}

fn subsample_rows(m: &DMatrix<f64>, max_rows: usize) -> DMatrix<f64> {
    let n = m.nrows();
    if n <= max_rows || max_rows == 0 {
        return m.clone();
    }
    let stride = (n as f64 / max_rows as f64).ceil() as usize;
    let rows: Vec<usize> = (0..n).step_by(stride).take(max_rows).collect();
    let mut out = DMatrix::zeros(rows.len(), m.ncols());
    for (i, &r) in rows.iter().enumerate() {
        for j in 0..m.ncols() {
            out[(i, j)] = m[(r, j)];
        }
    }
    out
}

fn matrix_to_vecs(m: &DMatrix<f64>, dim: usize) -> Vec<Vec<f64>> {
    let dim = dim.min(m.ncols());
    (0..m.nrows())
        .map(|i| (0..dim).map(|j| m[(i, j)]).collect())
        .collect()
}

/// Choose a latent dimension by parallel analysis: keep components whose
/// eigenvalue exceeds the 95th percentile of circular-shift surrogates.
pub fn select_dimension(train: &DMatrix<f64>, max_dim: usize, n_null: usize, seed: u64) -> usize {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    let pca = pca_from_matrix(train);
    let observed: Vec<f64> = pca.singular_values.iter().map(|s| s * s).collect();
    let max_dim = max_dim.min(observed.len()).max(1);
    if n_null == 0 || train.nrows() < 3 {
        return max_dim;
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut null: Vec<Vec<f64>> = Vec::with_capacity(n_null);
    for _ in 0..n_null {
        let mut surrogate = train.clone();
        for j in 0..surrogate.ncols() {
            let shift = rng.gen_range(0..surrogate.nrows());
            let col: Vec<f64> = (0..surrogate.nrows())
                .map(|i| train[((i + shift) % surrogate.nrows(), j)])
                .collect();
            for (i, v) in col.into_iter().enumerate() {
                surrogate[(i, j)] = v;
            }
        }
        let p = pca_from_matrix(&surrogate);
        let mut vals: Vec<f64> = p.singular_values.iter().map(|s| s * s).collect();
        vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        null.push(vals);
    }
    let mut keep = 0;
    for (i, &obs) in observed.iter().enumerate().take(max_dim) {
        let mut thresholds: Vec<f64> = null.iter().filter_map(|v| v.get(i).copied()).collect();
        thresholds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let threshold = stats::quantile(&thresholds, 0.95);
        if obs > threshold {
            keep = i + 1;
        } else {
            break;
        }
    }
    if keep < 2
        && observed.len() >= 2
        && pca.explained_variance_ratio.get(1).copied().unwrap_or(0.0) > 0.15
    {
        keep = 2;
    }
    keep.max(1).min(max_dim)
}

/// Mean and standard deviation of the participation ratio under independent
/// circular shifts of each neuron's time series.
pub fn null_participation_ratio(train: &DMatrix<f64>, n_null: usize, seed: u64) -> (f64, f64) {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    if n_null == 0 || train.nrows() < 3 {
        return (0.0, 0.0);
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let mut vals = Vec::with_capacity(n_null);
    for _ in 0..n_null {
        let mut surrogate = train.clone();
        for j in 0..surrogate.ncols() {
            let shift = rng.gen_range(0..surrogate.nrows());
            let col: Vec<f64> = (0..surrogate.nrows())
                .map(|i| train[((i + shift) % surrogate.nrows(), j)])
                .collect();
            for (i, v) in col.into_iter().enumerate() {
                surrogate[(i, j)] = v;
            }
        }
        vals.push(pca_from_matrix(&surrogate).participation_ratio());
    }
    (stats::mean(&vals), stats::std_dev(&vals))
}

/// Diffusion-map embedding of a point cloud (Gaussian kernel, symmetric
/// normalisation, median-distance bandwidth). Returns `n x dim` coordinates.
pub fn diffusion_map(points: &DMatrix<f64>, dim: usize, epsilon: Option<f64>) -> DMatrix<f64> {
    use nalgebra::linalg::SymmetricEigen;
    let n = points.nrows();
    if n < 3 || dim == 0 {
        return DMatrix::zeros(n, dim);
    }
    let mut d2 = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in (i + 1)..n {
            let d = (&points.row(i).transpose() - &points.row(j).transpose()).norm_squared();
            d2[(i, j)] = d;
            d2[(j, i)] = d;
        }
    }
    let eps = epsilon.unwrap_or_else(|| {
        let mut vals = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in (i + 1)..n {
                vals.push(d2[(i, j)]);
            }
        }
        let m = stats::median(&vals);
        if m.is_finite() && m > 1e-12 {
            m
        } else {
            1.0
        }
    });
    let mut k = DMatrix::zeros(n, n);
    let mut deg = vec![0.0; n];
    for i in 0..n {
        for j in 0..n {
            let v = (-d2[(i, j)] / eps).exp();
            k[(i, j)] = v;
            deg[i] += v;
        }
    }
    let mut s = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let di = deg[i].max(1e-12).sqrt();
            let dj = deg[j].max(1e-12).sqrt();
            s[(i, j)] = k[(i, j)] / (di * dj);
        }
    }
    let eig = SymmetricEigen::new(s);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        eig.eigenvalues[b]
            .partial_cmp(&eig.eigenvalues[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut out = DMatrix::zeros(n, dim);
    for (m, &idx) in order.iter().skip(1).take(dim).enumerate() {
        let lambda = eig.eigenvalues[idx].max(0.0).sqrt();
        for i in 0..n {
            out[(i, m)] = eig.eigenvectors[(i, idx)] / deg[i].max(1e-12).sqrt() * lambda;
        }
    }
    normalize_columns(&mut out);
    out
}

/// Isomap embedding: k-nearest-neighbour graph, geodesic distances, classical
/// multidimensional scaling. Returns `n x dim` coordinates.
pub fn isomap(points: &DMatrix<f64>, k: usize, dim: usize) -> DMatrix<f64> {
    use nalgebra::linalg::SymmetricEigen;
    let n = points.nrows();
    if n < 3 || dim == 0 {
        return DMatrix::zeros(n, dim);
    }
    let k = k.clamp(1, n - 1);
    let mut dist = DMatrix::from_element(n, n, f64::INFINITY);
    for i in 0..n {
        dist[(i, i)] = 0.0;
        let mut ds: Vec<(f64, usize)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| {
                let d = (&points.row(i).transpose() - &points.row(j).transpose()).norm();
                (d, j)
            })
            .collect();
        ds.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for &(d, j) in ds.iter().take(k) {
            dist[(i, j)] = d;
            dist[(j, i)] = d;
        }
    }
    for kk in 0..n {
        for i in 0..n {
            for j in 0..n {
                let via = dist[(i, kk)] + dist[(kk, j)];
                if via < dist[(i, j)] {
                    dist[(i, j)] = via;
                }
            }
        }
    }
    let max_finite = dist
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0, f64::max);
    let fill = if max_finite > 0.0 {
        max_finite * 2.0
    } else {
        1.0
    };
    for v in dist.iter_mut() {
        if !v.is_finite() {
            *v = fill;
        }
    }
    let d2 = dist.map(|v| v * v);
    let row_mean: Vec<f64> = (0..n)
        .map(|i| (0..n).map(|j| d2[(i, j)]).sum::<f64>() / n as f64)
        .collect();
    let total_mean: f64 = row_mean.iter().sum::<f64>() / n as f64;
    let mut b = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] = -0.5 * (d2[(i, j)] - row_mean[i] - row_mean[j] + total_mean);
        }
    }
    let eig = SymmetricEigen::new(b);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &c| {
        eig.eigenvalues[c]
            .partial_cmp(&eig.eigenvalues[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut out = DMatrix::zeros(n, dim);
    for (m, &idx) in order.iter().take(dim).enumerate() {
        let lambda = eig.eigenvalues[idx].max(0.0).sqrt();
        for i in 0..n {
            out[(i, m)] = eig.eigenvectors[(i, idx)] * lambda;
        }
    }
    normalize_columns(&mut out);
    out
}

fn normalize_columns(m: &mut DMatrix<f64>) {
    for j in 0..m.ncols() {
        let col: Vec<f64> = (0..m.nrows()).map(|i| m[(i, j)]).collect();
        let mean = stats::mean(&col);
        let sd = stats::std_dev(&col);
        if sd > 1e-12 {
            for i in 0..m.nrows() {
                m[(i, j)] = (m[(i, j)] - mean) / sd;
            }
        }
    }
}

/// Similarity of the first `k` PCA subspaces, in `[0, 1]`.
pub fn subspace_similarity(a: &Pca, b: &Pca, k: usize) -> f64 {
    let k = k.min(a.k()).min(b.k());
    if k == 0 {
        return 0.0;
    }
    let qa = a.components_matrix(k);
    let qb = b.components_matrix(k);
    let angles = crate::manifold::principal_angles_deg(&qa, &qb);
    let mean = stats::mean(&angles);
    (1.0 - mean / 90.0).clamp(0.0, 1.0)
}

/// Similarity of the explained-variance spectra (first ten components).
pub fn spectrum_similarity(a: &Pca, b: &Pca) -> f64 {
    let n = a
        .explained_variance_ratio
        .len()
        .min(b.explained_variance_ratio.len())
        .min(10);
    if n == 0 {
        return 0.0;
    }
    let l1: f64 = (0..n)
        .map(|i| (a.explained_variance_ratio[i] - b.explained_variance_ratio[i]).abs())
        .sum();
    (1.0 - 0.5 * l1).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circle(n: usize) -> DMatrix<f64> {
        let mut m = DMatrix::zeros(n, 3);
        for i in 0..n {
            let th = std::f64::consts::TAU * i as f64 / n as f64;
            m[(i, 0)] = th.cos();
            m[(i, 1)] = th.sin();
            m[(i, 2)] = 0.1 * (3.0 * th).sin();
        }
        m
    }

    #[test]
    fn pca_plane_has_dimension_two() {
        let n = 80;
        let mut m = DMatrix::zeros(n, 4);
        for i in 0..n {
            let a = i as f64 / n as f64;
            let b = (i as f64 * 0.37).sin();
            m[(i, 0)] = a;
            m[(i, 1)] = b;
            m[(i, 2)] = 0.5 * a + 0.5 * b;
            m[(i, 3)] = 0.0;
        }
        let report = analyze(&m, &m, 1);
        assert_eq!(report.dim90, 2);
        let rmse2 = report
            .reconstruction_rmse
            .iter()
            .find(|(k, _)| *k == 2)
            .map(|(_, v)| *v)
            .unwrap();
        assert!(rmse2 < 1e-9, "rmse {rmse2}");
    }

    #[test]
    fn diffusion_map_unrolls_a_circle() {
        let m = circle(60);
        let emb = diffusion_map(&m, 2, None);
        assert_eq!(emb.nrows(), 60);
        let c0: Vec<f64> = (0..60).map(|i| m[(i, 0)]).collect();
        let e0: Vec<f64> = (0..60).map(|i| emb[(i, 0)]).collect();
        let e1: Vec<f64> = (0..60).map(|i| emb[(i, 1)]).collect();
        let r = stats::pearson(&c0, &e0)
            .abs()
            .max(stats::pearson(&c0, &e1).abs());
        assert!(r > 0.8, "circle correlation {r}");
    }

    #[test]
    fn isomap_unrolls_a_circle() {
        let m = circle(60);
        let emb = isomap(&m, 8, 2);
        let c0: Vec<f64> = (0..60).map(|i| m[(i, 0)]).collect();
        let e0: Vec<f64> = (0..60).map(|i| emb[(i, 0)]).collect();
        let e1: Vec<f64> = (0..60).map(|i| emb[(i, 1)]).collect();
        let r = stats::pearson(&c0, &e0)
            .abs()
            .max(stats::pearson(&c0, &e1).abs());
        assert!(r > 0.7, "circle correlation {r}");
    }

    #[test]
    fn identical_subspaces_have_similarity_one() {
        let m = circle(40);
        let a = pca_from_matrix(&m);
        let b = pca_from_matrix(&m);
        assert!((subspace_similarity(&a, &b, 2) - 1.0).abs() < 1e-9);
        assert!((spectrum_similarity(&a, &b) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn null_participation_is_finite() {
        let m = circle(50);
        let (mean, sd) = null_participation_ratio(&m, 5, 2);
        assert!(mean.is_finite());
        assert!(sd.is_finite());
    }
}
