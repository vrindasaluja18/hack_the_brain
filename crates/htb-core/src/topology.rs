//! Topology engine: Vietoris-Rips persistence in dimensions 0 and 1,
//! persistence diagrams, Betti curves and shuffled-data nulls.
//!
//! The implementation is deliberately small and dependency-free. It is
//! intended for latent point clouds of at most a few hundred samples, not for
//! large-scale simplicial complexes.

use std::collections::HashMap;

use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::stats;

/// One persistence interval. `death = None` means the feature survives to the
/// largest filtration value in the sample.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PersistencePair {
    pub dim: usize,
    pub birth: f64,
    pub death: Option<f64>,
}

impl PersistencePair {
    pub fn persistence(&self, max_filtration: f64) -> f64 {
        self.death.unwrap_or(max_filtration) - self.birth
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TopologyReport {
    pub n_points: usize,
    pub pairs: Vec<PersistencePair>,
    pub betti0: Vec<(f64, usize)>,
    pub betti1: Vec<(f64, usize)>,
    pub max_h1_lifetime: f64,
    pub total_h1_persistence: f64,
    pub null_max_h1_lifetime: f64,
    pub null_p95_h1_lifetime: f64,
}

impl TopologyReport {
    pub fn empty() -> Self {
        Self {
            n_points: 0,
            pairs: Vec::new(),
            betti0: Vec::new(),
            betti1: Vec::new(),
            max_h1_lifetime: 0.0,
            total_h1_persistence: 0.0,
            null_max_h1_lifetime: 0.0,
            null_p95_h1_lifetime: 0.0,
        }
    }
}

/// Persistence of a point cloud, with an optional shuffled-data null.
pub fn analyze(
    points: &DMatrix<f64>,
    max_points: usize,
    n_null: usize,
    seed: u64,
) -> TopologyReport {
    let mut report = rips(points, max_points);
    if n_null > 0 && report.n_points >= 4 {
        let (mean, p95) = null_max_h1(points, max_points, n_null, seed);
        report.null_max_h1_lifetime = mean;
        report.null_p95_h1_lifetime = p95;
    }
    report
}

/// Vietoris-Rips persistence in dimensions 0 and 1.
pub fn rips(points: &DMatrix<f64>, max_points: usize) -> TopologyReport {
    let cloud = subsample(points, max_points);
    let n = cloud.nrows();
    if n < 3 {
        return TopologyReport {
            n_points: n,
            ..TopologyReport::empty()
        };
    }
    let mut dist = DMatrix::zeros(n, n);
    let mut edges: Vec<(f64, usize, usize)> = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let d = (&cloud.row(i).transpose() - &cloud.row(j).transpose()).norm();
            dist[(i, j)] = d;
            dist[(j, i)] = d;
            edges.push((d, i, j));
        }
    }
    edges.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let edge_dist: Vec<f64> = edges.iter().map(|e| e.0).collect();
    let max_dist = edge_dist.last().copied().unwrap_or(0.0);
    let mut edge_index: HashMap<(usize, usize), usize> = HashMap::new();
    for (k, (_, i, j)) in edges.iter().enumerate() {
        edge_index.insert((*i, *j), k);
    }

    let mut uf = UnionFind::new(n);
    let mut pairs: Vec<PersistencePair> = Vec::new();
    let mut cycle_birth: HashMap<usize, f64> = HashMap::new();
    for (k, (d, i, j)) in edges.iter().enumerate() {
        if uf.union(*i, *j) {
            pairs.push(PersistencePair {
                dim: 0,
                birth: 0.0,
                death: Some(*d),
            });
        } else {
            cycle_birth.insert(k, *d);
        }
    }
    let roots = uf.roots();
    for _ in 0..roots {
        pairs.push(PersistencePair {
            dim: 0,
            birth: 0.0,
            death: None,
        });
    }

    let mut triangles: Vec<(f64, usize, usize, usize)> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                let eij = edge_index[&(i, j)];
                let eik = edge_index[&(i, k)];
                let ejk = edge_index[&(j, k)];
                let f = edge_dist[eij].max(edge_dist[eik]).max(edge_dist[ejk]);
                triangles.push((f, eij, eik, ejk));
            }
        }
    }
    triangles.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| (a.1, a.2, a.3).cmp(&(b.1, b.2, b.3)))
    });

    let mut pivot: HashMap<usize, Vec<usize>> = HashMap::new();
    for (f, e0, e1, e2) in triangles {
        let mut col = vec![e0, e1, e2];
        loop {
            col.sort_unstable();
            let Some(&p) = col.last() else { break };
            if let Some(other) = pivot.get(&p) {
                col = xor_sorted(&col, other);
            } else {
                pivot.insert(p, col.clone());
                if let Some(birth) = cycle_birth.remove(&p) {
                    pairs.push(PersistencePair {
                        dim: 1,
                        birth,
                        death: Some(f),
                    });
                }
                break;
            }
        }
    }
    for (_, birth) in cycle_birth {
        pairs.push(PersistencePair {
            dim: 1,
            birth,
            death: None,
        });
    }

    let max_h1_lifetime = pairs
        .iter()
        .filter(|p| p.dim == 1)
        .map(|p| p.persistence(max_dist))
        .fold(0.0, f64::max);
    let total_h1_persistence = pairs
        .iter()
        .filter(|p| p.dim == 1)
        .map(|p| p.persistence(max_dist).max(0.0))
        .sum();

    let mut betti0 = Vec::new();
    let mut betti1 = Vec::new();
    let steps = 40;
    for s in 0..=steps {
        let eps = max_dist * s as f64 / steps as f64;
        let finite_deaths = pairs
            .iter()
            .filter(|p| p.dim == 0)
            .filter(|p| p.death.map(|d| d <= eps).unwrap_or(false))
            .count();
        let b0 = n.saturating_sub(finite_deaths);
        let b1 = pairs
            .iter()
            .filter(|p| p.dim == 1)
            .filter(|p| p.birth <= eps && p.death.map(|d| d > eps).unwrap_or(true))
            .count();
        betti0.push((eps, b0));
        betti1.push((eps, b1));
    }

    TopologyReport {
        n_points: n,
        pairs,
        betti0,
        betti1,
        max_h1_lifetime,
        total_h1_persistence,
        null_max_h1_lifetime: 0.0,
        null_p95_h1_lifetime: 0.0,
    }
}

fn subsample(points: &DMatrix<f64>, max_points: usize) -> DMatrix<f64> {
    let n = points.nrows();
    if n <= max_points || max_points == 0 {
        return points.clone();
    }
    let stride = (n as f64 / max_points as f64).ceil() as usize;
    let rows: Vec<usize> = (0..n).step_by(stride).take(max_points).collect();
    let mut out = DMatrix::zeros(rows.len(), points.ncols());
    for (i, &r) in rows.iter().enumerate() {
        for j in 0..points.ncols() {
            out[(i, j)] = points[(r, j)];
        }
    }
    out
}

fn null_max_h1(points: &DMatrix<f64>, max_points: usize, n_null: usize, seed: u64) -> (f64, f64) {
    let cloud = subsample(points, max_points);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut vals = Vec::with_capacity(n_null);
    for _ in 0..n_null {
        let mut shuffled = cloud.clone();
        for j in 0..shuffled.ncols() {
            let mut col: Vec<f64> = (0..shuffled.nrows()).map(|i| cloud[(i, j)]).collect();
            for i in (1..col.len()).rev() {
                let k = rng.gen_range(0..=i);
                col.swap(i, k);
            }
            for (i, v) in col.into_iter().enumerate() {
                shuffled[(i, j)] = v;
            }
        }
        vals.push(rips(&shuffled, max_points).max_h1_lifetime);
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (stats::mean(&vals), stats::quantile(&vals, 0.95))
}

fn xor_sorted(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            let root = self.find(self.parent[x]);
            self.parent[x] = root;
        }
        self.parent[x]
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return false;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
        true
    }

    fn roots(&mut self) -> usize {
        (0..self.parent.len())
            .filter(|&i| self.find(i) == i)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_distr::{Distribution, Normal};

    fn circle(n: usize) -> DMatrix<f64> {
        let mut m = DMatrix::zeros(n, 2);
        for i in 0..n {
            let th = std::f64::consts::TAU * i as f64 / n as f64;
            m[(i, 0)] = th.cos();
            m[(i, 1)] = th.sin();
        }
        m
    }

    #[test]
    fn circle_has_a_long_h1_bar() {
        let report = rips(&circle(40), 48);
        assert!(report.max_h1_lifetime > 0.5, "{}", report.max_h1_lifetime);
        assert!(report.betti1.iter().any(|(_, b)| *b >= 1));
        assert!(report.pairs.iter().any(|p| p.dim == 1));
    }

    #[test]
    fn gaussian_cloud_has_shorter_h1_than_circle() {
        let mut rng = StdRng::seed_from_u64(3);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let mut m = DMatrix::zeros(40, 2);
        for i in 0..40 {
            m[(i, 0)] = normal.sample(&mut rng);
            m[(i, 1)] = normal.sample(&mut rng);
        }
        let g = rips(&m, 48).max_h1_lifetime;
        let c = rips(&circle(40), 48).max_h1_lifetime;
        assert!(c > g, "circle {c}, gaussian {g}");
    }

    #[test]
    fn null_is_finite() {
        let report = analyze(&circle(30), 32, 3, 7);
        assert!(report.null_max_h1_lifetime.is_finite());
        assert!(report.null_p95_h1_lifetime >= report.null_max_h1_lifetime - 1e-9);
    }

    #[test]
    fn xor_of_sorted_sets() {
        assert_eq!(xor_sorted(&[1, 3, 5], &[2, 3, 4]), vec![1, 2, 4, 5]);
        assert_eq!(xor_sorted(&[1, 2], &[1, 2]), Vec::<usize>::new());
    }
}
