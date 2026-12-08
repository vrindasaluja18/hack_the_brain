//! Data contract, spike-to-rate reconstruction and reproducible preprocessing.
//!
//! The core input is a [`Dataset`]: a set of trials, each with a
//! `T x N` activity matrix, an optional behavioural matrix and an optional
//! scalar input. Trials keep their identity and context; nothing is shuffled
//! across trial boundaries.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal, Poisson};
use serde::{Deserialize, Serialize};

use crate::manifold::Pca;
use crate::stats;

pub type DataResult<T> = Result<T, String>;

/// Train/test split assigned at the trial level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Split {
    Train,
    Test,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Test => "test",
        }
    }
}

/// One experimental trial. `rates` is `T x N`; `behavior` is `T x P` or empty.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trial {
    pub id: String,
    pub context: String,
    pub rates: Vec<Vec<f64>>,
    pub behavior: Vec<Vec<f64>>,
    pub input: Vec<f64>,
}

impl Trial {
    pub fn n_steps(&self) -> usize {
        self.rates.len()
    }

    pub fn n_neurons(&self) -> usize {
        self.rates.first().map(Vec::len).unwrap_or(0)
    }
}

/// A collection of trials recorded in one session.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Dataset {
    pub neurons: usize,
    /// Bin width in seconds.
    pub bin_size: f64,
    pub trials: Vec<Trial>,
}

impl Dataset {
    pub fn contexts(&self) -> Vec<String> {
        let mut set = BTreeSet::new();
        for t in &self.trials {
            set.insert(t.context.clone());
        }
        set.into_iter().collect()
    }

    pub fn validate(&self) -> DataResult<()> {
        if self.neurons == 0 {
            return Err("dataset has zero neurons".into());
        }
        if self.trials.is_empty() {
            return Err("dataset has no trials".into());
        }
        if !(self.bin_size.is_finite() && self.bin_size > 0.0) {
            return Err("bin_size must be positive and finite".into());
        }
        for t in &self.trials {
            if t.rates.is_empty() {
                return Err(format!("trial {} has no samples", t.id));
            }
            if t.n_neurons() != self.neurons {
                return Err(format!(
                    "trial {} has {} neurons, expected {}",
                    t.id,
                    t.n_neurons(),
                    self.neurons
                ));
            }
            if !t.behavior.is_empty() && t.behavior.len() != t.rates.len() {
                return Err(format!("trial {} behaviour length mismatch", t.id));
            }
            if !t.input.is_empty() && t.input.len() != t.rates.len() {
                return Err(format!("trial {} input length mismatch", t.id));
            }
            for row in &t.rates {
                if row.len() != self.neurons {
                    return Err(format!("trial {} ragged activity matrix", t.id));
                }
                if row.iter().any(|v| !v.is_finite()) {
                    return Err(format!("trial {} contains non-finite activity", t.id));
                }
            }
        }
        Ok(())
    }

    pub fn from_json(path: &Path) -> DataResult<Self> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let ds: Dataset = serde_json::from_str(&text).map_err(|e| format!("invalid JSON: {e}"))?;
        ds.validate()?;
        Ok(ds)
    }

    pub fn to_json(&self, path: &Path) -> DataResult<()> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(path, text).map_err(|e| e.to_string())
    }

    /// Load a long (`trial,time,neuron,count[,context]`) or wide
    /// (`trial,time[,context],n0,n1,...`) CSV.
    pub fn from_csv(path: &Path) -> DataResult<Self> {
        let mut rdr =
            csv::Reader::from_path(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let headers = rdr.headers().map_err(|e| e.to_string())?.clone();
        let lower: Vec<String> = headers.iter().map(|h| h.trim().to_lowercase()).collect();
        let idx = |name: &str| lower.iter().position(|h| h == name);
        let is_long = idx("neuron").is_some()
            && (idx("count").is_some() || idx("rate").is_some() || idx("spikes").is_some());

        if is_long {
            let trial_col = idx("trial").ok_or("long CSV needs a `trial` column")?;
            let time_col = idx("time").ok_or("long CSV needs a `time` column")?;
            let neuron_col = idx("neuron").ok_or("long CSV needs a `neuron` column")?;
            let value_col = idx("count")
                .or_else(|| idx("rate"))
                .or_else(|| idx("spikes"))
                .ok_or("long CSV needs a `count` or `rate` column")?;
            let context_col = idx("context");

            let mut rows: Vec<LongRow> = Vec::new();
            for rec in rdr.records() {
                let rec = rec.map_err(|e| e.to_string())?;
                let trial = rec.get(trial_col).unwrap_or("").trim().to_string();
                if trial.is_empty() {
                    continue;
                }
                let time = parse_f64(rec.get(time_col).unwrap_or(""), "time")?;
                let neuron = rec.get(neuron_col).unwrap_or("").trim().to_string();
                let value = parse_f64(rec.get(value_col).unwrap_or(""), "count")?;
                let context = context_col
                    .and_then(|c| rec.get(c))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("default")
                    .to_string();
                rows.push(LongRow {
                    trial,
                    context,
                    time,
                    neuron,
                    value,
                });
            }
            dataset_from_long(rows)
        } else {
            let trial_col = idx("trial").ok_or("wide CSV needs a `trial` column")?;
            let time_col = idx("time").ok_or("wide CSV needs a `time` column")?;
            let context_col = idx("context");
            let neuron_cols: Vec<usize> = (0..headers.len())
                .filter(|&i| i != trial_col && i != time_col && Some(i) != context_col)
                .collect();
            if neuron_cols.is_empty() {
                return Err("wide CSV has no neuron columns".into());
            }
            let mut groups: BTreeMap<String, WideTrial> = BTreeMap::new();
            for rec in rdr.records() {
                let rec = rec.map_err(|e| e.to_string())?;
                let trial = rec.get(trial_col).unwrap_or("").trim().to_string();
                if trial.is_empty() {
                    continue;
                }
                let time = parse_f64(rec.get(time_col).unwrap_or(""), "time")?;
                let context = context_col
                    .and_then(|c| rec.get(c))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("default")
                    .to_string();
                let values: DataResult<Vec<f64>> = neuron_cols
                    .iter()
                    .map(|&i| parse_f64(rec.get(i).unwrap_or(""), "activity"))
                    .collect();
                groups
                    .entry(trial)
                    .or_insert_with(|| WideTrial {
                        context,
                        rows: Vec::new(),
                    })
                    .rows
                    .push((time, values?));
            }
            let neurons = neuron_cols.len();
            let mut trials = Vec::with_capacity(groups.len());
            let mut all_steps = Vec::new();
            for (id, mut g) in groups {
                g.rows
                    .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                let mut times: Vec<f64> = g.rows.iter().map(|(t, _)| *t).collect();
                dedup_sorted(&mut times);
                let rates = g.rows.into_iter().map(|(_, v)| v).collect();
                all_steps.extend(times.windows(2).map(|w| w[1] - w[0]));
                trials.push(Trial {
                    id,
                    context: g.context,
                    rates,
                    behavior: Vec::new(),
                    input: Vec::new(),
                });
            }
            let bin_size = median_step(&all_steps);
            let ds = Dataset {
                neurons,
                bin_size,
                trials,
            };
            ds.validate()?;
            Ok(ds)
        }
    }

    pub fn to_csv(&self, path: &Path) -> DataResult<()> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut w = csv::Writer::from_path(path).map_err(|e| e.to_string())?;
        w.write_record(["trial", "time", "neuron", "count", "context"])
            .map_err(|e| e.to_string())?;
        for t in &self.trials {
            for (ti, row) in t.rates.iter().enumerate() {
                for (ni, v) in row.iter().enumerate() {
                    w.write_record([
                        t.id.as_str(),
                        &format!("{:.9}", ti as f64 * self.bin_size),
                        &ni.to_string(),
                        &format!("{v:.9}"),
                        t.context.as_str(),
                    ])
                    .map_err(|e| e.to_string())?;
                }
            }
        }
        w.flush().map_err(|e| e.to_string())
    }
}

struct LongRow {
    trial: String,
    context: String,
    time: f64,
    neuron: String,
    value: f64,
}

struct WideTrial {
    context: String,
    rows: Vec<(f64, Vec<f64>)>,
}

fn dataset_from_long(rows: Vec<LongRow>) -> DataResult<Dataset> {
    if rows.is_empty() {
        return Err("CSV contains no data rows".into());
    }
    let neurons: Vec<String> = rows
        .iter()
        .map(|r| r.neuron.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let n = neurons.len();
    let index: BTreeMap<&str, usize> = neurons
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();

    type LongGroup = (String, Vec<(f64, usize, f64)>);
    let mut groups: BTreeMap<String, LongGroup> = BTreeMap::new();
    for r in rows {
        let Some(&ni) = index.get(r.neuron.as_str()) else {
            return Err(format!("unknown neuron {}", r.neuron));
        };
        groups
            .entry(r.trial)
            .or_insert_with(|| (r.context, Vec::new()))
            .1
            .push((r.time, ni, r.value));
    }

    let mut trials = Vec::with_capacity(groups.len());
    let mut all_steps = Vec::new();
    for (id, (context, mut entries)) in groups {
        entries.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut times: Vec<f64> = entries.iter().map(|e| e.0).collect();
        dedup_sorted(&mut times);
        all_steps.extend(times.windows(2).map(|w| w[1] - w[0]));
        let t_index: BTreeMap<u64, usize> = times
            .iter()
            .enumerate()
            .map(|(i, t)| (t.to_bits(), i))
            .collect();
        let mut rates = vec![vec![0.0; n]; times.len()];
        for (time, ni, value) in entries {
            if let Some(&ti) = t_index.get(&time.to_bits()) {
                rates[ti][ni] = value;
            }
        }
        trials.push(Trial {
            id,
            context,
            rates,
            behavior: Vec::new(),
            input: Vec::new(),
        });
    }
    let ds = Dataset {
        neurons: n,
        bin_size: median_step(&all_steps),
        trials,
    };
    ds.validate()?;
    Ok(ds)
}

fn parse_f64(s: &str, what: &str) -> DataResult<f64> {
    s.trim()
        .parse::<f64>()
        .map_err(|_| format!("invalid {what}: {s:?}"))
}

fn dedup_sorted(xs: &mut Vec<f64>) {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
}

fn median_step(steps: &[f64]) -> f64 {
    let valid: Vec<f64> = steps.iter().copied().filter(|s| *s > 0.0).collect();
    let m = stats::median(&valid);
    if m.is_finite() && m > 0.0 {
        m
    } else {
        1.0
    }
}

/// Preprocessing choices that change the geometry; they are stored with the data.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreprocessConfig {
    pub smooth_sigma_bins: f64,
    pub sqrt: bool,
    pub zscore: bool,
    /// Every `test_every`-th trial is held out (per context).
    pub test_every: usize,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            smooth_sigma_bins: 1.5,
            sqrt: true,
            zscore: true,
            test_every: 5,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedTrial {
    pub id: String,
    pub context: String,
    pub split: Split,
    pub rates: Vec<Vec<f64>>,
    pub behavior: Vec<Vec<f64>>,
    pub input: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedDataset {
    pub neurons: usize,
    pub bin_size: f64,
    pub config: PreprocessConfig,
    pub contexts: Vec<String>,
    pub trials: Vec<PreparedTrial>,
}

impl PreparedDataset {
    pub fn context_trials(&self, context: &str, split: Split) -> Vec<&PreparedTrial> {
        self.trials
            .iter()
            .filter(|t| t.context == context && t.split == split)
            .collect()
    }

    /// Stack trials into a `sum(T_i) x N` matrix. Trial boundaries are not
    /// mixed; callers that need per-trial dynamics use [`Self::latent_trials`].
    pub fn stack(&self, context: &str, split: Split) -> DMatrix<f64> {
        let selected = self.context_trials(context, split);
        let rows: usize = selected.iter().map(|t| t.rates.len()).sum();
        let mut data = Vec::with_capacity(rows * self.neurons);
        for t in &selected {
            for row in &t.rates {
                data.extend_from_slice(row);
            }
        }
        if rows == 0 {
            DMatrix::zeros(0, self.neurons)
        } else {
            DMatrix::from_row_slice(rows, self.neurons, &data)
        }
    }

    /// Project each trial separately, preserving trial boundaries.
    pub fn latent_trials(
        &self,
        pca: &Pca,
        context: &str,
        split: Split,
        dim: usize,
    ) -> Vec<DMatrix<f64>> {
        let dim = dim.min(pca.k()).min(self.neurons);
        let comp = pca.components_matrix(dim);
        let mean = DVector::from_vec(pca.mean.clone());
        self.context_trials(context, split)
            .into_iter()
            .map(|t| {
                let mut z = DMatrix::zeros(t.rates.len(), dim);
                for (i, row) in t.rates.iter().enumerate() {
                    let x = DVector::from_row_slice(row) - &mean;
                    let zi = &comp * x;
                    for j in 0..dim {
                        z[(i, j)] = zi[j];
                    }
                }
                z
            })
            .collect()
    }

    pub fn latent_stack(&self, pca: &Pca, context: &str, split: Split, dim: usize) -> DMatrix<f64> {
        let trials = self.latent_trials(pca, context, split, dim);
        let rows: usize = trials.iter().map(|t| t.nrows()).sum();
        let dim = dim.min(pca.k()).min(self.neurons);
        if rows == 0 {
            return DMatrix::zeros(0, dim);
        }
        let mut out = DMatrix::zeros(rows, dim);
        let mut r = 0;
        for t in trials {
            for i in 0..t.nrows() {
                for j in 0..dim {
                    out[(r + i, j)] = t[(i, j)];
                }
            }
            r += t.nrows();
        }
        out
    }
}

/// Apply smoothing, variance stabilisation and train-only z-scoring.
pub fn prepare(dataset: &Dataset, config: &PreprocessConfig) -> DataResult<PreparedDataset> {
    dataset.validate()?;
    let contexts = dataset.contexts();
    let mut splits: BTreeMap<String, Vec<Split>> = BTreeMap::new();
    for c in &contexts {
        let n = dataset.trials.iter().filter(|t| &t.context == c).count();
        let mut s = vec![Split::Train; n];
        if n >= 2 {
            let every = config.test_every.max(2);
            for (i, slot) in s.iter_mut().enumerate() {
                if i % every == every - 1 {
                    *slot = Split::Test;
                }
            }
            if !s.contains(&Split::Test) {
                *s.last_mut().unwrap() = Split::Test;
            }
        }
        splits.insert(c.clone(), s);
    }

    let mut counters: BTreeMap<String, usize> = BTreeMap::new();
    let mut processed: Vec<PreparedTrial> = Vec::with_capacity(dataset.trials.len());
    for t in &dataset.trials {
        let k = counters.entry(t.context.clone()).or_insert(0);
        let split = splits[&t.context][*k];
        *k += 1;
        let mut rates = t.rates.clone();
        if config.smooth_sigma_bins > 0.0 {
            let steps = rates.len();
            let neurons = rates.first().map(Vec::len).unwrap_or(0);
            for j in 0..neurons {
                let col: Vec<f64> = (0..steps).map(|t| rates[t][j]).collect();
                let smoothed = smooth_series(&col, config.smooth_sigma_bins);
                for t in 0..steps {
                    rates[t][j] = smoothed[t];
                }
            }
        }
        if config.sqrt {
            for row in rates.iter_mut() {
                for v in row.iter_mut() {
                    *v = v.max(0.0).sqrt();
                }
            }
        }
        processed.push(PreparedTrial {
            id: t.id.clone(),
            context: t.context.clone(),
            split,
            rates,
            behavior: t.behavior.clone(),
            input: t.input.clone(),
        });
    }

    if config.zscore {
        let mut means = vec![0.0; dataset.neurons];
        let mut stds = vec![1.0; dataset.neurons];
        for (j, (mean, std)) in means.iter_mut().zip(stds.iter_mut()).enumerate() {
            let mut xs = Vec::new();
            for t in &processed {
                if t.split == Split::Train {
                    for row in &t.rates {
                        xs.push(row[j]);
                    }
                }
            }
            *mean = stats::mean(&xs);
            let sd = stats::std_dev(&xs);
            *std = if sd.is_finite() && sd > 1e-8 { sd } else { 1.0 };
        }
        for t in processed.iter_mut() {
            for row in t.rates.iter_mut() {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = (*v - means[j]) / stds[j];
                }
            }
        }
    }

    Ok(PreparedDataset {
        neurons: dataset.neurons,
        bin_size: dataset.bin_size,
        config: config.clone(),
        contexts,
        trials: processed,
    })
}

fn smooth_series(x: &[f64], sigma: f64) -> Vec<f64> {
    if x.is_empty() || sigma <= 0.0 {
        return x.to_vec();
    }
    let radius = (4.0 * sigma).ceil() as isize;
    let kernel: Vec<f64> = (-radius..=radius)
        .map(|i| (-(i as f64).powi(2) / (2.0 * sigma * sigma)).exp())
        .collect();
    let n = x.len();
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut num = 0.0;
        let mut den = 0.0;
        for (k, w) in kernel.iter().enumerate() {
            let j = i as isize + k as isize - radius;
            if j >= 0 && (j as usize) < n {
                num += w * x[j as usize];
                den += w;
            }
        }
        out[i] = if den > 0.0 { num / den } else { x[i] };
    }
    out
}

/// Generate a reproducible three-context benchmark.
///
/// Two contexts share the same ring manifold but rotate at different speeds;
/// a third context is one-dimensional. This is the smallest data set that can
/// distinguish "same geometry, different dynamics" from "different geometry".
pub fn synthetic_demo(
    seed: u64,
    neurons: usize,
    trials_per_context: usize,
    time_steps: usize,
    bin_size: f64,
) -> Dataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).unwrap();
    let small = Normal::new(0.0, 0.02).unwrap();
    let w: Vec<(f64, f64)> = (0..neurons)
        .map(|_| (normal.sample(&mut rng), normal.sample(&mut rng)))
        .collect();
    let b: Vec<f64> = (0..neurons)
        .map(|_| normal.sample(&mut rng) * 0.4)
        .collect();
    let contexts = ["ring_fast", "ring_slow", "line"];
    let mut trials = Vec::new();
    for context in contexts.iter() {
        for ti in 0..trials_per_context {
            let phase = rng.gen_range(0.0..std::f64::consts::TAU);
            let omega = match *context {
                "ring_fast" => 2.0,
                "ring_slow" => 0.7,
                _ => 0.0,
            };
            let mut rates = Vec::with_capacity(time_steps);
            let mut behavior = Vec::with_capacity(time_steps);
            let mut input = vec![0.0; time_steps];
            let pulsed = ti % 4 == 0;
            for (t, input_slot) in input.iter_mut().enumerate().take(time_steps) {
                let time = t as f64 * bin_size;
                let (z0, z1) = if *context == "line" {
                    ((0.6 * time + phase).sin(), 0.0)
                } else {
                    let theta = phase + omega * time;
                    (theta.cos(), theta.sin())
                };
                let mut row = Vec::with_capacity(neurons);
                for j in 0..neurons {
                    let drive = 10.0 + 10.0 * (w[j].0 * z0 + w[j].1 * z1 + b[j]);
                    let rate = drive.clamp(1.0, 100.0);
                    let lambda = (rate * bin_size).max(1e-6);
                    let count = Poisson::new(lambda).unwrap().sample(&mut rng);
                    row.push(count);
                }
                rates.push(row);
                behavior.push(vec![
                    z0 + small.sample(&mut rng),
                    z1 + small.sample(&mut rng),
                ]);
                if pulsed && (40..45).contains(&t) {
                    *input_slot = 1.0;
                }
            }
            trials.push(Trial {
                id: format!("{context}-{ti:02}"),
                context: (*context).to_string(),
                rates,
                behavior,
                input,
            });
        }
    }
    Dataset {
        neurons,
        bin_size,
        trials,
    }
}

/// Write the synthetic benchmark as JSON and long-form CSV.
pub fn write_synthetic_demo(
    dir: &Path,
    seed: u64,
    neurons: usize,
    trials_per_context: usize,
    time_steps: usize,
    bin_size: f64,
) -> DataResult<(std::path::PathBuf, std::path::PathBuf)> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let ds = synthetic_demo(seed, neurons, trials_per_context, time_steps, bin_size);
    let json = dir.join("dataset.json");
    let csv = dir.join("dataset.csv");
    ds.to_json(&json)?;
    ds.to_csv(&csv)?;
    Ok((json, csv))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Dataset {
        Dataset {
            neurons: 2,
            bin_size: 0.1,
            trials: vec![
                Trial {
                    id: "a".into(),
                    context: "x".into(),
                    rates: vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]],
                    behavior: vec![],
                    input: vec![],
                },
                Trial {
                    id: "b".into(),
                    context: "x".into(),
                    rates: vec![vec![2.0, 1.0], vec![4.0, 3.0], vec![6.0, 5.0]],
                    behavior: vec![],
                    input: vec![],
                },
            ],
        }
    }

    #[test]
    fn validate_rejects_ragged_trials() {
        let mut ds = tiny();
        ds.trials[0].rates[1].push(9.0);
        assert!(ds.validate().is_err());
    }

    #[test]
    fn long_csv_roundtrip() {
        let dir = std::env::temp_dir().join(format!("htb_data_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("toy.csv");
        tiny().to_csv(&path).unwrap();
        let back = Dataset::from_csv(&path).unwrap();
        assert_eq!(back.neurons, 2);
        assert_eq!(back.trials.len(), 2);
        assert!((back.bin_size - 0.1).abs() < 1e-9);
        assert_eq!(back.contexts(), vec!["x".to_string()]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prepare_keeps_trial_boundaries_and_splits() {
        let ds = synthetic_demo(1, 8, 6, 40, 0.02);
        let prep = prepare(&ds, &PreprocessConfig::default()).unwrap();
        assert_eq!(prep.contexts.len(), 3);
        for c in &prep.contexts {
            let train = prep.context_trials(c, Split::Train);
            let test = prep.context_trials(c, Split::Test);
            assert!(!train.is_empty(), "no train trials for {c}");
            assert!(!test.is_empty(), "no test trials for {c}");
        }
        let stacked = prep.stack("ring_fast", Split::Train);
        assert_eq!(stacked.ncols(), 8);
        assert!(stacked.nrows() > 0);
    }

    #[test]
    fn smoothing_preserves_constant_series() {
        let x = vec![3.0; 20];
        let y = smooth_series(&x, 2.0);
        assert!(y.iter().all(|v| (v - 3.0).abs() < 1e-12));
    }
}
