//! Reproducible experiment records and small serialization helpers.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::integrate::Trajectory;

pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// A single reproducible experiment: its configuration, metrics and identity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExperimentRecord {
    /// Deterministic content hash of name, seed, config, metrics and crate version.
    pub id: String,
    pub name: String,
    pub created_unix: u64,
    pub seed: u64,
    pub crate_version: String,
    pub config: serde_json::Value,
    pub metrics: BTreeMap<String, f64>,
    pub notes: Vec<String>,
}

impl ExperimentRecord {
    pub fn new(
        name: impl Into<String>,
        seed: u64,
        config: serde_json::Value,
        metrics: BTreeMap<String, f64>,
    ) -> Self {
        let name = name.into();
        let canonical = serde_json::to_string(&serde_json::json!({
            "name": name,
            "seed": seed,
            "config": config,
            "metrics": metrics,
            "version": CRATE_VERSION,
        }))
        .unwrap_or_default();
        let mut hasher = Sha256::new();
        hasher.update(canonical.as_bytes());
        let id = format!("{:x}", hasher.finalize());
        Self {
            id,
            name,
            created_unix: now_unix(),
            seed,
            crate_version: CRATE_VERSION.to_string(),
            config,
            metrics,
            notes: Vec::new(),
        }
    }

    pub fn with_notes(mut self, notes: Vec<String>) -> Self {
        self.notes = notes;
        self
    }

    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, self.to_json_pretty())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub id: String,
    pub name: String,
    pub path: String,
    pub metrics: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunManifest {
    pub generated_unix: u64,
    pub crate_version: String,
    pub entries: Vec<ManifestEntry>,
}

impl RunManifest {
    pub fn new() -> Self {
        Self {
            generated_unix: now_unix(),
            crate_version: CRATE_VERSION.to_string(),
            entries: Vec::new(),
        }
    }

    pub fn add(&mut self, record: &ExperimentRecord, path: impl Into<String>) {
        self.entries.push(ManifestEntry {
            id: record.id.clone(),
            name: record.name.clone(),
            path: path.into(),
            metrics: record.metrics.clone(),
        });
    }

    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_string_pretty(self).unwrap_or_default())
    }
}

impl Default for RunManifest {
    fn default() -> Self {
        Self::new()
    }
}

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Write a trajectory as CSV with a time column and one column per state.
pub fn trajectory_to_csv(traj: &Trajectory, path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let d = traj.dim();
    let mut out = String::new();
    out.push('t');
    for j in 0..d {
        let name = if j < d / 2 {
            format!("E{}", j)
        } else {
            format!("I{}", j - d / 2)
        };
        out.push(',');
        out.push_str(&name);
    }
    out.push('\n');
    for (i, state) in traj.states.iter().enumerate() {
        out.push_str(&format!("{:.6}", traj.t[i]));
        for v in state.iter() {
            out.push_str(&format!(",{:.8}", v));
        }
        out.push('\n');
    }
    fs::write(path, out)
}

pub fn write_text(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_id_is_deterministic() {
        let metrics = BTreeMap::new();
        let cfg = serde_json::json!({"a": 1});
        let a = ExperimentRecord::new("x", 1, cfg.clone(), metrics.clone());
        let b = ExperimentRecord::new("x", 1, cfg, metrics);
        assert_eq!(a.id, b.id);
        assert_eq!(a.id.len(), 64);
    }

    #[test]
    fn record_id_changes_with_seed_or_config() {
        let metrics = BTreeMap::new();
        let a = ExperimentRecord::new("x", 1, serde_json::json!({"a": 1}), metrics.clone());
        let b = ExperimentRecord::new("x", 2, serde_json::json!({"a": 1}), metrics.clone());
        let c = ExperimentRecord::new("x", 1, serde_json::json!({"a": 2}), metrics);

        assert_ne!(a.id, b.id);
        assert_ne!(a.id, c.id);
    }

    #[test]
    fn record_id_changes_with_metrics() {
        let mut quiet = BTreeMap::new();
        quiet.insert("recovered".to_string(), 1.0);
        let mut switched = BTreeMap::new();
        switched.insert("recovered".to_string(), 0.0);
        let cfg = serde_json::json!({"a": 1});
        let a = ExperimentRecord::new("x", 1, cfg.clone(), quiet);
        let b = ExperimentRecord::new("x", 1, cfg, switched);
        assert_ne!(a.id, b.id);
    }

    #[test]
    fn manifest_roundtrips() {
        let mut m = RunManifest::new();
        let r = ExperimentRecord::new("y", 3, serde_json::json!({}), BTreeMap::new());
        m.add(&r, "results/y/record.json");
        let s = serde_json::to_string(&m).unwrap();
        let back: RunManifest = serde_json::from_str(&s).unwrap();
        assert_eq!(back.entries.len(), 1);
        assert_eq!(back.entries[0].id, r.id);
    }
}
