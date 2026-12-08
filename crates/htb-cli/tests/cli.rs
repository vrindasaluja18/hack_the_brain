use std::path::PathBuf;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_hack-the-brain")
}

fn scratch(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("htb-cli-{}-{}", std::process::id(), name))
}

#[test]
fn simulate_writes_a_reproducible_record_and_figures() {
    let out = scratch("simulate");
    let _ = std::fs::remove_dir_all(&out);
    let status = Command::new(bin())
        .args([
            "simulate",
            "--preset",
            "classic",
            "--duration",
            "20",
            "--dt",
            "0.02",
            "--out",
        ])
        .arg(&out)
        .status()
        .expect("failed to run hack-the-brain");
    assert!(status.success());

    for file in [
        "record.json",
        "activity.svg",
        "phase_plane.svg",
        "trajectory.csv",
    ] {
        assert!(out.join(file).exists(), "missing {file}");
    }
    let record = std::fs::read_to_string(out.join("record.json")).unwrap();
    assert!(record.contains("\"name\": \"simulate\""));
    assert!(record.contains("\"id\":"));

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn manifold_reports_low_dimensional_structure() {
    let out = scratch("manifold");
    let _ = std::fs::remove_dir_all(&out);
    let status = Command::new(bin())
        .args([
            "manifold",
            "--preset",
            "ring",
            "--n",
            "6",
            "--trials",
            "30",
            "--duration",
            "20",
            "--out",
        ])
        .arg(&out)
        .status()
        .expect("failed to run hack-the-brain");
    assert!(status.success());

    let text = std::fs::read_to_string(out.join("manifold.json")).unwrap();
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    let pr = doc["summary"]["participation_ratio"].as_f64().unwrap();
    let features = doc["summary"]["n_features"].as_f64().unwrap();
    assert!(
        pr >= 1.0 && pr <= features,
        "participation ratio {pr} out of range"
    );

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn demo_and_pipeline_report_a_geometry_dynamics_dissociation() {
    let dir = scratch("pipeline");
    let _ = std::fs::remove_dir_all(&dir);
    let status = Command::new(bin())
        .args(["demo", "--out"])
        .arg(&dir)
        .args(["--neurons", "12", "--trials", "8", "--steps", "120"])
        .status()
        .expect("failed to run demo");
    assert!(status.success());

    let out = dir.join("report");
    let status = Command::new(bin())
        .args(["pipeline", "--input"])
        .arg(dir.join("dataset.json"))
        .args(["--out"])
        .arg(&out)
        .args(["--smooth", "2.0", "--horizon", "8"])
        .status()
        .expect("failed to run pipeline");
    assert!(status.success());

    for file in [
        "pipeline.json",
        "record.json",
        "report.md",
        "index.html",
        "spectrum.svg",
        "embedding.svg",
        "betti.svg",
        "prediction.svg",
        "eigenvalues.svg",
    ] {
        assert!(out.join(file).exists(), "missing {file}");
    }
    let report = std::fs::read_to_string(out.join("report.md")).unwrap();
    assert!(report.contains("ring_fast"));
    assert!(report.contains("same geometry, different dynamics"));
    let record = std::fs::read_to_string(out.join("record.json")).unwrap();
    assert!(record.contains("\"name\": \"state_space_pipeline\""));
    assert!(record.contains("ring_fast__ring_slow.geometry_similarity"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn model_to_data_recovers_the_simulated_dimension() {
    let out = scratch("model-to-data");
    let _ = std::fs::remove_dir_all(&out);
    let status = Command::new(bin())
        .args([
            "model-to-data",
            "--preset",
            "classic",
            "--param",
            "p_e",
            "--context-values",
            "1.5,2.5",
            "--trials",
            "4",
            "--steps",
            "60",
            "--out",
        ])
        .arg(&out)
        .status()
        .expect("failed to run model-to-data");
    assert!(status.success());

    for file in [
        "model_to_data.json",
        "record.json",
        "report.md",
        "index.html",
        "recovery.svg",
    ] {
        assert!(out.join(file).exists(), "missing {file}");
    }
    let text = std::fs::read_to_string(out.join("model_to_data.json")).unwrap();
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    let recovery = doc["recovery"].as_array().unwrap();
    assert_eq!(recovery.len(), 2);
    for row in recovery {
        let true_dim = row["true_dim90"].as_f64().unwrap();
        let selected = row["recovered_latent_dim"].as_f64().unwrap();
        assert!(
            (true_dim - selected).abs() <= 1.0,
            "true {true_dim}, selected {selected}"
        );
    }
    let report = std::fs::read_to_string(out.join("report.md")).unwrap();
    assert!(report.contains("Ground truth vs recovered"));
    assert!(report.contains("Observation model H"));

    let _ = std::fs::remove_dir_all(&out);
}
