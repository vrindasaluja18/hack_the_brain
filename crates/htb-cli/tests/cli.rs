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
