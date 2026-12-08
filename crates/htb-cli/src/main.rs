//! `hack-the-brain`: a command-line laboratory for neural population geometry
//! and dynamics.

mod commands;
mod common;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

use common::{NetArgs, SimArgs};

#[derive(Parser)]
#[command(
    name = "hack-the-brain",
    version,
    about = "Neural population manifold and dynamics laboratory (Wilson-Cowan networks)",
    long_about = "Simulate, stabilize, bifurcate and reconstruct the geometry of low-dimensional \
                  neural population activity. Every command writes a content-addressed, \
                  reproducible experiment record alongside its figures."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Integrate a network and write its trajectory and activity figures.
    Simulate {
        #[command(flatten)]
        net: NetArgs,
        #[command(flatten)]
        sim: SimArgs,
        #[arg(long, default_value = "results/simulate")]
        out: PathBuf,
    },
    /// Find an equilibrium and report the Jacobian spectrum.
    Stability {
        #[command(flatten)]
        net: NetArgs,
        #[command(flatten)]
        sim: SimArgs,
        /// Time to settle before Newton iteration.
        #[arg(long, default_value_t = 500.0)]
        settle: f64,
        #[arg(long, default_value = "results/stability")]
        out: PathBuf,
    },
    /// Sweep a parameter and detect saddle-node / Hopf bifurcations.
    Bifurcation {
        #[command(flatten)]
        net: NetArgs,
        /// Parameter to sweep: p_e, p_i, w_ee, w_ei, w_ie, w_ii, long_range, tau_e, tau_i.
        #[arg(long)]
        param: String,
        #[arg(long)]
        min: f64,
        #[arg(long)]
        max: f64,
        #[arg(long, default_value_t = 61)]
        count: usize,
        #[arg(long, default_value_t = 300.0)]
        settle: f64,
        #[arg(long, default_value = "results/bifurcation")]
        out: PathBuf,
    },
    /// Estimate manifold dimensionality, local geometry and reconstruction error.
    Manifold {
        #[command(flatten)]
        net: NetArgs,
        #[command(flatten)]
        sim: SimArgs,
        #[arg(long, default_value_t = 200)]
        trials: usize,
        #[arg(long, default_value_t = 12)]
        knn: usize,
        /// Local tangent dimension; 0 estimates it from the participation ratio.
        #[arg(long, default_value_t = 0)]
        tangent_dim: usize,
        /// Amplitude of the random spatial input patterns.
        #[arg(long, default_value_t = 0.6)]
        input_amplitude: f64,
        #[arg(long, default_value = "results/manifold")]
        out: PathBuf,
    },
    /// Apply a controlled pulse and quantify the response and recovery.
    Perturb {
        #[command(flatten)]
        net: NetArgs,
        #[command(flatten)]
        sim: SimArgs,
        #[arg(long, default_value_t = 30.0)]
        onset: f64,
        #[arg(long, default_value_t = 5.0)]
        pulse: f64,
        #[arg(long, default_value_t = 4.0)]
        amplitude: f64,
        /// Target population; omit to stimulate all populations.
        #[arg(long)]
        target: Option<usize>,
        #[arg(long)]
        inhibitory: bool,
        #[arg(long)]
        to_inhibitory: bool,
        #[arg(long, default_value_t = 300.0)]
        settle: f64,
        #[arg(long, default_value_t = 200.0)]
        record: f64,
        #[arg(long, default_value = "results/perturbation")]
        out: PathBuf,
    },
    /// One-at-a-time parameter sensitivity scan.
    Sensitivity {
        #[command(flatten)]
        net: NetArgs,
        #[command(flatten)]
        sim: SimArgs,
        /// Parameter to sweep: p_e, p_i, w_ee, w_ei, w_ie, w_ii, long_range, tau_e, tau_i.
        #[arg(long)]
        param: String,
        #[arg(long)]
        min: f64,
        #[arg(long)]
        max: f64,
        #[arg(long, default_value_t = 31)]
        count: usize,
        #[arg(long, default_value = "results/sensitivity")]
        out: PathBuf,
    },
    /// Compare manifold geometry across connectivity templates.
    Compare {
        #[arg(long, default_value_t = 6)]
        n: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 120.0)]
        duration: f64,
        #[arg(long, default_value_t = 80)]
        trials: usize,
        #[arg(long, default_value = "results/connectivity")]
        out: PathBuf,
    },
    /// Generate the synthetic two-ring + line benchmark.
    Demo {
        #[arg(long, default_value = "data/demo")]
        out: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 16)]
        neurons: usize,
        #[arg(long, default_value_t = 10)]
        trials: usize,
        #[arg(long, default_value_t = 200)]
        steps: usize,
        #[arg(long, default_value_t = 50.0)]
        bin_ms: f64,
    },
    /// Run state reconstruction, geometry, topology, dynamics and context comparison.
    Pipeline {
        /// Dataset in JSON or long/wide CSV format.
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "results/pipeline")]
        out: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Gaussian smoothing sigma in bins (0 disables).
        #[arg(long, default_value_t = 1.5)]
        smooth: f64,
        #[arg(long)]
        no_sqrt: bool,
        #[arg(long)]
        no_zscore: bool,
        /// Every n-th trial is held out; 0 keeps the default (5).
        #[arg(long, default_value_t = 0)]
        test_every: usize,
        #[arg(long, default_value_t = 20)]
        horizon: usize,
        /// Evidence label: unspecified, synthetic, model-simulated, real-recording.
        #[arg(long, default_value = "unspecified")]
        evidence_level: String,
    },
    /// Simulate a network, observe it through H, and compare with data.
    ModelToData {
        #[command(flatten)]
        net: NetArgs,
        /// Context parameter to sweep: p_e, p_i, w_ee, w_ei, w_ie, w_ii, long_range, tau_e, tau_i.
        #[arg(long, default_value = "p_e")]
        param: String,
        /// Comma-separated values, one per context; default 0.8,1.2.
        #[arg(long)]
        context_values: Option<String>,
        #[arg(long, default_value_t = 8)]
        trials: usize,
        #[arg(long, default_value_t = 120)]
        steps: usize,
        #[arg(long, default_value_t = 50.0)]
        bin_ms: f64,
        /// Observed channels; 0 means one per network state.
        #[arg(long, default_value_t = 0)]
        n_observed: usize,
        /// Optional real recording in JSON or long/wide CSV.
        #[arg(long)]
        observed: Option<PathBuf>,
        #[arg(long, default_value_t = 15)]
        horizon: usize,
        #[arg(long, default_value_t = 1.5)]
        smooth: f64,
        #[arg(long, default_value_t = 5)]
        test_every: usize,
        /// Evidence label: model-simulated, model-vs-observed, real-recording.
        #[arg(long)]
        evidence_level: Option<String>,
        #[arg(long, default_value = "results/model_to_data")]
        out: PathBuf,
    },
    /// Run the curated reproducible experiment suite.
    RunAll {
        #[arg(long, default_value = "results")]
        out: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Simulate { net, sim, out } => {
            commands::simulate::run(&net, &sim, &out)?;
        }
        Commands::Stability {
            net,
            sim,
            settle,
            out,
        } => {
            commands::stability::run(&net, &sim, settle, &out)?;
        }
        Commands::Bifurcation {
            net,
            param,
            min,
            max,
            count,
            settle,
            out,
        } => {
            commands::bifurcation::run(&net, &param, min, max, count, settle, &out)?;
        }
        Commands::Manifold {
            net,
            sim,
            trials,
            knn,
            tangent_dim,
            input_amplitude,
            out,
        } => {
            commands::manifold::run(&net, &sim, trials, knn, tangent_dim, input_amplitude, &out)?;
        }
        Commands::Perturb {
            net,
            sim,
            onset,
            pulse,
            amplitude,
            target,
            inhibitory,
            to_inhibitory,
            settle,
            record,
            out,
        } => {
            commands::perturb::run(
                &net,
                &sim,
                onset,
                pulse,
                amplitude,
                target,
                inhibitory,
                to_inhibitory,
                settle,
                record,
                &out,
            )?;
        }
        Commands::Sensitivity {
            net,
            sim,
            param,
            min,
            max,
            count,
            out,
        } => {
            commands::sensitivity::run(&net, &sim, &param, min, max, count, &out)?;
        }
        Commands::Compare {
            n,
            seed,
            duration,
            trials,
            out,
        } => {
            commands::compare::run(n, seed, duration, trials, &out)?;
        }
        Commands::Demo {
            out,
            seed,
            neurons,
            trials,
            steps,
            bin_ms,
        } => {
            commands::demo::run(&out, seed, neurons, trials, steps, bin_ms)?;
        }
        Commands::Pipeline {
            input,
            out,
            seed,
            smooth,
            no_sqrt,
            no_zscore,
            test_every,
            horizon,
            evidence_level,
        } => {
            let opts = commands::pipeline::Options {
                seed,
                smooth,
                sqrt: !no_sqrt,
                zscore: !no_zscore,
                test_every: if test_every == 0 { 5 } else { test_every },
                horizon,
                evidence_level,
            };
            commands::pipeline::run(&input, &out, &opts)?;
        }
        Commands::ModelToData {
            net,
            param,
            context_values,
            trials,
            steps,
            bin_ms,
            n_observed,
            observed,
            horizon,
            smooth,
            test_every,
            evidence_level,
            out,
        } => {
            let opts = commands::model_to_data::Options {
                seed: net.seed,
                param,
                context_values,
                trials,
                steps,
                bin_ms,
                n_observed,
                observed,
                horizon,
                smooth,
                test_every,
                evidence_level,
                out,
            };
            commands::model_to_data::run(&net, &opts)?;
        }
        Commands::RunAll { out, seed } => {
            commands::run_all::run(&out, seed)?;
        }
    }
    Ok(())
}
