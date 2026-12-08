# hack_the_brain

A reproducible Rust laboratory for the geometry and dynamics of low-dimensional
neural population activity.

**Research question.** How do network connectivity and local neural dynamics
shape the geometry, stability and perturbation responses of low-dimensional
neural population activity?

The project couples three engines:

| Engine | What it does |
|---|---|
| **Scientific** | Wilson-Cowan population dynamics, small anatomically informed networks, numerical integration, equilibrium and stability analysis, bifurcation and invariant-manifold analysis |
| **Manifold** | Population-activity representation, dimensionality estimation, trajectory reconstruction, local geometric analysis, model-to-model manifold comparison |
| **Experimental** | Baseline simulations, controlled perturbations, connectivity comparisons, parameter sensitivity, content-addressed reproducible records |

Everything is written in Rust and produces SVG figures, CSV trajectories, JSON
records and a single browsable `index.html` report.

## Model

For each excitatory/inhibitory pair `i`:

```
tau_E dE_i/dt = -E_i + (1 - E_i) S_E( sum_j W_ee[i,j] E_j - sum_j W_ei[i,j] I_j + P_E[i] )
tau_I dI_i/dt = -I_i + (1 - I_i) S_I( sum_j W_ie[i,j] E_j - sum_j W_ii[i,j] I_j + P_I[i] )
S(x) = 1 / (1 + exp(-a (x - theta))) - 1 / (1 + exp(a theta))
```

The offset makes `S(0) = 0`, so the quiescent state is an exact fixed point.
`NetworkConfig` supports a single column, a ring, a three-layer hierarchy and
seeded sparse random connectivity, with optional spectral-radius rescaling.

## Quick start

```bash
cargo build --release

# Run the curated, reproducible experiment suite (~20 s):
./target/release/hack-the-brain run-all --out results --seed 42

# Open the report:
xdg-open results/index.html
```

The suite writes:

- `results/summary.md` - measured results, interpretation and testable predictions
- `results/index.html` - every figure in one page
- `results/manifest.json` - content-addressed index of all experiments
- `results/<experiment>/record.json` - seed, version, parameters, metrics, SHA-256 id
- `results/<experiment>/*.svg`, `*.csv`, `*.json` - figures and raw data

## Commands

```text
hack-the-brain simulate     integrate a network and write activity/phase figures
hack-the-brain stability    find an equilibrium and report its Jacobian spectrum
hack-the-brain bifurcation  sweep a parameter and detect saddle-node/Hopf events
hack-the-brain manifold     estimate dimensionality, curvature and reconstruction error
hack-the-brain perturb      apply a controlled pulse and quantify response/recovery
hack-the-brain sensitivity  one-at-a-time parameter sensitivity scan
hack-the-brain compare      compare manifold geometry across connectivity templates
hack-the-brain run-all      run the curated reproducible suite
```

Examples:

```bash
# A classic column in its limit-cycle regime
hack-the-brain simulate --preset classic --p-e 2 --duration 200 --out results/demo

# Hopf bifurcations with background input
hack-the-brain bifurcation --preset classic --param p_e --min 0 --max 12 --count 61

# Saddle-node fold in a ring network
hack-the-brain bifurcation --preset ring --n 6 --param p_e --min 0 --max 2 --count 41

# Task manifold of a ring network (smooth random spatial inputs)
hack-the-brain manifold --preset ring --n 12 --p-e 1.0 --trials 200 --input-amplitude 0.3

# Subthreshold versus switching perturbation
hack-the-brain perturb --preset ring --n 6 --p-e 1.0 --amplitude 0.3
hack-the-brain perturb --preset ring --n 6 --p-e 1.0 --amplitude 1.0
```

Every command accepts `--out` and writes a `record.json`; `--preset` accepts
`classic`, `stable`, `ring`, `hierarchical` and `random`, and individual
parameters (`--w-ee`, `--p-e`, `--tau-e`, ...) override the preset.

## Representative results (seed 42)

- **Hopf bifurcations in a single column.** Sweeping background input produces
  two Hopf bifurcations at `P_E ≈ 1.3` and `P_E ≈ 3.7`, bracketing a limit-cycle
  regime with dominant period `≈ 7.8`.
- **Saddle-node fold in a ring.** The ring network jumps from a low-activity
  branch (`mean E ≈ 0.02`) to a high-activity branch (`mean E ≈ 0.48`) at
  `P_E ≈ 1.375`, the signature of a fold and of bistability.
- **Low-dimensional manifolds.** Across 150 smooth random spatial inputs, the
  ring manifold has participation ratio `≈ 3.2` (three components explain 90% of
  variance) in a 24-dimensional state space; the random network is slightly
  higher (`≈ 3.5`); the hierarchical network collapses to a one-dimensional
  global-gain mode (`≈ 1.0`).
- **Perturbations.** Subthreshold pulses relax in `≈ 40` time units along
  essentially one direction (response participation ratio `≈ 1`); pulses above
  threshold switch the ring permanently into the high state.
- **Connectivity signature.** Ring and random manifolds are close (mean
  principal angle `≈ 3°`), while ring and hierarchical manifolds differ more
  (`≈ 13°`).

These are the actual numbers written by `run-all`; re-running with the same seed
reproduces the same records.

## Reproducibility

Each experiment record contains the command, seed, crate version, full network
configuration, integrator settings and metrics, plus a SHA-256 content id.
`manifest.json` lists every record and its path. Figures are deterministic:
the same seed and version produce the same numbers and byte-identical JSON.

## Repository layout

```
crates/htb-core/          numerics, network model, analysis engines
  sigmoid.rs              gain functions
  network.rs              Wilson-Cowan network and connectivity templates
  stimulus.rs             constant, step, pulse and noise stimuli
  integrate.rs            RK4 / Heun / Euler integrators
  equilibrium.rs          damped Newton + Levenberg-Marquardt continuation
  stability.rs            Jacobian spectrum and equilibrium classification
  bifurcation.rs          parameter sweeps and saddle-node/Hopf detection
  manifold.rs             PCA, participation ratio, local curvature, reconstruction
  analysis.rs             sensitivity scans, manifold sampling, connectivity reports
  experiment.rs           content-addressed records and CSV export
  svg.rs                  dependency-free SVG plotting
  stats.rs                basic statistics
crates/htb-cli/           command-line interface and experiment orchestration
results/                  generated report for seed 42
```

## Testing

```bash
cargo test          # unit tests for every core module + CLI smoke tests
cargo clippy --all-targets
cargo fmt --check
```

The core tests cover the sigmoid, Jacobian finite-difference agreement, RK4
convergence, equilibrium convergence, eigenvalue classification, bifurcation
detection, PCA/dimensionality and record hashing. The CLI tests run the real
binary end to end and check the generated artifacts.

## License

MIT. See [LICENSE](LICENSE).
