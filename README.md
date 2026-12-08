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

## State-space pipeline

The simulation engines answer what a *model* does. The state-space pipeline
answers what a *dataset* does, and whether its geometry and dynamics tell the
same story. It follows the six-stage architecture:

1. **Observations** - trials with time, context, optional behaviour and
   perturbation input (`Dataset`, `Trial`).
2. **Reconstruction** - Gaussian smoothing along time, square-root variance
   stabilisation, train-only z-scoring and a trial-level train/test split
   (`data::prepare`).
3. **Geometry** - PCA, participation ratio, parallel-analysis dimension
   selection, held-out reconstruction error, circular-shift nulls, diffusion
   maps and Isomap (`geometry.rs`).
4. **Topology** - Vietoris-Rips H0/H1 persistence, Betti curves and
   shuffled-coordinate nulls (`topology.rs`).
5. **Dynamics** - ridge-regressed linear/DMD models, polynomial SINDy, local
   eigenvalues, RK4 rollouts and held-out prediction error (`dynamics.rs`).
6. **Context comparison** - principal angles between PCA subspaces, spectrum
   similarity, eigenvalue matching and an explicit verdict (`context.rs`).

The pipeline writes a content-addressed record, a Markdown report with a
falsification checklist, and five figures. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the algorithms, the data
contract and the limitations.

```bash
# Positive control: two ring contexts at different rotation speeds + a line.
./target/release/hack-the-brain demo --out data/demo

# Full pipeline; the report states whether geometry and dynamics dissociate.
./target/release/hack-the-brain pipeline \
  --input data/demo/dataset.json \
  --out results/pipeline \
  --smooth 1.5 --horizon 20

xdg-open results/pipeline/index.html
```

On the synthetic benchmark the expected result is:

```
ring_fast vs ring_slow: geometry 0.96, dynamics 0.50 -> same geometry, different dynamics
line vs ring_fast:      geometry 0.49, dynamics 0.51 -> different geometry, different dynamics
```

### From simulation to recording

Simulated excitatory/inhibitory activity is not a recording. `model-to-data`
implements the observation model `H`: a non-negative readout maps network states
to observed channels, then Poisson spike counts are sampled. The same
reconstruction, geometry, topology and dynamics code then runs on both
`Y_observed` and `H(X_simulated)`.

```bash
# Ground-truth recovery: can the pipeline recover the simulator's dimension?
./target/release/hack-the-brain model-to-data \
  --preset classic --param p_e --context-values 1.5,2.5 \
  --out results/model_to_data

# Model-to-data comparison against a recording:
./target/release/hack-the-brain model-to-data \
  --preset ring --n 6 --observed data/area2_bump.csv \
  --context-values 0.8,1.0,1.2 --out results/model_vs_recording
```

The report states what it establishes. Without `--observed` it is a
ground-truth recovery test. With `--observed` it is a model-to-data comparison,
but the parameter-to-context mapping is an evaluation choice, not a fit. Pass
`--evidence-level real-recording` when `--observed` is a real recording; the
default label is `model-vs-observed` so a synthetic file is not over-claimed.

### Evidence ladder

| Evidence | What it establishes | What it does not establish |
|---|---|---|
| Unit tests | Individual algorithms behave as specified | That any biological claim is true |
| Synthetic benchmark | The pipeline recovers a designed structure | That real populations have it |
| Model-to-data bridge | `H(X_simulated)` can be analysed like a recording; the pipeline recovers the simulator's dimension | That Wilson-Cowan is the true generator |
| Real recordings | Whether the structure occurs in biology | That the model reproduces it |
| Held-out experiments | Whether a fitted model generalises | Causation |
| Perturbation validation | Whether predictions survive an intervention | Uniqueness of the model |

See [`docs/EVIDENCE.md`](docs/EVIDENCE.md) for the current status of each level.
The synthetic and model-simulated results in this README are controls, not
biological results.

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

# Run the curated, reproducible experiment suite (~60 s):
./target/release/hack-the-brain run-all --out results --seed 42

# Open the report:
xdg-open results/index.html

# State-space pipeline on the synthetic benchmark:
./target/release/hack-the-brain demo --out data/demo
./target/release/hack-the-brain pipeline --input data/demo/dataset.json --out results/pipeline
xdg-open results/pipeline/index.html

# Model-to-data bridge on the classic column:
./target/release/hack-the-brain model-to-data --preset classic --param p_e --context-values 1.5,2.5 --out results/model_to_data
xdg-open results/model_to_data/index.html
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
hack-the-brain demo         generate the synthetic two-ring + line benchmark
hack-the-brain pipeline     reconstruct, embed, test topology/dynamics, compare contexts
hack-the-brain model-to-data simulate, observe through H, recover or compare with data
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

# State-space pipeline on a real long-form CSV
hack-the-brain pipeline --input data/area2_bump.csv --out results/area2_bump

# Change the preprocessing and check whether the verdict survives
hack-the-brain pipeline --input data/demo/dataset.json --out results/pipeline_2 --smooth 3.0 --test-every 3

# Model-to-data ground-truth recovery on a limit-cycle column
hack-the-brain model-to-data --preset classic --param p_e --context-values 1.5,2.5 --out results/model_to_data

# Model-to-data comparison against a recording (same trial count and bin width)
hack-the-brain model-to-data --preset ring --n 6 --observed data/area2_bump.csv --out results/model_vs_recording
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
- **Model-to-data recovery.** The classic column in its limit-cycle regime has
  a two-dimensional simulated state cloud; after Poisson observation the
  pipeline selects dimension 2. The fitted linear model is stable while the
  equilibrium Jacobian is unstable, because a linear fit around a limit cycle is
  not the equilibrium linearisation. This is reported as a model-misspecification
  result, not hidden.
- **Topology ablation.** In the synthetic benchmark, H1 lifetime did not improve
  leave-one-trial-out prediction of the context model's one-step error beyond
  participation ratio and dim90 (delta R2 `≈ -0.04`). The report states this
  negative result; topology is not treated as independent evidence when it does
  not earn it.

These are the actual numbers written by `run-all`; re-running with the same seed
reproduces the same records.

## What this does not establish

- The synthetic ring/line benchmark is a positive control. It shows the pipeline
  can recover a designed distinction; it does not show that real populations
  have that distinction.
- The model-to-data command uses a parameter-to-context mapping chosen by the
  user. It evaluates a model; it does not fit the model to the recording.
- The geometry/dynamics verdict is descriptive. Its thresholds are reporting
  conventions, and the report always shows the underlying similarities.
- A linear fit around a limit cycle is not the equilibrium Jacobian. The
  model-to-data report states this instead of treating the mismatch as a bug.
- Persistent homology is retained only if it beats its shuffled null and adds
  predictive value in the leave-one-trial-out test. The report can and does
  report a negative result.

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
  data.rs                 dataset contract, CSV/JSON loaders, preprocessing, demo data
  observation.rs          observation model H: readout + Poisson spike counts
  geometry.rs             dimensionality, reconstruction, nulls, diffusion/Isomap
  topology.rs             Vietoris-Rips H0/H1 persistence, Betti curves, nulls
  dynamics.rs             linear/DMD and SINDy fits, eigenvalues, rollout, prediction
  context.rs              per-context analyses and geometry/dynamics comparison
  analysis.rs             sensitivity scans, manifold sampling, connectivity reports
  experiment.rs           content-addressed records and CSV export
  svg.rs                  dependency-free SVG plotting
  stats.rs                basic statistics
crates/htb-cli/           command-line interface and experiment orchestration
docs/ARCHITECTURE.md      pipeline algorithms, data contract, limitations
docs/EVIDENCE.md          evidence ladder: what each result does and does not show
scripts/                  external-data converters (NLB NWB -> long CSV)
results/                  generated report for seed 42
```

## Testing

```bash
cargo test          # 70 core tests + 4 CLI integration tests
cargo clippy --all-targets
cargo fmt --check
```

The core tests cover the sigmoid, Jacobian finite-difference agreement, RK4
convergence, equilibrium convergence, eigenvalue classification, bifurcation
detection, PCA/dimensionality, diffusion/Isomap, Vietoris-Rips persistence,
linear/SINDy recovery, vector-field/non-normality metrics, topology incremental
value, observation bridge, context comparison and record hashing. The CLI tests
run the real binary end to end and check the generated artifacts, including the
synthetic geometry/dynamics dissociation and model-to-data dimension recovery.

## License

MIT. See [LICENSE](LICENSE).
