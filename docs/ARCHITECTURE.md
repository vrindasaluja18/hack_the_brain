# Architecture: from spikes to a testable geometry/dynamics claim

This document describes the state-space pipeline implemented in `htb-core` and
exposed by `hack-the-brain pipeline`. It is the code counterpart of the
laboratory's research question:

> How do network connectivity and local neural dynamics shape the geometry,
> stability and perturbation responses of low-dimensional neural population
> activity?

The pipeline is deliberately modular. Each stage writes a serialisable result,
so a claim can be traced back to the matrix, the split and the parameters that
produced it.

```mermaid
flowchart LR
    A[Experimental observations<br/>spikes, time, context, perturbations] --> B[Reconstruction<br/>smooth, sqrt, z-score, split]
    B --> C[Latent state<br/>PCA / diffusion / Isomap]
    C --> D[Geometry<br/>dimension, reconstruction, null]
    C --> E[Topology<br/>H0/H1 persistence, Betti]
    C --> F[Dynamics<br/>linear / SINDy, eigenvalues]
    D --> G[Context comparison]
    E --> G
    F --> G
    G --> H[Report<br/>verdict, figures, record, predictions]
```

## 1. Data contract

### In-memory representation

```rust
Dataset { neurons, bin_size, trials: Vec<Trial> }
Trial   { id, context, rates: T x N, behavior: T x P, input: T }
```

`rates` is always `time x neuron`. Trials keep their identity; the pipeline
never concatenates before fitting a trial-level split. `behavior` and `input`
are optional and are preserved for perturbation and decoding analyses.

### JSON

The native format is the serialised `Dataset`. It is the recommended format for
synthetic data, behaviour and perturbation metadata.

### CSV

Two layouts are accepted:

Long form, one row per sample:

```csv
trial,time,neuron,count,context
t1,0.000,0,2,baseline
t1,0.000,1,0,baseline
t1,0.005,0,1,baseline
```

Wide form, one row per time bin:

```csv
trial,time,context,n0,n1,n2
t1,0.000,baseline,2,0,1
t1,0.005,baseline,1,3,0
```

`bin_size` is inferred from the median positive time step. Missing
trial/neuron combinations in long form are filled with zero. Wide-form columns
other than `trial`, `time` and `context` are treated as neurons.

## 2. Reconstruction

`data::prepare` applies, in order:

1. **Gaussian smoothing along time**, independently per neuron. The kernel is
   truncated at four standard deviations and renormalised at the boundaries.
2. **Square-root variance stabilisation** (optional). This is the usual
   Anscombe-style transform for Poisson counts.
3. **Z-scoring per neuron**, using training trials only. A neuron with zero
   training variance is left unscaled.

Splitting is **by trial**, per context: every `test_every`-th trial is held out.
No time bin from a test trial is used to fit the PCA, the null model or the
dynamics. This is the minimum defence against optimistic geometry estimates.

## 3. Geometry engine (`geometry.rs`)

Given a training matrix `X` (`samples x neurons`):

- **PCA/SVD**: mean, singular values, explained-variance ratio, loadings and
  scores (`manifold::pca_from_matrix`).
- **Participation ratio** `(sum lambda)^2 / sum lambda^2`.
- **dim90 / dim95**: number of components needed for 90% / 95% of variance.
- **Reconstruction RMSE** on held-out samples for `k = 1..10`.
- **Parallel-analysis dimension selection** (`select_dimension`): each observed
  eigenvalue is compared with the 95th percentile of circular-shift surrogates.
  A component is kept only if it beats its own null. A variance-ratio fallback
  keeps a second component when it explains more than 15% of variance, which
  prevents a weak but real rotation from being discarded.
- **Null participation ratio**: circularly shift each neuron independently,
  refit PCA, and report the mean and z-score. This destroys cross-neuron
  covariance while preserving each neuron's marginal spectrum.
- **Nonlinear embeddings**: diffusion map (Gaussian kernel, median-distance
  bandwidth, symmetric normalisation) and Isomap (k-NN graph, Floyd-Warshall
  geodesics, classical MDS). These are descriptive; the PCA subspace remains
  the reference for comparisons.

## 4. Topology engine (`topology.rs`)

The implementation is a compact Vietoris-Rips persistence routine:

- **H0**: union-find over edges sorted by distance. Each union kills one
  component; the death time is the edge length. Remaining roots are infinite
  bars.
- **H1**: a cycle edge is born when an edge joins two already-connected
  vertices. Triangles are enumerated and sorted by their maximum edge length.
  A boundary-matrix reduction over `Z/2` pairs each triangle with the latest
  edge in its reduced boundary. If that edge is a cycle edge, the H1 class dies
  at the triangle filtration; otherwise the triangle is a boundary and kills
  nothing.
- **Betti curves** are evaluated on a 40-point filtration grid.
- **Shuffled null**: each coordinate is permuted independently, preserving
  marginals but destroying the joint geometry. The report includes the mean and
  95th percentile of the null maximum H1 lifetime.

The point cloud is subsampled to at most 48 points by default. This keeps the
triangle enumeration (`C(n,3)`) and the reduction small enough to run inside a
test, at the cost of resolution.

## 5. Dynamics engine (`dynamics.rs`)

Two model families are implemented.

### Linear / DMD

Fit `dz/dt = A z + B u` by ridge regression on finite differences:

```
z_{t+1} - z_t
-------------  =  A z_t + B u_t
      dt
```

The design matrix is `[z_t, u_t]`; the target is the finite difference. The
normal equations are solved with LU, falling back to SVD. Eigenvalues of `A`
give local stability: `max Re(lambda) < 0` means linearly stable.

### SINDy

Fit `dz/dt = Xi^T theta(z)` with a polynomial library of degree 1 or 2:

```
theta(z) = [1, z_0, ..., z_{d-1}, z_0^2, z_0 z_1, ..., z_{d-1}^2]
```

Ridge regression is used for the coefficients. The Jacobian at a state `z` is
`Xi^T dtheta/dz`; its eigenvalues give the local stability of the SINDy model.
The library is intentionally small; it is a baseline, not a claim that the
dynamics are polynomial.

### Prediction and stability

- `rollout` integrates with RK4 for a requested number of steps.
- `evaluate` reports one-step RMSE, multi-step RMSE, persistence-baseline RMSE
  and `R^2` on held-out trials.
- `prediction_curve` returns RMSE as a function of horizon for the report.
- `stability` returns eigenvalues, `max Re`, spectral radius and a stable flag.

## 6. Context engine (`context.rs`)

Each context is fitted independently: PCA, geometry, topology and linear
dynamics. Two contexts are then compared:

- **Geometry**: mean principal angle between the first `k` PCA subspaces,
  combined with an L1 similarity of the explained-variance spectra.
- **Dynamics**: for every eigenvalue of context A, the distance to the nearest
  eigenvalue of context B in the complex plane, normalised by the eigenvalue
  scale and mapped through `exp(-2 d)`.
- **Verdict**: a 2x2 decision:

| geometry similarity | dynamics similarity | verdict |
|---|---|---|
| >= 0.75 | >= 0.60 | same geometry, same dynamics |
| >= 0.75 | < 0.60 | same geometry, different dynamics |
| < 0.75 | >= 0.60 | different geometry, same dynamics |
| < 0.75 | < 0.60 | different geometry, different dynamics |

The thresholds are explicit and configurable in code. They are not natural
constants; they are a reporting convention that makes the comparison legible.
The report always shows the underlying similarities, so a reader can disagree
with the verdict without re-running the analysis.

## 7. Outputs

`hack-the-brain pipeline --input data.json --out results/pipeline` writes:

```
pipeline.json     full per-context analyses and pairwise comparisons
record.json       content-addressed experiment record (SHA-256 id, metrics)
report.md         tables, verdict, falsification checklist, predictions
index.html        browsable figure page
spectrum.svg      explained variance by component
embedding.svg     first two PCA scores per context
betti.svg         H1 Betti curves
prediction.svg    held-out RMSE versus horizon
eigenvalues.svg   fitted eigenvalues in the complex plane
```

The record id hashes the input path, preprocessing configuration, contexts and
metrics, so changing the data or the analysis changes the id.

## 8. Scientific protocol

The pipeline is designed to make the following failure modes visible:

1. **Preprocessing sensitivity.** Re-run with different bin widths, smoothing
   and `test_every`. A verdict that flips is not a result.
2. **Shuffled-data null.** H1 lifetimes and participation ratios must be
   compared with their nulls. A loop in noisy PCA scores is not a ring
   attractor.
3. **Held-out prediction.** A dynamics model that does not beat a persistence
   baseline on unseen trials is not a model of the dynamics.
4. **Session alignment.** Principal angles between contexts recorded in
   different sessions mix geometry with electrode drift. Align first.
5. **Model misspecification.** A linear fit can report different eigenvalues
   because the nonlinear embedding changed, not because the underlying dynamics
   changed. Compare SINDy and nonlinear baselines.

The synthetic benchmark in `hack-the-brain demo` is a positive control: two
contexts share a ring manifold but rotate at different speeds, and a third is
one-dimensional. The expected verdict is "same geometry, different dynamics"
for the two rings. If the pipeline cannot recover that, it should not be
trusted on real data.

## 9. Limitations

- PCA is linear. A curved manifold can be low-dimensional but not well described
  by a linear subspace. Diffusion maps and Isomap are provided as diagnostics,
  not as replacements for the comparison logic.
- The topology implementation stops at H1 and subsamples aggressively. It is a
  screen for loops, not a full persistent-homology engine.
- Linear dynamics on PCA scores are a first-order model. They are useful for
  stability and prediction baselines, but they cannot represent switching,
  bistability or state-dependent gains.
- The context verdict is descriptive. It does not establish causation; it
  prioritises which follow-up experiment (perturbation, optogenetics, decoding)
  is worth doing.

## 10. Converting NLB data

`scripts/nlb_area2bump_to_csv.py` converts an NWB file from the Neural Latents
Benchmark (for example `area2_bump_train.nwb`) into the long CSV format:

```bash
python scripts/nlb_area2bump_to_csv.py \
  --nwb area2_bump_train.nwb \
  --out data/area2_bump.csv \
  --bin-ms 5 \
  --context-field target_direction
```

Then:

```bash
hack-the-brain pipeline --input data/area2_bump.csv --out results/area2_bump
```

The converter bins spikes per trial, keeps trial identity and uses the chosen
trial field as the context. Behavioural variables are not written by default;
extend the script if the analysis needs hand kinematics.
