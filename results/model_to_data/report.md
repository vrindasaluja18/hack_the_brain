# Model-to-data report

**Evidence level:** `model-simulated`. The simulated side is model-generated; this report does not by itself establish that a biological recording has the same properties.

Simulated 6 trials per context, 100 bins of 50.0 ms, 2 observed channels. Record `6107fd50061b`.

## Observation model H

Simulated states are projected through a non-negative readout and then sampled as Poisson spike counts. Gain 100.0 Hz, baseline 2.0 Hz, rate noise 0.05, Poisson = true.

## Ground truth vs recovered

| context | parameter | spectral radius | true dim90 | selected dim | dim90 (descriptive) | true max Re | recovered max Re | eigenvalue distance | prediction R2 |
|---|---|---|---|---|---|---|---|---|---|
| p_e_1.50 | 1.500 | 11.489 | 2 | 2 | 2 | 1.189 | -0.833 | 0.534 | 0.269 |
| p_e_2.50 | 2.500 | 11.489 | 2 | 2 | 2 | 0.518 | -0.909 | 0.695 | 0.348 |

The truth is the Jacobian of the Wilson-Cowan network at its tail mean; the recovered value is the linear fit in PCA coordinates. `selected dim` is the parallel-analysis estimate; `dim90` is descriptive and is inflated by independent Poisson noise. A large eigenvalue distance means the observation and reconstruction changed the effective dynamics. For oscillatory or limit-cycle regimes, the equilibrium Jacobian is not the right ground truth: compare oscillation frequency and amplitude instead.

## No observed dataset

This run is a **ground-truth recovery test**, not a model-to-data comparison. It asks whether the observation model and pipeline recover the simulator's latent dimension and Jacobian spectrum. Pass `--observed <csv|json>` to compare against a recording.

## What this does and does not establish

- It establishes that the simulator can be pushed through an observation model into the same data contract as a recording.
- It establishes whether the pipeline recovers the simulator's dimension and eigenvalues after Poisson observation.
- It does **not** establish that the Wilson-Cowan model is the true generator of any biological recording. That requires held-out trials, perturbation validation and model comparison against alternatives.
- The parameter-to-context mapping is a modelling choice. With `--observed`, the same parameter values are assigned to the observed contexts; this is an evaluation, not a fit.

Parameter swept: `p_e`.

Ground-truth rows: 2.

