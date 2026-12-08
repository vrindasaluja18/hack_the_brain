# State-space pipeline report

Input `results/pipeline_demo/dataset.json`; 16 neurons, 30 trials (24 train / 6 test), 50.0 ms bins.

**Evidence level:** `synthetic`. This label is metadata, not evidence; see `docs/EVIDENCE.md` for the ladder.

Preprocessing: Gaussian smoothing sigma = 1.50 bins, sqrt = true, z-score = true, test every 5 trials. Record `d661954ce176`.

## Per-context geometry, topology and dynamics

| context | train/test | latent dim | participation ratio | dim90 | recon RMSE (k=2) | H1 lifetime | null H1 | max Re(lambda) | non-normality | transient gain | prediction R2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| line | 8/2 | 1 | 6.27 | 12 | 0.6814 | 0.000 | 0.000 | -0.174 | 0.000 | 1.000 | 0.077 |
| ring_fast | 8/2 | 2 | 6.30 | 11 | 0.7003 | 1.689 | 0.889 | -0.260 | 0.433 | 1.005 | 0.848 |
| ring_slow | 8/2 | 2 | 6.05 | 11 | 0.6926 | 1.683 | 0.669 | -0.184 | 0.317 | 1.000 | 0.492 |

## Context comparisons

| A | B | principal angle (deg) | geometry similarity | eigenvalue similarity | vector-field similarity | composite dynamics | dim match | verdict |
|---|---|---|---|---|---|---|---|---|
| line | ring_fast | 79.01 | 0.494 | 0.048 | 0.825 | 0.514 | no | different geometry, different dynamics |
| line | ring_slow | 67.27 | 0.559 | 0.339 | 0.846 | 0.643 | no | different geometry, different dynamics |
| ring_fast | ring_slow | 5.62 | 0.959 | 0.440 | 0.533 | 0.496 | yes | same geometry, different dynamics |

## Interpretation

1 comparison(s) show the target dissociation: the low-dimensional geometry is preserved while the fitted dynamics differ. This is a hypothesis, not proof; the null models and held-out predictions below are the tests that can kill it.

The geometry similarity combines PCA subspace angles and the explained-variance spectrum. The composite dynamics similarity is `0.4 * eigenvalue similarity + 0.6 * vector-field similarity`; the vector field is compared after an orthogonal Procrustes alignment of the two PCA frames. A `dim match` of `no` forces the dynamics verdict to differ, because a vector field on a lower-dimensional manifold is not the same object. Non-normality and transient gain are reported because similar eigenvalues can hide different eigenvectors and different transient responses. Neither is a causal test.


## Does topology earn its place?

Leave-one-trial-out test: can H1 lifetime predict the context model's one-step error beyond participation ratio and dim90?

- Trials: 30
- R2, geometry only: 0.257
- R2, geometry + topology: 0.217
- Delta R2: -0.040
- H1-target correlation: -0.548
- Contexts whose H1 exceeds the shuffled null: 0.67

Topology did not add predictive information beyond PCA geometry in this dataset; treat it as descriptive, not independent evidence.


## What would falsify the result

1. **Preprocessing null.** Re-run with different bin widths and smoothing. If the geometry or the verdict flips, the effect is not robust.
2. **Shuffled-data null.** H1 lifetimes must exceed the shuffled-cloud null; a loop in noisy PCA scores is not evidence of a ring attractor.
3. **Held-out prediction.** A dynamics model that does not beat a persistence baseline on unseen trials is not a model of the dynamics.
4. **Alignment confound.** If the two contexts were recorded in different sessions, subspace angles mix genuine geometry with electrode drift. Align sessions first.
5. **Linear-model misspecification.** A linear fit can report different eigenvalues because the nonlinear embedding changed, not because the underlying dynamics changed. Compare SINDy and nonlinear baselines before claiming a dynamical difference.

## Next predictions

- If geometry is shared, a decoder trained on one context should transfer better than a dynamics model trained on one context and tested on another.
- A brief perturbation should relax along the slowest fitted eigenvector; the measured relaxation rate should match the fitted eigenvalue.
- Increasing recording duration should sharpen the eigenvalue estimate without changing the subspace, if the manifold is stable.
