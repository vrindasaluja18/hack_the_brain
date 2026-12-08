# State-space pipeline report

Input `results/pipeline_demo/dataset.json`; 16 neurons, 30 trials (24 train / 6 test), 50.0 ms bins.

Preprocessing: Gaussian smoothing sigma = 1.50 bins, sqrt = true, z-score = true, test every 5 trials. Record `92315b5c8c27`.

## Per-context geometry, topology and dynamics

| context | train/test | latent dim | participation ratio | dim90 | recon RMSE (k=2) | H1 lifetime | null H1 | max Re(lambda) | prediction R2 |
|---|---|---|---|---|---|---|---|---|---|
| line | 8/2 | 1 | 6.27 | 12 | 0.6814 | 0.000 | 0.000 | -0.174 | 0.077 |
| ring_fast | 8/2 | 2 | 6.30 | 11 | 0.7003 | 1.689 | 0.889 | -0.260 | 0.848 |
| ring_slow | 8/2 | 2 | 6.05 | 11 | 0.6926 | 1.683 | 0.669 | -0.184 | 0.492 |

## Context comparisons

| A | B | principal angle (deg) | geometry similarity | dynamics similarity | verdict |
|---|---|---|---|---|---|
| line | ring_fast | 79.01 | 0.494 | 0.048 | different geometry, different dynamics |
| line | ring_slow | 67.27 | 0.559 | 0.339 | different geometry, different dynamics |
| ring_fast | ring_slow | 5.62 | 0.959 | 0.440 | same geometry, different dynamics |

## Interpretation

1 comparison(s) show the target dissociation: the low-dimensional geometry is preserved while the fitted dynamics differ. This is a hypothesis, not proof; the null models and held-out predictions below are the tests that can kill it.

The geometry similarity combines PCA subspace angles and the explained-variance spectrum. The dynamics similarity compares fitted linear eigenvalues. Neither is a causal test.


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
