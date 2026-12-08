# Evidence ladder

The project produces several different kinds of result. They are not
interchangeable. This table states what each level establishes, what it does
not, and the current status in this repository.

| Evidence level | What it establishes | What it does **not** establish | Current status |
|---|---|---|---|
| **Unit tests** | Individual algorithms behave as specified on controlled inputs: PCA, diffusion maps, Isomap, Vietoris-Rips H0/H1, linear/SINDy fits, vector-field metrics, preprocessing. | That the algorithms are appropriate for neural data, or that any biological claim is true. | 70 core tests pass. |
| **Synthetic benchmark** | The pipeline can recover a *designed* distinction: two ring contexts with the same geometry and different rotation speeds, plus a one-dimensional context. | That real neural populations contain that distinction. The benchmark is a positive control, not a biological result. | `pipeline_demo` verdict: same geometry, different dynamics for the two rings. |
| **Model-to-data bridge** | A Wilson-Cowan simulation can be passed through an observation model `H` into the same data contract as a recording, and the pipeline recovers the simulator's latent dimension and (for stable fixed points) its Jacobian spectrum. | That the Wilson-Cowan model is the true generator of any recording. | `model_to_data` recovers dimension 2 for the classic column; the linear fit is stable while the equilibrium is unstable in the limit-cycle regime, which is a known model-misspecification result. |
| **Real recordings** | Whether the geometric or dynamical structures actually occur in biological data. | That the model reproduces them. | The NLB `area2_bump` converter is provided; no real recording is bundled with this repository. |
| **Held-out experiments** | Whether a fitted model generalises to unseen trials or sessions. | Causation, or generalisation to a new animal/task. | The pipeline holds out every fifth trial; the report includes held-out prediction RMSE and R2. |
| **Perturbation validation** | Whether a model's predicted response survives an independent intervention (optogenetic, electrical, pharmacological). | That the model is unique; many models can fit the same perturbation. | Not yet run. The `perturb` command provides the simulation-side tooling. |

## Current claims

The code supports these claims:

1. The pipeline is a correct implementation of the stated estimators on the
   tested inputs.
2. It recovers designed low-dimensional structure in the synthetic benchmark.
3. It can connect a Wilson-Cowan simulation to the data pipeline through an
   explicit observation model.

It does **not** support these claims:

1. That any real neural population has the synthetic ring/line geometry.
2. That the Wilson-Cowan model is the true generator of a real recording.
3. That a geometry/dynamics verdict is causal.

The last point is important: the verdict is a descriptive summary of numerical
measurements. The measurements are reported alongside it, and the thresholds
are reporting conventions, not mathematical constants.

## How to strengthen the argument

- Run `pipeline` on an NLB recording with `--evidence-level real-recording` and
  report the preprocessing-sensitivity and shuffled-null checks.
- Run `model-to-data --observed <recording>` to compare `Y_observed` with
  `H(X_simulated)` in the same analysis.
- Add a held-out session or animal, not just held-out trials.
- Add a perturbation experiment and test the predicted response direction and
  relaxation rate.
