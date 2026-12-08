//! # hack_the_brain core
//!
//! A small, reproducible laboratory for the geometry and dynamics of neural
//! population activity.
//!
//! * [`network`] builds Wilson-Cowan networks from anatomical templates.
//! * [`integrate`] provides deterministic RK4 and stochastic integration.
//! * [`equilibrium`] and [`stability`] compute fixed points and their spectra.
//! * [`bifurcation`] performs parameter continuation and event detection.
//! * [`manifold`] estimates dimensionality, local geometry and compares
//!   model-generated with observed manifolds.
//! * [`analysis`] packages perturbation, sensitivity and connectivity analyses.
//! * [`experiment`] writes deterministic, hash-identified experiment records.
//! * [`svg`] renders dependency-free vector figures.

pub mod analysis;
pub mod bifurcation;
pub mod equilibrium;
pub mod experiment;
pub mod integrate;
pub mod manifold;
pub mod network;
pub mod sigmoid;
pub mod stability;
pub mod stats;
pub mod stimulus;
pub mod svg;

pub use analysis::{
    characterize, perturbation_response, sample_manifold, sensitivity_scan, summarize_manifold,
    ConnectivityReport, ManifoldSummary, PerturbationMetrics, SensitivityPoint,
};
pub use bifurcation::{
    linspace, sweep_parameter, BifurcationDiagram, BifurcationEvent, BifurcationPoint,
    BifurcationType, Parameter,
};
pub use equilibrium::{find_equilibria, newton, Equilibrium};
pub use experiment::{ExperimentRecord, RunManifest, CRATE_VERSION};
pub use integrate::{perturb, settle, simulate, IntegratorConfig, Trajectory};
pub use manifold::{
    compare_manifolds, local_geometry, pca, pca_from_matrix, states_to_matrix, LocalGeometry,
    LocalGeometrySummary, ManifoldComparison, Pca,
};
pub use network::{
    complex_eigenvalues, spectral_radius, ConnectivityMetrics, Network, NetworkConfig, NetworkKind,
};
pub use stability::{
    analyze, eigenspace_basis, stable_subspace, unstable_subspace, StabilityReport,
};
pub use stimulus::{Stimulus, StimulusTrain};
pub use svg::{bar_chart, write_html_index, write_svg, Plot, Series, PALETTE};
