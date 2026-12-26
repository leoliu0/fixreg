//! fixreg-core: high-dimensional fixed-effects estimation (OLS, IV/2SLS, Poisson PML, logit).
//!
//! The solver eliminates the largest fixed effect exactly and runs preconditioned conjugate
//! gradient on cell-compressed sufficient statistics (see `structure`, `operator`, `cg`).
//! The Stata plugin's estimators (`ols`, `iv`, `glm`) follow reghdfe / ivreghdfe / ppmlhdfe
//! conventions; `fit` is the host-neutral layer of the Python and R packages (fixest / pyfixest
//! conventions).

#[cfg(test)]
extern crate self as fixreg_core;

pub mod absorber;
pub mod api;
pub mod bias;
pub mod bootstrap;
pub mod cg;
pub mod conley;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod cores;
pub mod crv3;
pub mod dof;
pub mod engine;
pub mod error;
mod explained;
pub mod factor;
pub mod fe_recovery;
pub mod fit;
pub mod gather;
pub mod glm;
pub mod hac;
pub mod iv;
mod level_basis;
pub mod leverage;
pub mod ols;
pub mod ols_panel;
pub mod operator;
pub mod par;
pub mod precond;
pub mod reference;
pub mod rng;
pub mod sample;
pub mod session;
pub mod slopes;
pub mod solve;
pub mod stats;
pub mod structure;
pub mod timing;
pub mod vcov;
pub mod wildboot;

pub use api::*;
pub use sample::Pass1State;
pub use session::{AbsorberKind, ClusterDim, DropReport, PreencodedFactor, Session, Term, encode_y_sep_flag};

/// Crate version; the plugin reports it and every ado file checks it.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
