//! The model repository the front serves (plan 6.4): the `config.pbtxt` reader and its subset
//! ([`config`]), the seam the front calls ([`ModelRepository`]), and its implementation over the
//! in-process registry ([`NativeRepository`]) with the `ModelStatistics` subset ([`statistics`]).

pub mod config;
mod native;
mod service;
pub mod statistics;

pub use config::{ConfigError, ServingConfig};
pub use native::{Families, FamilyError, GiveBack, LoadRequest, NativeRepository, PreloadError};
pub(crate) use native::{read_config, versions};
pub use service::{IndexEntry, ModelRepository, RepositoryError};

#[cfg(test)]
mod config_tests;
#[cfg(test)]
mod dynamic_tests;
#[cfg(test)]
mod tests;
