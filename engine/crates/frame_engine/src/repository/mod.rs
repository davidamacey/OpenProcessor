//! The model repository the front serves (plan 6.4): the `config.pbtxt` reader and its subset.

pub mod config;

pub use config::{ConfigError, ServingConfig};

#[cfg(test)]
mod config_tests;
