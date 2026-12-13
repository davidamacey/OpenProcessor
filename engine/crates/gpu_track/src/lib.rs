//! Multi-object tracking for the video path: the NvSORT-equivalent tracker of plan section 6.7.
//!
//! Written from NVIDIA's published Gst-nvtracker documentation and the papers it builds on (SORT,
//! `DeepSORT`), with black-box output comparison; no `DeepStream` binary is read.
//!
//! - [`kalman`]: the constant-velocity bbox filters of the documentation's simple and regular estimators;
//! - [`appearance`]: `ReID` features and the per-target gallery;
//! - [`ids`]: the id counter a video's trackers share;
//! - [`assoc`]: `IoU`, size similarity, the weighted pair score and the greedy matcher;
//! - [`lap`]: the optimal assignment under a cost limit;
//! - [`lifecycle`]: tentative, active, inactive (shadow tracking) and terminated targets, and the
//!   video service's safety-net expiry rule;
//! - [`config`]: the keys `tracker_nvdcf_perf.yml` sets, read from the `YAML` file;
//! - [`dcf`]: the correlation-filter visual tracker (`NvDCF`-equivalent) over the `track` kernels, on the
//!   host or (feature `device`) on the card;
//! - [`profile`]: the class groups of a tracker, each with its own tracker file, read from a TOML file;
//! - [`classes`]: one tracker per class group, sharing one id space;
//! - [`visual`]: the seam a visual tracker plugs into;
//! - [`modes`]: the `NvDeepSORT`, `ByteTrack` and `BoT-SORT` association modes, each a tracker of its own;
//! - [`sort`]: the cascaded-association tracker that ties them together, one call per frame; its
//!   target re-association (`reassoc`, with `enableReAssoc`) takes the id of a lost target back.

// The device backend lends the card side's frame to the kernels (`dcf/device.rs`); without it the
// crate has no unsafe code at all.
#![cfg_attr(not(feature = "device"), forbid(unsafe_code))]
#![cfg_attr(feature = "device", deny(unsafe_code))]

pub mod appearance;
pub mod assoc;
mod bbox;
pub mod classes;
pub mod config;
pub mod dcf;
pub mod ids;
pub mod kalman;
pub mod lap;
pub mod lifecycle;
pub mod modes;
pub mod profile;
mod reassoc;
pub mod sort;
pub mod visual;

pub use bbox::BBox;
