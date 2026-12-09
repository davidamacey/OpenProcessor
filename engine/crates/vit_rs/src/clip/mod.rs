//! What the MobileCLIP image tower and the two text towers share (card P4.4): the lowered form
//! ([`Lowered`], a `gpu_nn` program and the recipe of each of its weights), the weights built from a
//! checkpoint ([`build`]) and the sessions that run a lowered tower, [`HostSession`] on the CPU and
//! [`DeviceSession`] on a card, both through `gpu_nn`'s runners on the same memory plan.

mod device;
mod host;
mod recipe;

pub use device::{ClipInput, DeviceError, DeviceSession, ImageFiles, TextFiles};
pub use host::HostSession;
pub use recipe::{Lowered, Recipe, WeightPlan, build};
