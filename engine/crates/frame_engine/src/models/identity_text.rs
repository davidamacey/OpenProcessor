//! The identity text line reader (the plate reader of card P3.2, `cct-s-v2-global-model`) as a
//! family of the in-process path (wired by P2.4): behind the existing
//! [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`IdentityTextBuilder`] reads a converted model's manifest, checks its spec and lowers it for the
//! memory plan of the session's arena. The wired session is [`vit_rs::cct::exec::DeviceSession`];
//! [`super::rows::PlateForward`] reads each slot's best class and answers `indices` and `scores`
//! as the model server's graph did.

use gpu_nn::net::Program;
use gpu_runtime::DeviceBackend;
use vit_rs::cct::{CctSpec, Stop, lower};
use vit_rs::manifest::Manifest;

use super::wired::{SessionPlan, WiredBuilder, Wiring, largest_arena};

/// Why the reader is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum IdentityTextError {
    /// The manifest or its spec is not a reader this build knows.
    #[error("identity text reader manifest: {0}")]
    Spec(#[from] vit_rs::SpecError),
}

/// The memory plan of the reader's session and the alphabet size its answer is read with.
pub struct ReaderPlan {
    program: Program,
    classes: usize,
}

impl ReaderPlan {
    /// Classes per slot: the alphabet and the pad character.
    #[must_use]
    pub fn classes(&self) -> usize {
        self.classes
    }
}

impl SessionPlan for ReaderPlan {
    fn arena_bytes(&self, max_batch: u32) -> Result<u64, String> {
        largest_arena([&self.program], max_batch, |p, b| {
            vit_rs::plan::arena(p, b).map(|a| a.total_bytes)
        })
    }
}

/// Builds the identity text line reader.
pub type IdentityTextBuilder<D> = WiredBuilder<D, ReaderPlan>;

impl<D: DeviceBackend> IdentityTextBuilder<D> {
    /// A builder of the reader `manifest` describes.
    ///
    /// # Errors
    ///
    /// [`IdentityTextError::Spec`] when the manifest is not a plate reader of this build.
    pub fn new(manifest: &Manifest, wiring: Wiring<D>) -> Result<Self, IdentityTextError> {
        let spec = CctSpec::from_manifest(manifest)?;
        let program = lower(&spec, Stop::Logits)?.program;
        let plan = ReaderPlan {
            program,
            classes: spec.classes,
        };
        Ok(Self::with_plan(plan, wiring))
    }
}
