//! The identity text line reader (the plate reader of card P3.2, `cct-s-v2-global-model`) as a
//! family of the in-process path: wiring only, behind the existing [`gpu_runtime::ModelBuilder`]
//! trait.
//!
//! [`IdentityTextBuilder`] answers what the registry asks before it reads a weight,
//! `scratch_bytes`, from the family's own memory plan of the lowered program
//! ([`vit_rs::plan::arena`]), and refuses to build: [`vit_rs::cct::exec::DeviceSession`] exists
//! (its device legs are the wave's), but the registry's scratch slot, governor lease and weight
//! store reach it only with the engine wiring (card P2.4), so until then no reader is served
//! natively and the frame engine keeps calling the model server for `identity_text_reader`. The
//! refusal is typed ([`IdentityTextError`]) and names what is missing; there is no silent fallback
//! to another path.

use std::marker::PhantomData;

use gpu_nn::net::Program;
use gpu_runtime::{
    DeviceBackend, Fault, LoadContext, LoadError, Model, ModelBuilder, PlanError, ScratchSlot,
};
use gpu_sched::Batch;
use vit_rs::cct::{CctSpec, Stop, lower};
use vit_rs::manifest::Manifest;

use super::job::{InferJob, Outputs, ShapeKey};

/// Why the reader is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum IdentityTextError {
    /// The manifest or its spec is not a reader this build knows.
    #[error("identity text reader manifest: {0}")]
    Spec(#[from] vit_rs::SpecError),
    /// `vit_rs::cct::exec::DeviceSession` exists but the registry does not build it yet: it needs
    /// the model's scratch slot, the governor lease and the weight store of the engine wiring (P2.4).
    #[error(
        "the identity text reader's device session is not wired into the model registry yet (vit_rs has \
         `cct::exec::DeviceSession`); `identity_text_reader` stays on the model server"
    )]
    DeviceSessionNotWired,
}

/// Builds the identity text line reader.
#[derive(Debug, Clone)]
pub struct IdentityTextBuilder {
    program: Program,
}

impl IdentityTextBuilder {
    /// A builder of the reader `manifest` describes.
    ///
    /// # Errors
    ///
    /// [`IdentityTextError::Spec`] when the manifest is not a plate reader of this build.
    pub fn new(manifest: &Manifest) -> Result<Self, IdentityTextError> {
        let spec = CctSpec::from_manifest(manifest)?;
        let program = lower(&spec, Stop::Logits)?.program;
        Ok(Self { program })
    }
}

impl<D: DeviceBackend> ModelBuilder<D> for IdentityTextBuilder {
    type Model = IdentityTextModel<D>;

    fn scratch_bytes(&self, batch_size: u32) -> Result<u64, PlanError> {
        vit_rs::plan::arena(&self.program, batch_size as usize).map(|arena| arena.total_bytes)
    }

    fn build(&self, _ctx: &LoadContext<'_, D>) -> Result<Self::Model, LoadError> {
        Err(LoadError::Failed(
            IdentityTextError::DeviceSessionNotWired.to_string(),
        ))
    }
}

/// The model type of the builder; nothing constructs one until the session is wired.
pub struct IdentityTextModel<D: DeviceBackend> {
    _device: PhantomData<D>,
}

impl<D: DeviceBackend> Model<D> for IdentityTextModel<D> {
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(
        &mut self,
        _scratch: &mut ScratchSlot<D>,
        _batch: &Batch<InferJob, ShapeKey>,
    ) -> Result<Vec<Outputs>, Fault> {
        Err(Fault::Failed(
            IdentityTextError::DeviceSessionNotWired.to_string(),
        ))
    }
}
