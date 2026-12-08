//! The PE-Core image encoder as a family of the in-process path (card P3.1): wiring only, behind
//! the existing [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`PeBuilder`] answers what the registry asks before it reads a weight, `scratch_bytes`, from the
//! family's own memory plan of the lowered program ([`vit_rs::plan::arena`]), and refuses to build:
//! the device executor of [`vit_rs`] is the wave's device legs (cards P3.1 and P2.4), so until it
//! exists no PE model is served natively and the frame engine keeps calling the model server for
//! `pe_image_encoder` and `pe_crop_encoder`. The refusal is typed ([`PeError`]) and names what is
//! missing; there is no silent fallback to another path.

use std::marker::PhantomData;

use gpu_nn::net::Program;
use gpu_runtime::{
    DeviceBackend, Fault, LoadContext, LoadError, Model, ModelBuilder, PlanError, ScratchSlot,
};
use gpu_sched::Batch;
use vit_rs::arch::{PeSpec, Stop, lower};
use vit_rs::manifest::Manifest;

use super::job::{InferJob, Outputs, ShapeKey};

/// Why a PE model is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PeError {
    /// The manifest or its spec is not a PE model this build knows.
    #[error("pe manifest: {0}")]
    Spec(#[from] vit_rs::SpecError),
    /// The device executor of the family is not built: only the CPU tiers exist.
    #[error(
        "the PE device executor is not built (vit_rs has the host runner only); \
         `pe_image_encoder` and `pe_crop_encoder` stay on the model server"
    )]
    DeviceExecutorMissing,
}

/// Builds the PE image encoder at one shape bucket.
#[derive(Debug, Clone)]
pub struct PeBuilder {
    program: Program,
    size: usize,
}

impl PeBuilder {
    /// A builder of the model `manifest` describes at the bucket of side `size` (336 for the frame
    /// encoder, 224 for the crop encoder).
    ///
    /// # Errors
    ///
    /// [`PeError::Spec`] when the manifest is not a PE model or `size` is not one of its buckets.
    pub fn new(manifest: &Manifest, size: usize) -> Result<Self, PeError> {
        let spec = PeSpec::from_manifest(manifest)?;
        let program = lower(&spec, size, Stop::Embedding)?.program;
        Ok(Self { program, size })
    }

    /// The input side of the bucket.
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }
}

impl<D: DeviceBackend> ModelBuilder<D> for PeBuilder {
    type Model = PeModel<D>;

    fn scratch_bytes(&self, batch_size: u32) -> Result<u64, PlanError> {
        vit_rs::plan::arena(&self.program, batch_size as usize).map(|arena| arena.total_bytes)
    }

    fn build(&self, _ctx: &LoadContext<'_, D>) -> Result<Self::Model, LoadError> {
        Err(LoadError::Failed(
            PeError::DeviceExecutorMissing.to_string(),
        ))
    }
}

/// The model type of the builder; nothing constructs one until the device executor exists.
pub struct PeModel<D: DeviceBackend> {
    _device: PhantomData<D>,
}

impl<D: DeviceBackend> Model<D> for PeModel<D> {
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(
        &mut self,
        _scratch: &mut ScratchSlot<D>,
        _batch: &Batch<InferJob, ShapeKey>,
    ) -> Result<Vec<Outputs>, Fault> {
        Err(Fault::Failed(PeError::DeviceExecutorMissing.to_string()))
    }
}
