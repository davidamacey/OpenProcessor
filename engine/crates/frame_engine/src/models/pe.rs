//! The PE-Core image encoder as a family of the in-process path (card P3.1, wired by P2.4):
//! behind the existing [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`PeBuilder`] reads a converted model's manifest and lowers every shape bucket of its spec for
//! the memory plan of the session's arena. The wired session is [`vit_rs::exec::DeviceSession`]
//! (every bucket, one weight copy through the store); `pe_image_encoder` runs it at 336 and
//! `pe_crop_encoder` at 224, as two models over the same weights, and a model whose input is
//! `[3, height, width]` of a rectangular bucket the manifest lists runs at that bucket. The answer is
//! `image_embeddings`, `[rows, 1024]`, from [`super::rows::EmbedForward`].

use gpu_nn::net::Program;
use gpu_runtime::DeviceBackend;
use vit_rs::arch::{PeSpec, Stop, lower};
use vit_rs::manifest::Manifest;

use super::wired::{SessionPlan, WiredBuilder, Wiring, largest_arena};

/// The name of the encoder's output.
pub const OUTPUT: &str = "image_embeddings";

/// Why a PE model is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PeError {
    /// The manifest or its spec is not a PE model this build knows.
    #[error("pe manifest: {0}")]
    Spec(#[from] vit_rs::SpecError),
}

/// The memory plan of the PE session: every bucket's program, the bucket this model serves.
pub struct PePlan {
    programs: Vec<Program>,
    hw: (usize, usize),
}

impl PePlan {
    /// The plan of `spec` served at the bucket `hw`, `(height, width)`: every bucket of the spec
    /// lowered, so the arena is sized for the largest.
    ///
    /// # Errors
    ///
    /// [`PeError::Spec`] when `hw` is not one of the spec's buckets or a bucket does not lower.
    pub fn of(spec: &PeSpec, hw: (usize, usize)) -> Result<Self, PeError> {
        if !spec.buckets.contains(&hw) {
            return Err(vit_rs::SpecError::UnsupportedBucket {
                hw,
                buckets: spec.buckets.clone(),
            }
            .into());
        }
        let programs = spec
            .buckets
            .iter()
            .map(|&b| Ok(lower(spec, b, Stop::Embedding)?.program))
            .collect::<Result<Vec<_>, vit_rs::SpecError>>()?;
        Ok(Self { programs, hw })
    }

    /// The `(height, width)` of the bucket this model serves.
    #[must_use]
    pub fn hw(&self) -> (usize, usize) {
        self.hw
    }
}

impl SessionPlan for PePlan {
    fn arena_bytes(&self, max_batch: u32) -> Result<u64, String> {
        largest_arena(&self.programs, max_batch, |p, b| {
            vit_rs::plan::arena(p, b).map(|a| a.total_bytes)
        })
    }
}

/// Builds the PE image encoder at one shape bucket.
pub type PeBuilder<D> = WiredBuilder<D, PePlan>;

impl<D: DeviceBackend> PeBuilder<D> {
    /// A builder of the model `manifest` describes, served at the bucket `hw`, `(height, width)`:
    /// the square 336 for the frame encoder, the square 224 for the crop encoder, or a rectangle
    /// the manifest lists.
    ///
    /// # Errors
    ///
    /// [`PeError::Spec`] when the manifest is not a PE model or `hw` is not one of its buckets.
    pub fn new(
        manifest: &Manifest,
        hw: (usize, usize),
        wiring: Wiring<D>,
    ) -> Result<Self, PeError> {
        let spec = PeSpec::from_manifest(manifest)?;
        Ok(Self::with_plan(PePlan::of(&spec, hw)?, wiring))
    }
}
