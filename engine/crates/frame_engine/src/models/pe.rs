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
use gpu_nn::net::cuda::shared_arena_bytes;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::DeviceBackend;
use vit_rs::arch::{PeSpec, Stop, lower};
use vit_rs::manifest::Manifest;

use super::wired::{SessionPlan, WiredBuilder, Wiring};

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

/// The memory plan of the PE session: every bucket's program, the bucket this model serves and the
/// precision the session is built at.
pub struct PePlan {
    programs: Vec<Program>,
    hw: (usize, usize),
    precision: Precision,
}

impl PePlan {
    /// The plan of `spec` served at the bucket `hw`, `(height, width)`, by a session built at
    /// `precision`: every bucket of the spec lowered, so the arena is sized for the largest at that
    /// precision, as the session allocates it (`vit_rs::exec::DeviceSession`, one shared arena).
    ///
    /// # Errors
    ///
    /// [`PeError::Spec`] when `hw` is not one of the spec's buckets or a bucket does not lower.
    pub fn of(spec: &PeSpec, hw: (usize, usize), precision: Precision) -> Result<Self, PeError> {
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
        Ok(Self {
            programs,
            hw,
            precision,
        })
    }

    /// The `(height, width)` of the bucket this model serves.
    #[must_use]
    pub fn hw(&self) -> (usize, usize) {
        self.hw
    }
}

impl SessionPlan for PePlan {
    fn arena_bytes(&self, max_batch: u32) -> Result<u64, String> {
        let programs: Vec<&Program> = self.programs.iter().collect();
        shared_arena_bytes(
            &programs,
            self.precision == Precision::Fp16,
            max_batch as usize,
        )
        .map_err(|e| e.to_string())
    }
}

/// Builds the PE image encoder at one shape bucket.
pub type PeBuilder<D> = WiredBuilder<D, PePlan>;

impl<D: DeviceBackend> PeBuilder<D> {
    /// A builder of the model `manifest` describes, served at the bucket `hw`, `(height, width)`:
    /// the square 336 for the frame encoder, the square 224 for the crop encoder, or a rectangle
    /// the manifest lists; its arena is planned at the session's `precision`.
    ///
    /// # Errors
    ///
    /// [`PeError::Spec`] when the manifest is not a PE model or `hw` is not one of its buckets.
    pub fn new(
        manifest: &Manifest,
        hw: (usize, usize),
        wiring: Wiring<D>,
        precision: Precision,
    ) -> Result<Self, PeError> {
        let spec = PeSpec::from_manifest(manifest)?;
        Ok(Self::with_plan(PePlan::of(&spec, hw, precision)?, wiring))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::wired::test_support::wiring;

    fn tiny_pe() -> Manifest {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures/tiny_pe");
        Manifest::read(&dir).expect("the fixture's model.json")
    }

    /// RR13: an FP16 PE session (the `rust` executor on compute capability 8.0 and newer) allocates the FP16
    /// plan of its largest bucket, and the crop encoder was leased the FP32 plan, twice as large (756285440
    /// bytes for 378142720 on PE-Core L14 at batch 32), so the ledger refused a load the card held.
    #[test]
    fn the_lease_of_an_fp16_session_is_the_fp16_arena_of_its_largest_bucket() {
        let manifest = tiny_pe();
        let spec = PeSpec::from_manifest(&manifest).expect("a PE spec");
        let programs: Vec<Program> = spec
            .buckets
            .iter()
            .map(|&b| lower(&spec, b, Stop::Embedding).expect("a bucket").program)
            .collect();
        let refs: Vec<&Program> = programs.iter().collect();
        for &hw in &spec.buckets {
            let at = |precision| {
                PeBuilder::new(&manifest, hw, wiring(4), precision)
                    .expect("a builder")
                    .session_bytes()
                    .expect("a plan")
            };
            let (fp16, fp32) = (at(Precision::Fp16), at(Precision::Fp32));
            assert_eq!(
                fp16,
                shared_arena_bytes(&refs, true, 4).expect("an FP16 plan"),
                "{hw:?}"
            );
            assert_eq!(
                fp32,
                shared_arena_bytes(&refs, false, 4).expect("an FP32 plan"),
                "{hw:?}"
            );
            assert!(fp16 < fp32, "{hw:?}: {fp16} against {fp32}");
        }
    }
}
