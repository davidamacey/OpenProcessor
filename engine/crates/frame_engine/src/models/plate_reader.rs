//! The plate line reader (the plate reader of card P3.2, `cct-s-v2-global-model`) as a
//! family of the in-process path (wired by P2.4): behind the existing
//! [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`PlateReaderBuilder`] reads a converted model's manifest, checks its spec and lowers it for the
//! memory plan of the session's arena. The wired session is [`vit_rs::cct::exec::DeviceSession`];
//! [`super::rows::PlateForward`] reads each slot's best class and answers `indices` and `scores`
//! as the model server's graph did.

use gpu_nn::net::Program;
use gpu_nn::net::cuda::session_arena_bytes;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::DeviceBackend;
use vit_rs::cct::{CctSpec, Stop, lower};
use vit_rs::manifest::Manifest;

use super::wired::{SessionPlan, WiredBuilder, Wiring};

/// Why the reader is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PlateReaderError {
    /// The manifest or its spec is not a reader this build knows.
    #[error("plate reader manifest: {0}")]
    Spec(#[from] vit_rs::SpecError),
}

/// The memory plan of the reader's session (at the precision it is built at) and the alphabet size
/// its answer is read with.
pub struct ReaderPlan {
    program: Program,
    classes: usize,
    precision: Precision,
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
        session_arena_bytes(
            &self.program,
            self.precision == Precision::Fp16,
            max_batch as usize,
        )
        .map_err(|e| e.to_string())
    }
}

/// Builds the plate line reader.
pub type PlateReaderBuilder<D> = WiredBuilder<D, ReaderPlan>;

impl<D: DeviceBackend> PlateReaderBuilder<D> {
    /// A builder of the reader `manifest` describes, its arena planned at the session's `precision`.
    ///
    /// # Errors
    ///
    /// [`PlateReaderError::Spec`] when the manifest is not a plate reader of this build.
    pub fn new(
        manifest: &Manifest,
        wiring: Wiring<D>,
        precision: Precision,
    ) -> Result<Self, PlateReaderError> {
        let spec = CctSpec::from_manifest(manifest)?;
        let program = lower(&spec, Stop::Logits)?.program;
        let plan = ReaderPlan {
            program,
            classes: spec.classes,
            precision,
        };
        Ok(Self::with_plan(plan, wiring))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::wired::test_support::wiring;

    /// The tiny reader with stem widths the tensor-core convolution takes (multiples of 8), so it has
    /// an FP16 form as the served reader does (its stem is 48, 80, 96, 112); only the spec is read.
    fn tiny_reader_with_an_fp16_form() -> Manifest {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures/tiny_cct/model.json");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("tiny_cct")).expect("json");
        json["spec"]["stem_channels"] = serde_json::json!([8, 8, 8, 8]);
        Manifest::parse(&json.to_string()).expect("a manifest")
    }

    #[test]
    fn the_lease_of_an_fp16_reader_is_the_fp16_arena() {
        let manifest = tiny_reader_with_an_fp16_form();
        let at =
            |precision| PlateReaderBuilder::new(&manifest, wiring(4), precision).expect("a reader");
        let (fp16, fp32) = (at(Precision::Fp16), at(Precision::Fp32));
        let program = &fp16.plan().program;
        let bytes = |b: &PlateReaderBuilder<_>| b.session_bytes().expect("a plan");
        assert_eq!(
            bytes(&fp16),
            session_arena_bytes(program, true, 4).expect("an FP16 plan")
        );
        assert_eq!(
            bytes(&fp32),
            session_arena_bytes(program, false, 4).expect("an FP32 plan")
        );
        assert!(
            bytes(&fp16) < bytes(&fp32),
            "{} against {}",
            bytes(&fp16),
            bytes(&fp32)
        );
    }
}
