//! The MobileCLIP2-S2 image tower and the two text towers as families of the in-process path
//! (card P4.4): wiring only, behind the existing [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`ClipBuilder`] reads a converted model's manifest, names which tower it is, checks its spec
//! (`vit_rs::mobileclip::MciSpec`, `vit_rs::text::TextSpec`) and lowers it. It answers what the
//! registry asks before it reads a weight, `scratch_bytes`, from the family's own memory plan of the
//! lowered program ([`vit_rs::plan::arena`]), and refuses to build: [`vit_rs::clip::DeviceSession`]
//! exists (its device legs are the wave's), but the registry's scratch slot, governor lease and
//! weight store reach it only with the engine wiring (card P2.4), so until then no CLIP-family model
//! is served natively and the frame engine keeps calling the model server for
//! `mobileclip2_s2_image_encoder`, `mobileclip2_s2_text_encoder` and `pe_text_encoder`. The refusal is
//! typed ([`ClipError`]) and names what is missing; there is no silent fallback to another path. The
//! front already answers the two text towers as tensor calls (`crate::front`, `tensor_models` of the
//! contract) and hands them to the pipeline, which calls whatever fills [`gpu_frame::ModelCalls`];
//! the image tower's input is the photo path's region slice, never a request tensor.

use std::marker::PhantomData;

use gpu_nn::net::Program;
use gpu_runtime::{
    DeviceBackend, Fault, LoadContext, LoadError, Model, ModelBuilder, PlanError, ScratchSlot,
};
use gpu_sched::Batch;
use vit_rs::SpecError;
use vit_rs::manifest::Manifest;
use vit_rs::mobileclip::{self, MciSpec};
use vit_rs::text::{self, TextSpec};

use super::job::{InferJob, Outputs, ShapeKey};

/// Why a CLIP-family model is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ClipError {
    /// The manifest or its spec is not a tower this build knows, or the tower cannot be lowered.
    #[error("clip manifest: {0}")]
    Spec(#[from] SpecError),
    /// `vit_rs::clip::DeviceSession` exists but the registry does not build it yet: it needs the
    /// model's scratch slot, the governor lease and the weight store of the engine wiring (P2.4).
    #[error(
        "the CLIP-family device session is not wired into the model registry yet (vit_rs has \
         `clip::DeviceSession`); `mobileclip2_s2_image_encoder`, `mobileclip2_s2_text_encoder` \
         and `pe_text_encoder` stay on the model server"
    )]
    DeviceSessionNotWired,
}

/// Which tower a manifest describes, with its checked spec.
#[derive(Debug, Clone, PartialEq)]
pub enum Tower {
    /// The MobileCLIP2-S2 image tower.
    Image(Box<MciSpec>),
    /// A text tower (MobileCLIP2-S2's or PE-Core's).
    Text(Box<TextSpec>),
}

/// Builds one CLIP-family tower.
#[derive(Debug, Clone)]
pub struct ClipBuilder {
    tower: Tower,
    program: Program,
}

impl ClipBuilder {
    /// A builder of the tower `manifest` describes. A text tower is lowered for its full context
    /// (the most tokens a row can have, which bounds the scratch of a shorter one).
    ///
    /// # Errors
    ///
    /// [`ClipError::Spec`] when the manifest is neither a MobileCLIP image tower nor a text tower,
    /// its spec is one this build does not take, or the tower cannot be lowered.
    pub fn new(manifest: &Manifest) -> Result<Self, ClipError> {
        let (tower, program) = match manifest.architecture.as_str() {
            "mobileclip" => {
                let spec = MciSpec::from_manifest(manifest)?;
                let lowered = mobileclip::lower(&spec, manifest, &mobileclip::Stop::Embedding)?;
                (Tower::Image(Box::new(spec)), lowered.program)
            }
            "clip_text" => {
                let spec = TextSpec::from_manifest(manifest)?;
                let lowered = text::lower(&spec, spec.context_length, text::Stop::Embedding)?;
                (Tower::Text(Box::new(spec)), lowered.program)
            }
            other => return Err(SpecError::UnknownArchitecture(other.to_owned()).into()),
        };
        Ok(Self { tower, program })
    }

    /// The tower and its spec.
    #[must_use]
    pub fn tower(&self) -> &Tower {
        &self.tower
    }
}

impl<D: DeviceBackend> ModelBuilder<D> for ClipBuilder {
    type Model = ClipModel<D>;

    fn scratch_bytes(&self, batch_size: u32) -> Result<u64, PlanError> {
        vit_rs::plan::arena(&self.program, batch_size as usize).map(|arena| arena.total_bytes)
    }

    fn build(&self, _ctx: &LoadContext<'_, D>) -> Result<Self::Model, LoadError> {
        Err(LoadError::Failed(
            ClipError::DeviceSessionNotWired.to_string(),
        ))
    }
}

/// The model type of the builder; nothing constructs one until the session is wired.
pub struct ClipModel<D: DeviceBackend> {
    _device: PhantomData<D>,
}

impl<D: DeviceBackend> Model<D> for ClipModel<D> {
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(
        &mut self,
        _scratch: &mut ScratchSlot<D>,
        _batch: &Batch<InferJob, ShapeKey>,
    ) -> Result<Vec<Outputs>, Fault> {
        Err(Fault::Failed(ClipError::DeviceSessionNotWired.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Manifest {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures")
            .join(name);
        Manifest::read(&dir).expect("the fixture's model.json")
    }

    #[test]
    fn each_tower_is_named_and_lowered() {
        for (folder, is_image) in [
            ("tiny_mci", true),
            ("tiny_mc_text", false),
            ("tiny_pe_text", false),
        ] {
            let builder = ClipBuilder::new(&fixture(folder)).expect("a tower");
            assert_eq!(
                matches!(builder.tower(), Tower::Image(_)),
                is_image,
                "{folder}"
            );
        }
    }

    #[test]
    fn the_scratch_of_each_tower_is_its_memory_plan_and_grows_with_the_batch() {
        for folder in ["tiny_mci", "tiny_mc_text", "tiny_pe_text"] {
            let builder = ClipBuilder::new(&fixture(folder)).expect("a tower");
            let scratch = |batch: u32| {
                ModelBuilder::<gpu_runtime::fake::FakeDevice>::scratch_bytes(&builder, batch)
                    .expect("a plan")
            };
            let plan = |batch: usize| {
                vit_rs::plan::arena(&builder.program, batch)
                    .expect("a plan")
                    .total_bytes
            };
            assert_eq!(scratch(1), plan(1), "{folder}");
            assert_eq!(scratch(4), plan(4), "{folder}");
            assert!(scratch(4) > scratch(1), "{folder}");
        }
    }

    #[test]
    fn a_pe_image_manifest_is_not_a_clip_tower() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures/tiny_pe");
        let manifest = Manifest::read(&dir).expect("the PE fixture");
        assert!(matches!(
            ClipBuilder::new(&manifest),
            Err(ClipError::Spec(SpecError::UnknownArchitecture(n))) if n == "pe"
        ));
    }
}
