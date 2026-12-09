//! The SCRFD detector and the ArcFace recogniser as families of the in-process path (card P4.2):
//! wiring only, behind the existing [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`FacesBuilder`] reads a converted model's manifest, names which network it is, checks its spec
//! (`faces_rs::scrfd::ScrfdSpec`, `faces_rs::arcface::ArcfaceSpec`) and lowers it at the manifest's
//! input size. It answers what the registry asks before it reads a weight, `scratch_bytes`, from the
//! family's own memory plan of the lowered program ([`faces_rs::plan::arena`]), and refuses to build:
//! [`faces_rs::exec::DeviceSession`] exists (its device legs are the wave's), but the registry's
//! scratch slot, governor lease and weight store reach it only with the engine wiring (card P2.4), so
//! until then no face model is served natively and the frame engine keeps calling the model server for
//! `scrfd_10g_bnkps_uint8` and `arcface_w600k_r50_uint8`. The refusal is typed ([`FacesError`]) and
//! names what is missing; there is no silent fallback to another path. The anchors, the box decode,
//! the non-maximum suppression, the alignment and the embedding's normalisation stay where they are.

use std::marker::PhantomData;

use faces_rs::SpecError;
use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, ScrfdSpec};
use gpu_nn::net::Program;
use gpu_runtime::{
    DeviceBackend, Fault, LoadContext, LoadError, Model, ModelBuilder, PlanError, ScratchSlot,
};
use gpu_sched::Batch;

use super::job::{InferJob, Outputs, ShapeKey};

/// Why a face model is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum FacesError {
    /// The manifest or its spec is not a network this build knows, or it cannot be lowered.
    #[error("face manifest: {0}")]
    Spec(#[from] SpecError),
    /// `faces_rs::exec::DeviceSession` exists but the registry does not build it yet: it needs the
    /// model's scratch slot, the governor lease and the weight store of the engine wiring (P2.4).
    #[error(
        "the face device session is not wired into the model registry yet (faces_rs has \
         `exec::DeviceSession`); `scrfd_10g_bnkps_uint8` and `arcface_w600k_r50_uint8` stay on the \
         model server"
    )]
    DeviceSessionNotWired,
}

/// Which network a manifest describes, with its checked spec.
#[derive(Debug, Clone, PartialEq)]
pub enum Network {
    /// The SCRFD 10G detector.
    Detector(Box<ScrfdSpec>),
    /// The ArcFace IResNet-50 recogniser.
    Recogniser(Box<ArcfaceSpec>),
}

/// Builds one face network.
#[derive(Debug, Clone)]
pub struct FacesBuilder {
    network: Network,
    program: Program,
}

impl FacesBuilder {
    /// A builder of the network `manifest` describes, lowered at the manifest's input size.
    ///
    /// # Errors
    ///
    /// [`FacesError::Spec`] when the manifest is neither the detector nor the recogniser, its spec is
    /// one this build does not take, or the network cannot be lowered at its input size.
    pub fn new(manifest: &Manifest) -> Result<Self, FacesError> {
        let size = match manifest.input_shape.as_slice() {
            [3, h, w] => (*h, *w),
            other => {
                return Err(SpecError::Manifest(format!(
                    "input_shape {other:?} is not [3, height, width]"
                ))
                .into());
            }
        };
        let (network, lowered) = match manifest.architecture.as_str() {
            "scrfd" => {
                let spec = ScrfdSpec::from_manifest(manifest)?;
                let lowered = scrfd::lower(&spec, size)?;
                (Network::Detector(Box::new(spec)), lowered)
            }
            "iresnet" => {
                let spec = ArcfaceSpec::from_manifest(manifest)?;
                let lowered = arcface::lower(&spec, size)?;
                (Network::Recogniser(Box::new(spec)), lowered)
            }
            other => return Err(SpecError::UnknownArchitecture(other.to_owned()).into()),
        };
        Ok(Self {
            network,
            program: lowered.program,
        })
    }

    /// The network and its spec.
    #[must_use]
    pub fn network(&self) -> &Network {
        &self.network
    }
}

impl<D: DeviceBackend> ModelBuilder<D> for FacesBuilder {
    type Model = FacesModel<D>;

    fn scratch_bytes(&self, batch_size: u32) -> Result<u64, PlanError> {
        faces_rs::plan::arena(&self.program, batch_size as usize).map(|arena| arena.total_bytes)
    }

    fn build(&self, _ctx: &LoadContext<'_, D>) -> Result<Self::Model, LoadError> {
        Err(LoadError::Failed(
            FacesError::DeviceSessionNotWired.to_string(),
        ))
    }
}

/// The model type of the builder; nothing constructs one until the session is wired.
pub struct FacesModel<D: DeviceBackend> {
    _device: PhantomData<D>,
}

impl<D: DeviceBackend> Model<D> for FacesModel<D> {
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(
        &mut self,
        _scratch: &mut ScratchSlot<D>,
        _batch: &Batch<InferJob, ShapeKey>,
    ) -> Result<Vec<Outputs>, Fault> {
        Err(Fault::Failed(FacesError::DeviceSessionNotWired.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Manifest {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../faces_rs/tests/fixtures")
            .join(name);
        Manifest::read(&dir).expect("the fixture's model.json")
    }

    #[test]
    fn each_network_is_named_and_lowered() {
        for (folder, is_detector) in [("tiny_scrfd", true), ("tiny_arcface", false)] {
            let builder = FacesBuilder::new(&fixture(folder)).expect("a network");
            assert_eq!(
                matches!(builder.network(), Network::Detector(_)),
                is_detector,
                "{folder}"
            );
        }
    }

    #[test]
    fn the_scratch_of_each_network_is_its_memory_plan_and_grows_with_the_batch() {
        for folder in ["tiny_scrfd", "tiny_arcface"] {
            let builder = FacesBuilder::new(&fixture(folder)).expect("a network");
            let scratch = |batch: u32| {
                ModelBuilder::<gpu_runtime::fake::FakeDevice>::scratch_bytes(&builder, batch)
                    .expect("a plan")
            };
            let plan = |batch: usize| {
                faces_rs::plan::arena(&builder.program, batch)
                    .expect("a plan")
                    .total_bytes
            };
            assert_eq!(scratch(1), plan(1), "{folder}");
            assert_eq!(scratch(4), plan(4), "{folder}");
            assert!(scratch(4) > scratch(1), "{folder}");
        }
    }

    #[test]
    fn the_refusal_to_build_names_the_models_that_stay_on_the_server() {
        let builder = FacesBuilder::new(&fixture("tiny_scrfd")).expect("a network");
        let message = FacesError::DeviceSessionNotWired.to_string();
        assert!(message.contains("scrfd_10g_bnkps_uint8") && message.contains("model server"));
        assert!(matches!(builder.network(), Network::Detector(_)));
    }

    #[test]
    fn a_manifest_of_another_family_is_not_a_face_network() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures/tiny_pe");
        assert_eq!(
            Manifest::read(&dir).unwrap_err(),
            SpecError::UnknownArchitecture("pe".to_owned())
        );
    }

    #[test]
    fn an_input_shape_that_is_not_chw_is_refused() {
        let mut manifest = fixture("tiny_scrfd");
        manifest.input_shape = vec![1, 3, 64, 64];
        assert!(matches!(
            FacesBuilder::new(&manifest),
            Err(FacesError::Spec(SpecError::Manifest(_)))
        ));
    }
}
