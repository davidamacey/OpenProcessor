//! The PP-OCRv6 medium text detector and recogniser as families of the in-process path (card
//! P4.3): wiring only, behind the existing [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`OcrBuilder`] reads a converted model's manifest, names which network it is, checks its spec
//! (`ppocr_rs::DetSpec`, `ppocr_rs::RecSpec`) and lowers it at every shape bucket it is asked to
//! serve (`ppocr_rs::buckets::Shape`). It answers what the registry asks before it reads a weight,
//! `scratch_bytes`, from the family's own memory plan of the largest bucket's program, and
//! refuses to build: `ppocr_rs::exec::DeviceSession` exists (its device legs are the wave's), but
//! the registry's scratch slot, governor lease and weight store reach it only with the engine
//! wiring (card P2.4), so until then no OCR model is served natively and the frame engine keeps
//! calling the model server for `paddleocr_det_trt_uint8` and `paddleocr_rec_trt_uint8`. The
//! refusal is typed ([`OcrError`]) and names what is missing; there is no silent fallback to
//! another path.

use std::marker::PhantomData;

use gpu_nn::net::Program;
use gpu_runtime::{
    DeviceBackend, Fault, LoadContext, LoadError, Model, ModelBuilder, PlanError, ScratchSlot,
};
use gpu_sched::Batch;
use ppocr_rs::buckets::Shape;
use ppocr_rs::graph::{lower_det, lower_rec};
use ppocr_rs::manifest::Manifest;
use ppocr_rs::{DetSpec, RecSpec, SpecError};

use super::job::{InferJob, Outputs, ShapeKey};

/// The most shape buckets one builder lowers: the bound of what a registry load plans for.
pub const MAX_BUCKETS: usize = 64;

/// Why an OCR model is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum OcrError {
    /// The manifest or its spec is not a network this build knows, a shape is not a bucket, or the
    /// network cannot be lowered.
    #[error("ocr manifest: {0}")]
    Spec(#[from] SpecError),
    /// No shape, or more than [`MAX_BUCKETS`], was asked for.
    #[error("{0} shape buckets asked for, from 1 to {MAX_BUCKETS}")]
    Buckets(usize),
    /// A shape of the other network (a detector size for a recogniser, or the reverse).
    #[error("shape {0:?} is not one of this network")]
    WrongShape(Shape),
    /// `ppocr_rs::exec::DeviceSession` exists but the registry does not build it yet: it needs the
    /// model's scratch slot, the governor lease and the weight store of the engine wiring (P2.4).
    #[error(
        "the OCR device session is not wired into the model registry yet (ppocr_rs has \
         `exec::DeviceSession`); `paddleocr_det_trt_uint8` and `paddleocr_rec_trt_uint8` stay on \
         the model server"
    )]
    DeviceSessionNotWired,
}

/// Which network a manifest describes, with its checked spec.
#[derive(Debug, Clone, PartialEq)]
pub enum Network {
    /// The text detector.
    Det(Box<DetSpec>),
    /// The text recogniser.
    Rec(Box<RecSpec>),
}

/// Builds one OCR network.
#[derive(Debug, Clone)]
pub struct OcrBuilder {
    network: Network,
    programs: Vec<(Shape, Program)>,
}

impl OcrBuilder {
    /// A builder of the network `manifest` describes, lowered at each of `shapes`.
    ///
    /// # Errors
    ///
    /// [`OcrError::Spec`] when the manifest is neither network, its spec is one this build does not
    /// take, or a shape is not a bucket; [`OcrError::Buckets`] for no shape or too many;
    /// [`OcrError::WrongShape`] for a recogniser width given to the detector or the reverse.
    pub fn new(manifest: &Manifest, shapes: &[Shape]) -> Result<Self, OcrError> {
        if shapes.is_empty() || shapes.len() > MAX_BUCKETS {
            return Err(OcrError::Buckets(shapes.len()));
        }
        let (network, programs) = match manifest.architecture.as_str() {
            "ppocr_det" => {
                let spec = DetSpec::from_manifest(manifest)?;
                let programs = shapes
                    .iter()
                    .map(|&s| match s {
                        Shape::Det { h, w } => Ok((s, lower_det(&spec, (h, w))?.program)),
                        Shape::Rec { .. } => Err(OcrError::WrongShape(s)),
                    })
                    .collect::<Result<Vec<_>, OcrError>>()?;
                (Network::Det(Box::new(spec)), programs)
            }
            "ppocr_rec" => {
                let spec = RecSpec::from_manifest(manifest)?;
                let programs = shapes
                    .iter()
                    .map(|&s| match s {
                        Shape::Rec { w } => Ok((s, lower_rec(&spec, w)?.program)),
                        Shape::Det { .. } => Err(OcrError::WrongShape(s)),
                    })
                    .collect::<Result<Vec<_>, OcrError>>()?;
                (Network::Rec(Box::new(spec)), programs)
            }
            other => return Err(SpecError::UnknownArchitecture(other.to_owned()).into()),
        };
        Ok(Self { network, programs })
    }

    /// The network and its spec.
    #[must_use]
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// The shapes this builder lowered.
    #[must_use]
    pub fn shapes(&self) -> Vec<Shape> {
        self.programs.iter().map(|(s, _)| *s).collect()
    }
}

impl<D: DeviceBackend> ModelBuilder<D> for OcrBuilder {
    type Model = OcrModel<D>;

    /// The activations of the largest bucket at this batch: every bucket's calls run one at a
    /// time on the model's runner, so the scratch is the most any one needs.
    fn scratch_bytes(&self, batch_size: u32) -> Result<u64, PlanError> {
        self.programs
            .iter()
            .map(|(_, p)| ppocr_rs::plan::arena(p, batch_size as usize).map(|a| a.total_bytes))
            .try_fold(0, |most, bytes| bytes.map(|b| most.max(b)))
    }

    fn build(&self, _ctx: &LoadContext<'_, D>) -> Result<Self::Model, LoadError> {
        Err(LoadError::Failed(
            OcrError::DeviceSessionNotWired.to_string(),
        ))
    }
}

/// The model type of the builder; nothing constructs one until the session is wired.
pub struct OcrModel<D: DeviceBackend> {
    _device: PhantomData<D>,
}

impl<D: DeviceBackend> Model<D> for OcrModel<D> {
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(
        &mut self,
        _scratch: &mut ScratchSlot<D>,
        _batch: &Batch<InferJob, ShapeKey>,
    ) -> Result<Vec<Outputs>, Fault> {
        Err(Fault::Failed(OcrError::DeviceSessionNotWired.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Manifest {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ppocr_rs/tests/fixtures")
            .join(name);
        Manifest::read(&dir).expect("the fixture's model.json")
    }

    fn det(h: usize, w: usize) -> Shape {
        Shape::det(h, w).expect("a bucket")
    }

    #[test]
    fn each_network_is_named_and_lowered_at_its_buckets() {
        let d = OcrBuilder::new(&fixture("tiny_det"), &[det(64, 96), det(32, 32)]).expect("det");
        assert!(matches!(d.network(), Network::Det(_)));
        assert_eq!(d.shapes(), [det(64, 96), det(32, 32)]);
        let widths = [
            Shape::rec(72).expect("a bucket"),
            Shape::rec(75).expect("a bucket"),
        ];
        let r = OcrBuilder::new(&fixture("tiny_rec"), &widths).expect("rec");
        assert!(matches!(r.network(), Network::Rec(_)));
    }

    #[test]
    fn the_scratch_is_the_largest_buckets_memory_plan_and_grows_with_the_batch() {
        let shapes = [det(32, 32), det(64, 96)];
        let builder = OcrBuilder::new(&fixture("tiny_det"), &shapes).expect("det");
        let scratch = |b: &OcrBuilder, batch: u32| {
            ModelBuilder::<gpu_runtime::fake::FakeDevice>::scratch_bytes(b, batch).expect("a plan")
        };
        let plan = |shape: Shape, batch: usize| {
            let Shape::Det { h, w } = shape else {
                panic!("a detector shape")
            };
            let spec = DetSpec::from_manifest(&fixture("tiny_det")).expect("spec");
            let p = lower_det(&spec, (h, w)).expect("lowers").program;
            ppocr_rs::plan::arena(&p, batch)
                .expect("a plan")
                .total_bytes
        };
        assert_eq!(scratch(&builder, 1), plan(det(64, 96), 1));
        assert_eq!(scratch(&builder, 3), plan(det(64, 96), 3));
        assert!(scratch(&builder, 3) > scratch(&builder, 1));
        let small = OcrBuilder::new(&fixture("tiny_det"), &[det(32, 32)]).expect("det");
        assert!(scratch(&small, 1) < scratch(&builder, 1));
    }

    #[test]
    fn a_shape_of_the_other_network_or_none_or_a_non_bucket_is_refused() {
        let rec = Shape::rec(72).expect("a bucket");
        assert_eq!(
            OcrBuilder::new(&fixture("tiny_det"), &[rec]).err(),
            Some(OcrError::WrongShape(rec))
        );
        assert_eq!(
            OcrBuilder::new(&fixture("tiny_rec"), &[det(32, 32)]).err(),
            Some(OcrError::WrongShape(det(32, 32)))
        );
        assert_eq!(
            OcrBuilder::new(&fixture("tiny_det"), &[]).err(),
            Some(OcrError::Buckets(0))
        );
        assert_eq!(
            OcrBuilder::new(&fixture("tiny_det"), &vec![det(32, 32); MAX_BUCKETS + 1]).err(),
            Some(OcrError::Buckets(MAX_BUCKETS + 1))
        );
        assert!(Shape::det(33, 32).is_err());
    }

    #[test]
    fn another_architecture_is_not_an_ocr_network() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vit_rs/tests/fixtures/tiny_pe");
        let text = std::fs::read_to_string(dir.join("model.json")).expect("a manifest");
        assert!(matches!(
            Manifest::parse(&text),
            Err(SpecError::UnknownArchitecture(n)) if n == "pe"
        ));
    }
}
