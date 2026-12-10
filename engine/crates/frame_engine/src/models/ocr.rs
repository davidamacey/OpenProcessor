//! The PP-OCRv6 medium text detector and recogniser as families of the in-process path (card
//! P4.3, wired by P2.4): behind the existing [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`OcrBuilder`] reads a converted model's manifest, names which network it is, checks its spec
//! (`ppocr_rs::DetSpec`, `ppocr_rs::RecSpec`) and lowers it at every shape bucket it is asked to
//! have ready (`ppocr_rs::buckets::Shape`); the session's arena is planned for the largest shape the
//! network takes, because any other shape is lowered on its first call. The wired session is
//! [`ppocr_rs::exec::DeviceSession`], one program per shape;
//! [`super::rows::OcrDetForward`] answers the detector's `fetch_name_0` map and
//! [`super::rows::OcrRecForward`] the recogniser's `indices` and `scores`.

use gpu_nn::net::Program;
use gpu_runtime::DeviceBackend;
use ppocr_rs::buckets::Shape;
use ppocr_rs::graph::{MAX_SIDE, MAX_WIDTH, lower_det, lower_rec};
use ppocr_rs::manifest::Manifest;
use ppocr_rs::{DetSpec, RecSpec, SpecError};

use super::wired::{SessionPlan, WiredBuilder, Wiring, largest_arena};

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
}

/// Which network a manifest describes, with its checked spec.
#[derive(Debug, Clone, PartialEq)]
pub enum Network {
    /// The text detector.
    Det(Box<DetSpec>),
    /// The text recogniser.
    Rec(Box<RecSpec>),
}

/// The memory plan of one OCR network's session: which network it is, its program per bucket and
/// the program of the largest shape it takes. The session's arena is sized for that one, so a
/// shape outside the buckets is lowered on its first call and always fits.
pub struct OcrPlan {
    network: Network,
    programs: Vec<(Shape, Program)>,
    ceiling: Program,
}

impl OcrPlan {
    /// The network and its spec.
    #[must_use]
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// The shapes this plan lowered.
    #[must_use]
    pub fn shapes(&self) -> Vec<Shape> {
        self.programs.iter().map(|(s, _)| *s).collect()
    }
}

impl SessionPlan for OcrPlan {
    fn arena_bytes(&self, max_batch: u32) -> Result<u64, String> {
        largest_arena(
            self.programs
                .iter()
                .map(|(_, p)| p)
                .chain(std::iter::once(&self.ceiling)),
            max_batch,
            |p, b| ppocr_rs::plan::arena(p, b).map(|a| a.total_bytes),
        )
    }
}

/// Builds one OCR network.
pub type OcrBuilder<D> = WiredBuilder<D, OcrPlan>;

impl<D: DeviceBackend> OcrBuilder<D> {
    /// A builder of the network `manifest` describes, lowered at each of `shapes`.
    ///
    /// # Errors
    ///
    /// [`OcrError::Spec`] when the manifest is neither network, its spec is one this build does not
    /// take, or a shape is not a bucket; [`OcrError::Buckets`] for no shape or too many;
    /// [`OcrError::WrongShape`] for a recogniser width given to the detector or the reverse.
    pub fn new(manifest: &Manifest, shapes: &[Shape], wiring: Wiring<D>) -> Result<Self, OcrError> {
        if shapes.is_empty() || shapes.len() > MAX_BUCKETS {
            return Err(OcrError::Buckets(shapes.len()));
        }
        let (network, programs, ceiling) = match manifest.architecture.as_str() {
            "ppocr_det" => {
                let spec = DetSpec::from_manifest(manifest)?;
                let programs = shapes
                    .iter()
                    .map(|&s| match s {
                        Shape::Det { h, w } => Ok((s, lower_det(&spec, (h, w))?.program)),
                        Shape::Rec { .. } => Err(OcrError::WrongShape(s)),
                    })
                    .collect::<Result<Vec<_>, OcrError>>()?;
                let ceiling = lower_det(&spec, (MAX_SIDE, MAX_SIDE))?.program;
                (Network::Det(Box::new(spec)), programs, ceiling)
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
                let ceiling = lower_rec(&spec, MAX_WIDTH)?.program;
                (Network::Rec(Box::new(spec)), programs, ceiling)
            }
            other => return Err(SpecError::UnknownArchitecture(other.to_owned()).into()),
        };
        Ok(Self::with_plan(
            OcrPlan {
                network,
                programs,
                ceiling,
            },
            wiring,
        ))
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::models::wired::test_support::wiring;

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
        let d = OcrBuilder::new(&fixture("tiny_det"), &[det(64, 96), det(32, 32)], wiring(4))
            .expect("det");
        assert!(matches!(d.plan().network(), Network::Det(_)));
        assert_eq!(d.plan().shapes(), [det(64, 96), det(32, 32)]);
        let widths = [
            Shape::rec(72).expect("a bucket"),
            Shape::rec(75).expect("a bucket"),
        ];
        let r = OcrBuilder::new(&fixture("tiny_rec"), &widths, wiring(4)).expect("rec");
        assert!(matches!(r.plan().network(), Network::Rec(_)));
    }

    #[test]
    fn the_arena_is_the_largest_shapes_memory_plan_and_grows_with_the_batch() {
        let shapes = [det(32, 32), det(64, 96)];
        let builder = OcrBuilder::new(&fixture("tiny_det"), &shapes, wiring(3)).expect("det");
        let spec = DetSpec::from_manifest(&fixture("tiny_det")).expect("spec");
        let plan = |h: usize, w: usize, batch: usize| {
            let p = lower_det(&spec, (h, w)).expect("lowers").program;
            ppocr_rs::plan::arena(&p, batch)
                .expect("a plan")
                .total_bytes
        };
        // a shape outside the buckets is lowered on its first call, so the arena holds the
        // largest shape the network takes, not the largest bucket
        let session = builder.session_bytes().expect("a plan");
        assert_eq!(session, plan(MAX_SIDE, MAX_SIDE, 3));
        assert!(session > plan(64, 96, 3));
        assert!(plan(MAX_SIDE, MAX_SIDE, 3) > plan(MAX_SIDE, MAX_SIDE, 1));
        let narrow = OcrBuilder::new(&fixture("tiny_det"), &[det(32, 32)], wiring(3)).expect("det");
        assert_eq!(narrow.session_bytes().expect("a plan"), session);
    }

    #[test]
    fn a_shape_of_the_other_network_or_none_or_a_non_bucket_is_refused() {
        let rec = Shape::rec(72).expect("a bucket");
        let refused = |manifest: &str, shapes: &[Shape]| {
            OcrBuilder::new(&fixture(manifest), shapes, wiring(4)).err()
        };
        assert_eq!(refused("tiny_det", &[rec]), Some(OcrError::WrongShape(rec)));
        assert_eq!(
            refused("tiny_rec", &[det(32, 32)]),
            Some(OcrError::WrongShape(det(32, 32)))
        );
        assert_eq!(refused("tiny_det", &[]), Some(OcrError::Buckets(0)));
        assert_eq!(
            refused("tiny_det", &vec![det(32, 32); MAX_BUCKETS + 1]),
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
