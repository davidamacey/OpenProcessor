//! The SCRFD detector, the ArcFace recogniser and the two models of the face landmarker as families of
//! the in-process path (card P4.2, wired by P2.4): behind the existing [`gpu_runtime::ModelBuilder`]
//! trait.
//!
//! [`FacesBuilder`] reads a converted model's manifest, names which network it is, checks its spec
//! (`faces_rs::scrfd::ScrfdSpec`, `faces_rs::arcface::ArcfaceSpec`) and lowers it at the manifest's
//! input size, for the memory plan of the session's arena. The wired session is
//! [`faces_rs::exec::DeviceSession`]; [`super::rows::ScrfdForward`] answers the nine head tensors
//! and [`super::rows::EmbedForward`] the recogniser's `output`. The anchors, the box decode, the
//! non-maximum suppression, the alignment and the embedding's normalisation stay where they are.

use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::blendshape::points::{INPUT_CHANNELS, INPUT_ROWS};
use faces_rs::blendshape::{self, BlendshapeSpec};
use faces_rs::facemesh::{self, FacemeshSpec};
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, ScrfdSpec};
use faces_rs::{Lowered, SpecError};
use gpu_nn::net::Program;
use gpu_nn::net::cuda::shared_arena_bytes;
use gpu_nn::net::fp16::Precision;
use gpu_runtime::DeviceBackend;

use super::wired::{SessionPlan, WiredBuilder, Wiring};

/// Why a face model is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum FacesError {
    /// The manifest or its spec is not a network this build knows, or it cannot be lowered.
    #[error("face manifest: {0}")]
    Spec(#[from] SpecError),
}

/// Which network a manifest describes, with its checked spec.
#[derive(Debug, Clone, PartialEq)]
pub enum Network {
    /// The SCRFD 10G detector.
    Detector(Box<ScrfdSpec>),
    /// The ArcFace IResNet-50 recogniser.
    Recogniser(Box<ArcfaceSpec>),
    /// The face landmarker (`FaceMesh` V2): 478 landmarks of a 256 x 256 crop.
    Landmarker(Box<FacemeshSpec>),
    /// The blendshape model: 52 expression scores of 146 landmark points.
    Blendshapes(Box<BlendshapeSpec>),
}

/// Whether the TensorRT executor can serve the face network of `architecture`: its tails read SCRFD's cells and
/// `ArcFace`'s embedding ([`super::trt::faces::FaceTails`]). Every other one, the landmark models today, runs on
/// the `rust` executor only; the build's list and the load both ask here.
#[must_use]
pub fn has_tensorrt_form(architecture: &str) -> bool {
    matches!(architecture, "scrfd" | "iresnet")
}

/// The memory plan of one face network's session: which network it is and its program at each input
/// shape it serves.
pub struct FacesPlan {
    network: Network,
    programs: Vec<((usize, usize), Program)>,
    precision: Precision,
}

impl FacesPlan {
    /// The network and its spec.
    #[must_use]
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// The input height and width of the first (the manifest's own) shape.
    #[must_use]
    pub fn input_hw(&self) -> (usize, usize) {
        self.programs.first().map_or((0, 0), |(hw, _)| *hw)
    }

    /// The input shapes the session serves, `(height, width)`, in the order they were given.
    #[must_use]
    pub fn shapes(&self) -> Vec<(usize, usize)> {
        self.programs.iter().map(|(hw, _)| *hw).collect()
    }
}

impl SessionPlan for FacesPlan {
    fn arena_bytes(&self, max_batch: u32) -> Result<u64, String> {
        let programs: Vec<&Program> = self.programs.iter().map(|(_, p)| p).collect();
        shared_arena_bytes(
            &programs,
            self.precision == Precision::Fp16,
            max_batch as usize,
        )
        .map_err(|e| e.to_string())
    }
}

/// Builds one face network.
pub type FacesBuilder<D> = WiredBuilder<D, FacesPlan>;

impl<D: DeviceBackend> FacesBuilder<D> {
    /// A builder of the network `manifest` describes, lowered at the manifest's input size.
    ///
    /// # Errors
    ///
    /// [`FacesError::Spec`] when the manifest is neither the detector nor the recogniser, its spec is
    /// one this build does not take, or the network cannot be lowered at its input size.
    pub fn new(manifest: &Manifest, wiring: Wiring<D>) -> Result<Self, FacesError> {
        Self::with_precision(manifest, wiring, Precision::Fp32)
    }

    /// [`Self::new`] for a network the session serves at `precision`: its arena is planned for that
    /// precision.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn with_precision(
        manifest: &Manifest,
        wiring: Wiring<D>,
        precision: Precision,
    ) -> Result<Self, FacesError> {
        let own = manifest_hw(manifest)?;
        Self::with_shapes(manifest, wiring, precision, &[own])
    }

    /// A builder of the network served at each of `shapes` (`(height, width)`, at least one) from one
    /// arena: the lease is the largest plan of the session's precision over every shape. Only the
    /// detector is served at more than one shape.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; also for no shape, or several for the recogniser.
    pub fn with_shapes(
        manifest: &Manifest,
        wiring: Wiring<D>,
        precision: Precision,
        shapes: &[(usize, usize)],
    ) -> Result<Self, FacesError> {
        if shapes.is_empty() {
            return Err(
                SpecError::Manifest("a network is served at at least one shape".into()).into(),
            );
        }
        let lower_all = |lower: &dyn Fn((usize, usize)) -> Result<Lowered, SpecError>| {
            shapes
                .iter()
                .map(|&hw| Ok((hw, lower(hw)?.program)))
                .collect::<Result<Vec<_>, SpecError>>()
        };
        let (network, programs) = match manifest.architecture.as_str() {
            "scrfd" => {
                let spec = ScrfdSpec::from_manifest(manifest)?;
                let programs = lower_all(&|hw| scrfd::lower(&spec, hw))?;
                (Network::Detector(Box::new(spec)), programs)
            }
            "iresnet" => {
                if shapes.len() != 1 {
                    return Err(SpecError::Manifest(
                        "the recogniser is served at one shape".into(),
                    )
                    .into());
                }
                let spec = ArcfaceSpec::from_manifest(manifest)?;
                let programs = lower_all(&|hw| arcface::lower(&spec, hw))?;
                (Network::Recogniser(Box::new(spec)), programs)
            }
            "facemesh_v2" => {
                let spec = FacemeshSpec::from_manifest(manifest)?;
                if shapes != [(spec.side, spec.side)] {
                    return Err(SpecError::Manifest(format!(
                        "the landmarker is served at its own {0} x {0}",
                        spec.side
                    ))
                    .into());
                }
                let programs = lower_all(&|_| facemesh::lower(&spec))?;
                (Network::Landmarker(Box::new(spec)), programs)
            }
            "blendshape_v2" => {
                if shapes != [(INPUT_ROWS, INPUT_CHANNELS)] {
                    return Err(SpecError::Manifest(
                        "the blendshape model is served at its one input".into(),
                    )
                    .into());
                }
                let spec = BlendshapeSpec::from_manifest(manifest)?;
                let programs = lower_all(&|_| blendshape::lower(&spec))?;
                (Network::Blendshapes(Box::new(spec)), programs)
            }
            other => return Err(SpecError::UnknownArchitecture(other.to_owned()).into()),
        };
        Ok(Self::with_plan(
            FacesPlan {
                network,
                programs,
                precision,
            },
            wiring,
        ))
    }
}

/// The manifest's input as the `(height, width)` it is served at: `[3, height, width]` of the
/// networks that read planar pixels, `[height, width, 3]` of the landmarker (the source graph's
/// NHWC) and the program's own rows and channels for the blendshape model (its points are
/// `[146, 2]`).
///
/// # Errors
///
/// [`FacesError::Spec`] for any other shape.
pub fn manifest_hw(manifest: &Manifest) -> Result<(usize, usize), FacesError> {
    match (
        manifest.architecture.as_str(),
        manifest.input_shape.as_slice(),
    ) {
        ("facemesh_v2", [h, w, 3]) => Ok((*h, *w)),
        ("blendshape_v2", [_, 2]) => Ok((INPUT_ROWS, INPUT_CHANNELS)),
        ("facemesh_v2" | "blendshape_v2", other) => Err(SpecError::Manifest(format!(
            "input_shape {other:?} is not the shape of its model"
        ))
        .into()),
        (_, [3, h, w]) => Ok((*h, *w)),
        (_, other) => Err(SpecError::Manifest(format!(
            "input_shape {other:?} is not [3, height, width]"
        ))
        .into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::wired::test_support::{assert_arena_follows_plan, wiring};

    fn fixture(name: &str) -> Manifest {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../faces_rs/tests/fixtures")
            .join(name);
        Manifest::read(&dir).expect("the fixture's model.json")
    }

    #[test]
    fn each_network_is_named_and_lowered() {
        for (folder, is_detector) in [("tiny_scrfd", true), ("tiny_arcface", false)] {
            let builder = FacesBuilder::new(&fixture(folder), wiring(4)).expect("a network");
            assert_eq!(
                matches!(builder.plan().network(), Network::Detector(_)),
                is_detector,
                "{folder}"
            );
        }
    }

    #[test]
    fn the_landmark_networks_are_named_and_lowered_at_their_own_input() {
        let mesh = FacesBuilder::new(&fixture("tiny_facemesh"), wiring(4)).expect("a landmarker");
        assert!(matches!(mesh.plan().network(), Network::Landmarker(_)));
        assert_eq!(mesh.plan().input_hw(), (16, 16));
        let blend =
            FacesBuilder::new(&fixture("tiny_blendshape"), wiring(4)).expect("a blendshape model");
        assert!(matches!(blend.plan().network(), Network::Blendshapes(_)));
        assert_eq!(blend.plan().input_hw(), (INPUT_ROWS, INPUT_CHANNELS));
        // another size than the one input of each is refused
        assert!(
            FacesBuilder::with_shapes(
                &fixture("tiny_facemesh"),
                wiring(4),
                Precision::Fp32,
                &[(32, 32)]
            )
            .is_err()
        );
        assert!(
            FacesBuilder::with_shapes(
                &fixture("tiny_blendshape"),
                wiring(4),
                Precision::Fp32,
                &[(8, 8)]
            )
            .is_err()
        );
    }

    #[test]
    fn the_arena_of_each_network_is_its_largest_memory_plan_and_grows_with_the_batch() {
        for folder in [
            "tiny_scrfd",
            "tiny_arcface",
            "tiny_facemesh",
            "tiny_blendshape",
        ] {
            let builder = FacesBuilder::new(&fixture(folder), wiring(4)).expect("a network");
            assert_arena_follows_plan(folder, &builder, |batch| {
                faces_rs::plan::arena(&builder.plan().programs[0].1, batch)
                    .expect("a plan")
                    .total_bytes
            });
        }
    }

    /// `(lease, the planners' own largest figure over batches 1 to 4)` of `folder` at FP32 and FP16.
    fn leases(folder: &str) -> [(u64, u64); 2] {
        let builder = FacesBuilder::new(&fixture(folder), wiring(4)).expect("a network");
        let program = &builder.plan().programs[0].1;
        let fp = gpu_nn::net::fp16::Fp16Program::new(program).expect("an FP16 form");
        let largest = |plan: &dyn Fn(usize) -> u64| (1..=4).map(plan).max().expect("a size");
        let largest32 = largest(&|b| {
            faces_rs::plan::arena(program, b)
                .expect("a plan")
                .total_bytes
        });
        let largest16 = largest(&|b| {
            faces_rs::plan::arena_fp16(&fp, b)
                .expect("a plan")
                .total_bytes
        });
        let lease = |precision| {
            FacesBuilder::with_precision(&fixture(folder), wiring(4), precision)
                .expect("a network")
                .session_bytes()
                .expect("a plan")
        };
        [
            (lease(Precision::Fp32), largest32),
            (lease(Precision::Fp16), largest16),
        ]
    }

    #[test]
    fn the_lease_of_a_network_is_the_largest_plan_of_the_precision_it_serves() {
        for folder in [
            "tiny_scrfd",
            "tiny_arcface",
            "tiny_facemesh",
            "tiny_blendshape",
        ] {
            let [(lease32, largest32), (lease16, largest16)] = leases(folder);
            assert_eq!(lease32, largest32, "{folder}");
            assert_eq!(lease16, largest16, "{folder}");
        }
    }

    #[test]
    fn the_fp16_plan_of_a_face_network_is_smaller_than_its_fp32_plan() {
        // the tiny landmark models are not here: their arenas are dominated by the FP32 rows of
        // their answers, which no precision shrinks
        for folder in ["tiny_scrfd", "tiny_arcface"] {
            let [(_, largest32), (_, largest16)] = leases(folder);
            assert!(largest16 < largest32, "{folder}");
        }
    }

    #[test]
    fn the_lease_of_a_detector_shape_set_is_the_largest_plan_over_every_shape() {
        let manifest = fixture("tiny_scrfd");
        let (side, long) = (64, 96);
        let shapes = [(side, side), (side, long), (long, side)];
        let spec = ScrfdSpec::from_manifest(&manifest).expect("a detector");
        let programs: Vec<Program> = shapes
            .iter()
            .map(|&hw| scrfd::lower(&spec, hw).expect("lowers").program)
            .collect();
        for precision in [Precision::Fp32, Precision::Fp16] {
            // the planners' own figures, not the session's shape function
            let largest = programs
                .iter()
                .flat_map(|p| {
                    let fp = gpu_nn::net::fp16::Fp16Program::new(p).expect("an FP16 form");
                    (1..=4).map(move |b| match precision {
                        Precision::Fp32 => faces_rs::plan::arena(p, b),
                        Precision::Fp16 => faces_rs::plan::arena_fp16(&fp, b),
                    })
                })
                .map(|a| a.expect("a plan").total_bytes)
                .max()
                .expect("a size");
            let set =
                FacesBuilder::with_shapes(&manifest, wiring(4), precision, &shapes).expect("a set");
            assert_eq!(
                set.session_bytes().expect("a plan"),
                largest,
                "{precision:?}"
            );
            assert_eq!(set.plan().shapes(), shapes);
            assert_eq!(set.plan().input_hw(), (side, side));
        }
        assert!(
            FacesBuilder::with_shapes(&manifest, wiring(4), Precision::Fp32, &[]).is_err(),
            "no shape"
        );
        let recogniser = FacesBuilder::with_shapes(
            &fixture("tiny_arcface"),
            wiring(4),
            Precision::Fp32,
            &[(32, 32), (32, 64)],
        );
        assert!(recogniser.is_err(), "the recogniser has one shape");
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
            FacesBuilder::new(&manifest, wiring(4)),
            Err(FacesError::Spec(SpecError::Manifest(_)))
        ));
    }
}
