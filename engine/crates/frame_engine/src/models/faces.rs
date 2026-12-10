//! The SCRFD detector and the ArcFace recogniser as families of the in-process path (card P4.2,
//! wired by P2.4): behind the existing [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`FacesBuilder`] reads a converted model's manifest, names which network it is, checks its spec
//! (`faces_rs::scrfd::ScrfdSpec`, `faces_rs::arcface::ArcfaceSpec`) and lowers it at the manifest's
//! input size, for the memory plan of the session's arena. The wired session is
//! [`faces_rs::exec::DeviceSession`]; [`super::rows::ScrfdForward`] answers the nine head tensors
//! and [`super::rows::EmbedForward`] the recogniser's `output`. The anchors, the box decode, the
//! non-maximum suppression, the alignment and the embedding's normalisation stay where they are.

use faces_rs::arcface::{self, ArcfaceSpec};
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

/// The manifest's `[3, height, width]` input as `(height, width)`.
///
/// # Errors
///
/// [`FacesError::Spec`] for any other shape.
pub fn manifest_hw(manifest: &Manifest) -> Result<(usize, usize), FacesError> {
    match manifest.input_shape.as_slice() {
        [3, h, w] => Ok((*h, *w)),
        other => Err(SpecError::Manifest(format!(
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
    fn the_arena_of_each_network_is_its_largest_memory_plan_and_grows_with_the_batch() {
        for folder in ["tiny_scrfd", "tiny_arcface"] {
            let builder = FacesBuilder::new(&fixture(folder), wiring(4)).expect("a network");
            assert_arena_follows_plan(folder, &builder, |batch| {
                faces_rs::plan::arena(&builder.plan().programs[0].1, batch)
                    .expect("a plan")
                    .total_bytes
            });
        }
    }

    #[test]
    fn the_lease_of_a_network_is_the_largest_plan_of_the_precision_it_serves() {
        for folder in ["tiny_scrfd", "tiny_arcface"] {
            let builder = FacesBuilder::new(&fixture(folder), wiring(4)).expect("a network");
            let program = &builder.plan().programs[0].1;
            let fp = gpu_nn::net::fp16::Fp16Program::new(program).expect("an FP16 form");
            // the planners' own figures, not the session's shape function
            let largest32 = (1..=4)
                .map(|b| {
                    faces_rs::plan::arena(program, b)
                        .expect("a plan")
                        .total_bytes
                })
                .max()
                .expect("a size");
            let largest16 = (1..=4)
                .map(|b| {
                    faces_rs::plan::arena_fp16(&fp, b)
                        .expect("a plan")
                        .total_bytes
                })
                .max()
                .expect("a size");
            let lease = |precision| {
                FacesBuilder::with_precision(&fixture(folder), wiring(4), precision)
                    .expect("a network")
                    .session_bytes()
                    .expect("a plan")
            };
            assert_eq!(lease(Precision::Fp32), largest32, "{folder}");
            assert_eq!(lease(Precision::Fp16), largest16, "{folder}");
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
