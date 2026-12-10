//! The face networks on the TensorRT executor (plan 09 sections 3.2, 5 and 9.1): SCRFD and ArcFace,
//! whose tail after the engine is nothing but a read.
//!
//! The `rust` executor's programs end in the raw heads (SCRFD, `[cells][anchors * 15]`) and the raw
//! embedding (ArcFace, one row); the anchors, the box decode, the suppression, the alignment and the
//! embedding's normalisation are host Rust in `frame_engine`. So the engine's one output is that same
//! buffer (`export/trt/sources/faces.py`: role `cells` or `embedding`), the tail program has no step,
//! and everything after the session is the code the `rust` executor feeds, unchanged.
//!
//! - [`FaceTails`]: the empty tail of each served shape, its one map and the compact read of the
//!   detector, from the lowering of the `rust` program (its output buffer), so the engine and the
//!   program agree on rows and width by construction and a record that disagrees is refused.
//! - [`TrtFaces`]: the [`RowsRun`] of a loaded engine. The detector answers the compact rows-above
//!   read of `compact_rows` when its manifest offers a floor, as the `rust` executor does. An FP16
//!   engine's guard flags an image whose trunk output holds a NaN or an infinity; that image alone is
//!   rerun on the FP32 engine (opened on the first flag, counted in
//!   `op_frame_engine_model_fp16_fallbacks` and `op_frame_engine_model_fp16_reruns`), and a compact
//!   read of it comes back as the whole rerun. A flagged image is never answered from its infinities.

use faces_rs::arcface::{self, ArcfaceSpec};
use faces_rs::manifest::Manifest;
use faces_rs::scrfd::{self, ScrfdSpec};
use gpu_nn::net::cuda::{DeviceSource, ImageRows, RowsReadSpec};
use gpu_nn::net::{BufferId, Maps, Program, ProgramInput};
use gpu_runtime::Fault;

use super::detect::{Reruns, TrunkRun};
use super::engine_json::EngineRecord;
use super::trunk::{CHANNELS, RoleMaps, TrunkTails};
use crate::models::device::{COMPACT_CELL_CAP, face_hw};
use crate::models::rows::RowsRun;

/// The role of SCRFD's one output: the rows of the `rust` program's buffer.
pub const CELLS: &str = "cells";
/// The role of ArcFace's one output: the raw embedding.
pub const EMBEDDING: &str = "embedding";

/// Which face network, with what its engine's record must say.
#[derive(Debug, Clone, PartialEq)]
enum Network {
    /// SCRFD: the strides of its levels, and the compact read when the manifest offers a floor.
    Detector {
        strides: Vec<i64>,
        compact: Option<(f32, RowsReadSpec)>,
    },
    /// ArcFace: its input side, the one "level" whose stride makes the input one row.
    Recogniser { side: i64 },
}

/// The tails of a face network at each shape it serves, and the map its engine's output fills.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceTails {
    hw: Vec<(usize, usize)>,
    tails: Vec<Program>,
    roles: Vec<RoleMaps>,
    network: Network,
}

/// The empty tail over the buffer a lowered program answers: the engine fills it, nothing runs.
fn read_only(full: &Program) -> Result<Program, String> {
    let desc = *full
        .buffers
        .get(full.output.0 as usize)
        .ok_or("the program's output is not one of its buffers")?;
    let tail = Program {
        buffers: vec![desc],
        weights: Vec::new(),
        steps: Vec::new(),
        input: ProgramInput::Maps(Maps::new(&[BufferId(0)]).map_err(|e| e.to_string())?),
        output: BufferId(0),
    };
    tail.validate().map_err(|e| e.to_string())?;
    Ok(tail)
}

/// The empty tail of each of `shapes`, over the program `lower` makes at it.
fn tails_of<E: std::fmt::Display>(
    shapes: &[(usize, usize)],
    lower: impl Fn((usize, usize)) -> Result<Program, E>,
) -> Result<Vec<Program>, String> {
    shapes
        .iter()
        .map(|&hw| {
            let full = lower(hw).map_err(|e| format!("{hw:?}: {e}"))?;
            read_only(&full)
        })
        .collect()
}

impl FaceTails {
    /// The tails of the face network `manifest` describes at each of `shapes`.
    ///
    /// # Errors
    ///
    /// The text of the refusal: a network that is neither SCRFD nor ArcFace, a spec this build does
    /// not take, a shape that does not lower, or the recogniser at more than one shape.
    pub fn of(manifest: &Manifest, shapes: &[(usize, usize)]) -> Result<Self, String> {
        if shapes.is_empty() {
            return Err("a network is served at at least one shape".to_owned());
        }
        let (role, network, tails) = match manifest.architecture.as_str() {
            "scrfd" => {
                let spec = ScrfdSpec::from_manifest(manifest).map_err(|e| e.to_string())?;
                let compact = manifest.decode_score_floor.map(|floor| {
                    let rows = faces_rs::exec::CompactRows {
                        anchors: spec.head.anchors,
                        floor,
                        cap: COMPACT_CELL_CAP,
                    };
                    (floor, rows.spec())
                });
                let strides = spec.strides.iter().map(|s| *s as i64).collect();
                let tails = tails_of(shapes, |hw| scrfd::lower(&spec, hw).map(|l| l.program))?;
                (CELLS, Network::Detector { strides, compact }, tails)
            }
            "iresnet" => {
                if shapes.len() != 1 {
                    return Err("the recogniser is served at one shape".to_owned());
                }
                let spec = ArcfaceSpec::from_manifest(manifest).map_err(|e| e.to_string())?;
                let side = i64::try_from(shapes[0].0).map_err(|e| e.to_string())?;
                let tails = tails_of(shapes, |hw| arcface::lower(&spec, hw).map(|l| l.program))?;
                (EMBEDDING, Network::Recogniser { side }, tails)
            }
            other => return Err(format!("architecture {other:?} is not a face network")),
        };
        Ok(Self {
            hw: shapes.to_vec(),
            roles: shapes.iter().map(|_| vec![(role, BufferId(0))]).collect(),
            tails,
            network,
        })
    }

    /// Whether this is the detector.
    #[must_use]
    pub fn is_detector(&self) -> bool {
        matches!(self.network, Network::Detector { .. })
    }

    /// The floor and the gather of the detector's compact read, when its manifest offers one.
    #[must_use]
    pub fn compact(&self) -> Option<&(f32, RowsReadSpec)> {
        match &self.network {
            Network::Detector { compact, .. } => compact.as_ref(),
            Network::Recogniser { .. } => None,
        }
    }

    /// Values of one image's answer at shape `index`.
    fn values_per_image(&self, index: usize) -> usize {
        let tail = &self.tails[index];
        let desc = tail.buffers[tail.output.0 as usize];
        desc.rows * desc.c
    }

    /// Refuses a record whose outputs are not this network's: the one output its role names, with
    /// the levels the manifest implies.
    ///
    /// # Errors
    ///
    /// The text of the refusal, naming both.
    pub fn check_record(&self, record: &EngineRecord) -> Result<(), String> {
        let (role, levels) = match &self.network {
            Network::Detector { strides, .. } => (CELLS, strides.clone()),
            Network::Recogniser { side } => (EMBEDDING, vec![*side]),
        };
        match record.outputs.as_slice() {
            [only] if only.role == role && only.levels == levels => Ok(()),
            [only] => Err(format!(
                "output {} fills role {:?} over levels {:?}, the network's is {role:?} over {levels:?}",
                only.name, only.role, only.levels
            )),
            many => Err(format!(
                "{} outputs; a face network's engine has one, role {role:?}",
                many.len()
            )),
        }
    }
}

impl TrunkTails for FaceTails {
    fn hw(&self) -> &[(usize, usize)] {
        &self.hw
    }

    fn roles(&self) -> &[RoleMaps] {
        &self.roles
    }

    fn programs(&self) -> &[Program] {
        &self.tails
    }
}

/// The device bytes of a session of `record`'s engine serving `tails` at batches up to `max_batch`:
/// the arena (the engine's output and scratch), the input and, with the guard, the flags.
///
/// # Errors
///
/// The text of a record the tails do not fit, or a layout refused.
pub fn face_lease(
    record: &EngineRecord,
    tails: &FaceTails,
    max_batch: usize,
    guard: bool,
) -> Result<u64, String> {
    tails.check_record(record)?;
    super::detect::trunk_lease(record, tails, max_batch, guard)
}

/// A face network's TensorRT session (module docs).
pub struct TrtFaces {
    primary: Box<dyn TrunkRun>,
    reruns: Reruns,
    tails: FaceTails,
}

impl TrtFaces {
    /// `primary` serving `tails`; an FP16 engine's `reruns` have the FP32 engine.
    pub fn new(primary: Box<dyn TrunkRun>, reruns: Reruns, tails: FaceTails) -> Self {
        Self {
            primary,
            reruns,
            tails,
        }
    }

    /// The index of the shape a call's trailing input shape `[c, h, w]` names.
    fn shape_of(&self, trailing: &[i64]) -> Result<usize, Fault> {
        let hw = face_hw(trailing)?;
        self.tails.hw.iter().position(|s| *s == hw).ok_or_else(|| {
            Fault::Failed(format!(
                "no session at the input shape {hw:?}; this model was built for {:?}",
                self.tails.hw
            ))
        })
    }
}

impl RowsRun for TrtFaces {
    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let shape = self.shape_of(trailing)?;
        let read = self.primary.run(shape, batch, parts)?;
        let (h, w) = self.tails.hw[shape];
        self.reruns
            .settle_rows((shape, batch, CHANNELS * h * w), parts, (read, None))
    }

    fn compact_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Option<(f32, Vec<ImageRows>)>, Fault> {
        let Some((floor, _)) = self.tails.compact() else {
            return Ok(None);
        };
        let floor = *floor;
        let shape = self.shape_of(trailing)?;
        let read = self.primary.run_compact(shape, batch, parts)?;
        let again = if read.flagged.is_empty() {
            Vec::new()
        } else {
            let (h, w) = self.tails.hw[shape];
            let each = self.tails.values_per_image(shape);
            self.reruns.rows(
                (shape, CHANNELS * h * w),
                parts,
                (&read.flagged, None),
                each,
            )?
        };
        // the flagged images, in batch order, take the rerun rows in the same order
        let mut again = again.into_iter();
        let images = read
            .images
            .into_iter()
            .enumerate()
            .map(|(image, rows)| match rows {
                Some(rows) => Ok(rows),
                None if read.flagged.contains(&image) => again
                    .next()
                    .map(ImageRows::Whole)
                    .ok_or_else(|| Fault::Failed("a rerun row is missing".to_owned())),
                None => Err(Fault::Failed(format!(
                    "image {image} came back with no rows and no flag"
                ))),
            })
            .collect::<Result<Vec<_>, Fault>>()?;
        Ok(Some((floor, images)))
    }
}

#[cfg(test)]
mod tests;
