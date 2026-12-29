//! Which executor runs a family's networks (plan 09 sections 3.1, 4.4 and 8): the `rust` executor
//! (our own kernels, [`super::device::CudaSessions`]) or the `tensorrt` executor (a TensorRT engine
//! for the trunk and the same tail kernels, [`super::trt`]).
//!
//! The choice is a setting per family (`OP_FRAME_ENGINE_EXECUTOR`, `OP_FRAME_ENGINE_EXECUTOR_FAMILIES`),
//! resolved once when a model loads: `rust` is `rust`; `tensorrt` runs a current engine and refuses
//! the load, naming the cause, when there is none (never a quiet switch); `auto` runs TensorRT where
//! the family's measured verdict ([`VERDICTS`]) is `tensorrt` and a current engine exists, and the
//! `rust` executor otherwise, loudly: in the log, in the load's reason and in the gauge
//! `op_frame_engine_model_executor{model, executor, reason}`. A loaded model never changes executor;
//! a changed setting takes effect at the next load.

use std::fmt;
use std::sync::Arc;

use gpu_runtime::EvictingGovernor;

use super::accuracy::Served;
use super::families::Family;
use super::trt::detect::{DetectorTails, detector_lease};
use super::trt::engine_dir::CurrentEngine;
use super::trt::engine_json::EngineRecord;
use super::trt::faces::{FaceTails, face_lease};
use super::trt::trunk::{LeasedTails, RoleMaps, TrunkTails};
use super::wired::SessionPlan;

mod sessions;

pub use sessions::ExecutorSessions;

/// An executor of the networks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Executor {
    /// Our own kernels.
    Rust,
    /// A TensorRT engine for the trunk, our kernels for the tail.
    TensorRt,
}

impl Executor {
    /// `rust` or `tensorrt`, as the settings and the gauge name it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TensorRt => "tensorrt",
        }
    }
}

/// What the settings ask of a family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutorChoice {
    /// TensorRT where the verdict says so and an engine is current, else `rust`, loudly.
    #[default]
    Auto,
    /// Always the `rust` executor.
    Rust,
    /// Always TensorRT; a model with no current engine is refused.
    TensorRt,
}

impl ExecutorChoice {
    /// The choice a setting's value names: `auto`, `rust` or `tensorrt`.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "auto" => Some(Self::Auto),
            "rust" => Some(Self::Rust),
            "tensorrt" => Some(Self::TensorRt),
            _ => None,
        }
    }
}

/// The executor setting of every family: a default and the overrides by family.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExecutorChoices {
    /// `OP_FRAME_ENGINE_EXECUTOR`.
    pub default: ExecutorChoice,
    /// `OP_FRAME_ENGINE_EXECUTOR_FAMILIES`, each family at most once.
    pub families: Vec<(Family, ExecutorChoice)>,
}

impl ExecutorChoices {
    /// What `family` is asked to run on.
    #[must_use]
    pub fn of(&self, family: Family) -> ExecutorChoice {
        self.families
            .iter()
            .find(|(f, _)| *f == family)
            .map_or(self.default, |(_, c)| *c)
    }

    /// Whether some family may run on TensorRT: the library is then opened at start.
    #[must_use]
    pub fn may_use_tensorrt(&self) -> bool {
        Family::ALL
            .iter()
            .any(|f| self.of(*f) != ExecutorChoice::Rust)
    }

    /// The first family set to `tensorrt` by name: without the library the start is refused.
    #[must_use]
    pub fn requires_tensorrt(&self) -> Option<Family> {
        Family::ALL
            .iter()
            .copied()
            .find(|f| self.of(*f) == ExecutorChoice::TensorRt)
    }
}

/// The measured verdict of each family on the A6000 (plan 09 section 9.4): the executor `auto` takes
/// when an engine is current. Every family starts at `TensorRt` (owner, 10 Dec 2026: TensorRT is
/// expected to be at least as fast on every card); an entry becomes `Rust` only on a measured row
/// of window WT2 or a kernel lane, cited here beside it.
///
/// - `Ocr`: `TensorRt`, by plan 29. Release round RR5 found the family's engines refusing every
///   shape outside the build's warm set (one fixed profile per shape, while PaddleOCR's preprocess
///   asks for the shape each input makes), so `auto` served it on `rust` until its engines covered
///   those shapes. They now do: one range profile per network
///   ([`crate::models::trt::ocr::range`]), a session made per shape on first use
///   ([`crate::models::trt::range::RangeRows`]). The measured rows of plan 29 section 7 (latency
///   per shape class against `rust`, the ingest of S1) are owed by the GPU wave; a shape class
///   where `rust` wins gets its own range profile, not a return to `rust`.
pub const VERDICTS: [(Family, Executor); 7] = [
    (Family::Yolo, Executor::TensorRt),
    (Family::Pe, Executor::TensorRt),
    (Family::Clip, Executor::TensorRt),
    (Family::Plate, Executor::TensorRt),
    (Family::Faces, Executor::TensorRt),
    (Family::Ocr, Executor::TensorRt),
    (Family::Reid, Executor::TensorRt),
];

/// The verdict of `family`.
#[must_use]
pub fn verdict(family: Family) -> Executor {
    VERDICTS
        .iter()
        .find(|(f, _)| *f == family)
        .map_or(Executor::TensorRt, |(_, e)| *e)
}

/// The state of a model's engine for what it is asked to serve now, with the refusal's text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineState {
    /// A current engine exists.
    Current,
    /// No engine (or no TensorRT library to run one): why.
    Missing(String),
    /// An engine exists but may not run (stale or corrupt): why.
    Stale(String),
}

/// Why a model runs on the executor it runs on: the `reason` label of the gauge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reason {
    /// The executor the settings and the verdict pick.
    Chosen,
    /// `auto`, and the family's measured verdict is `rust`.
    VerdictRust,
    /// `auto`, and no engine exists.
    EngineMissing,
    /// `auto`, and the engine is stale or corrupt.
    EngineStale,
    /// A text tower: it has no TensorRT form, so every setting but `rust` runs it on `rust`.
    TextTower,
    /// A network whose task's head has no TensorRT form yet: the TensorRT executor's tail reads a
    /// box head, a pose head, an oriented-box head and a classification head, so a segmentation head
    /// is not read by it, and every setting but `rust` runs the network on `rust`.
    TaskHead,
    /// A model of the face landmarker: the TensorRT executor has no tail for it, so it has no TensorRT form
    /// and every setting but `rust` runs it on `rust`.
    LandmarkModel,
}

impl Reason {
    /// The label.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Chosen => "chosen",
            Self::VerdictRust => "verdict_rust",
            Self::EngineMissing => "engine_missing",
            Self::EngineStale => "engine_stale",
            Self::TextTower => "text_tower",
            Self::TaskHead => "task_head",
            Self::LandmarkModel => "landmark_model",
        }
    }
}

/// The executor a model loads on, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolution {
    /// The executor.
    pub executor: Executor,
    /// Why.
    pub reason: Reason,
    /// The engine's refusal, when `auto` fell back to `rust` for it.
    pub detail: Option<String>,
}

impl Resolution {
    /// The `rust` executor, chosen.
    #[must_use]
    pub fn rust_chosen() -> Self {
        Self {
            executor: Executor::Rust,
            reason: Reason::Chosen,
            detail: None,
        }
    }
}

/// A model set to `tensorrt` whose engine cannot run: the load is refused with the cause.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{model}: the {family} family runs on `tensorrt` but its engine cannot run: {cause}")]
pub struct ExecutorRefusal {
    /// The model.
    pub model: String,
    /// The family's name.
    pub family: &'static str,
    /// The engine's refusal.
    pub cause: String,
}

/// Which executor `model` of `family` loads on (the table of plan 09 section 4.4).
///
/// # Errors
///
/// [`ExecutorRefusal`] when the family is set to `tensorrt` and its engine is missing or stale.
pub fn resolve(
    family: Family,
    model: &str,
    choice: ExecutorChoice,
    verdict: Executor,
    engine: &EngineState,
) -> Result<Resolution, ExecutorRefusal> {
    let tensorrt = Resolution {
        executor: Executor::TensorRt,
        reason: Reason::Chosen,
        detail: None,
    };
    let fallback = |reason, why: &str| Resolution {
        executor: Executor::Rust,
        reason,
        detail: Some(why.to_owned()),
    };
    match (choice, verdict, engine) {
        (ExecutorChoice::Rust, _, _) => Ok(Resolution::rust_chosen()),
        (ExecutorChoice::Auto, Executor::Rust, _) => Ok(Resolution {
            executor: Executor::Rust,
            reason: Reason::VerdictRust,
            detail: None,
        }),
        (ExecutorChoice::TensorRt | ExecutorChoice::Auto, _, EngineState::Current) => Ok(tensorrt),
        (ExecutorChoice::TensorRt, _, EngineState::Missing(why) | EngineState::Stale(why)) => {
            Err(ExecutorRefusal {
                model: model.to_owned(),
                family: family.name(),
                cause: why.clone(),
            })
        }
        (ExecutorChoice::Auto, _, EngineState::Missing(why)) => {
            Ok(fallback(Reason::EngineMissing, why))
        }
        (ExecutorChoice::Auto, _, EngineState::Stale(why)) => {
            Ok(fallback(Reason::EngineStale, why))
        }
    }
}

impl fmt::Display for Resolution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.executor.name(), self.reason.name())?;
        if let Some(detail) = &self.detail {
            write!(f, ": {detail}")?;
        }
        Ok(())
    }
}

/// What a detector's load runs on, decided before its arena is leased.
#[derive(Debug, Clone)]
pub struct Placement {
    /// The executor and why.
    pub resolution: Resolution,
    /// The engine, when the executor is TensorRT.
    pub trt: Option<Arc<TrtPlacement>>,
    /// What it was placed on, for the accuracy series; `None` for sessions that do not say.
    pub served: Option<Served>,
}

impl Placement {
    /// The `rust` executor, chosen.
    #[must_use]
    pub fn rust() -> Self {
        Self {
            resolution: Resolution::rust_chosen(),
            trt: None,
            served: None,
        }
    }

    /// The bytes of the session's lease when it is TensorRT's (planned from `engine.json`);
    /// `None` for the `rust` executor, whose family plans its own.
    #[must_use]
    pub fn lease(&self) -> Option<u64> {
        self.trt.as_ref().map(|t| t.lease)
    }
}

/// The tails of a model placed on TensorRT, by family.
#[derive(Debug, Clone)]
pub enum PlacedTails {
    /// A YOLO network's: a box detector, a pose model, an oriented-box model or a classifier.
    Detector(Arc<DetectorTails>),
    /// SCRFD's or ArcFace's.
    Faces(Arc<FaceTails>),
}

impl TrunkTails for PlacedTails {
    fn hw(&self) -> &[(usize, usize)] {
        match self {
            Self::Detector(t) => t.hw(),
            Self::Faces(t) => t.hw(),
        }
    }

    fn roles(&self) -> &[RoleMaps] {
        match self {
            Self::Detector(t) => t.roles(),
            Self::Faces(t) => t.roles(),
        }
    }

    fn programs(&self) -> &[gpu_nn::net::Program] {
        match self {
            Self::Detector(t) => t.programs(),
            Self::Faces(t) => t.programs(),
        }
    }
}

impl PlacedTails {
    /// The device bytes of a session of `record`'s engine at batches up to `max_batch`, once the
    /// record is shown to be this family's.
    ///
    /// # Errors
    ///
    /// The text of the refusal.
    pub fn lease(
        &self,
        record: &EngineRecord,
        max_batch: usize,
        guard: bool,
    ) -> Result<u64, String> {
        match self {
            Self::Detector(t) => detector_lease(record, t, max_batch, guard),
            Self::Faces(t) => face_lease(record, t, max_batch, guard),
        }
    }
}

impl LeasedTails for PlacedTails {
    fn lease(&self, record: &EngineRecord, max_batch: usize, guard: bool) -> Result<u64, String> {
        Self::lease(self, record, max_batch, guard)
    }
}

/// A model placed on TensorRT: its current engine, its tails and its lease.
pub struct TrtPlacement {
    /// The engine that runs.
    pub engine: CurrentEngine,
    /// The tails of the shapes it serves.
    pub tails: PlacedTails,
    /// The bytes of the session: arena, input and guard flags.
    pub lease: u64,
    /// Whether the session flags an image whose outputs are not finite: an FP16 engine's guard.
    pub guard: bool,
    /// The card's ledger: TensorRT's weights are leased from it.
    pub governor: Arc<EvictingGovernor>,
}

impl fmt::Debug for TrtPlacement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrtPlacement")
            .field("engine", &self.engine.dir)
            .field("lease", &self.lease)
            .field("guard", &self.guard)
            .finish_non_exhaustive()
    }
}

/// The lease of a TensorRT session, planned from its engine's record.
pub struct FixedLease(pub u64);

impl SessionPlan for FixedLease {
    fn arena_bytes(&self, _max_batch: u32) -> Result<u64, String> {
        Ok(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn states() -> [EngineState; 3] {
        [
            EngineState::Current,
            EngineState::Missing("missing: engine.json: expected a folder, found none".into()),
            EngineState::Stale(
                "stale: card.name: expected NVIDIA GeForce RTX 3080 Ti, found NVIDIA RTX A6000"
                    .into(),
            ),
        ]
    }

    fn row(
        choice: ExecutorChoice,
        verdict: Executor,
        engine: &EngineState,
    ) -> Result<(Executor, Reason), String> {
        resolve(Family::Yolo, "det", choice, verdict, engine)
            .map(|r| (r.executor, r.reason))
            .map_err(|e| e.to_string())
    }

    /// Plan 29: the OCR engines hold one range profile per network, so `auto` serves the family on
    /// TensorRT again: every shape the preprocess makes (`det_size` for the warm photos, a region
    /// cut raised to its 56-pixel minimum and a sign photo; `plan_batches` from the narrowest to
    /// the widest line) lies in the range the engines are asked for.
    #[test]
    fn every_shape_the_ocr_preprocess_asks_for_lies_in_the_range_the_engines_are_built_for() {
        use crate::branches::ocr::REC_MAX_WIDTH;
        use crate::branches::ocr::lines::{det_size, plan_batches};
        use crate::engine::native::default_ocr_shapes;
        use crate::models::trt::ocr::range;
        use ppocr_rs::buckets::Shape;

        let (det, rec) = (range(true), range(false));
        for shape in default_ocr_shapes() {
            let served = match shape {
                Shape::Det { h, w } => det.contains((h, w)),
                Shape::Rec { w } => rec.contains((48, w)),
            };
            assert!(served, "{shape:?}");
        }
        for (h, w, side) in [
            (100, 200, 56),
            (214, 520, 736),
            (1, 4000, 56),
            (9000, 12, 736),
        ] {
            let (rh, rw) = det_size(h, w, side, "min", 1920).expect("a known limit");
            let asked = (rh as usize, rw as usize);
            assert!(det.contains(asked), "{asked:?} for a {w}x{h} input");
            assert!(Shape::det(asked.0, asked.1).is_ok(), "{asked:?}");
        }
        let ratios = [0.2, 1.0, 320.0 / 48.0, 9.1, 25.0, 42.6, 400.0];
        for batch in plan_batches(&ratios, 3, REC_MAX_WIDTH) {
            assert!(rec.contains((48, batch.width as usize)), "{batch:?}");
        }
        assert_eq!(verdict(Family::Ocr), Executor::TensorRt);
        let on = |choice, engine: &EngineState| {
            resolve(
                Family::Ocr,
                "paddleocr_det_trt_uint8",
                choice,
                verdict(Family::Ocr),
                engine,
            )
            .map(|r| (r.executor, r.reason))
            .map_err(|e| e.to_string())
        };
        let [current, _, stale] = states();
        assert_eq!(
            on(ExecutorChoice::Auto, &current),
            Ok((Executor::TensorRt, Reason::Chosen))
        );
        // an install whose OCR engines are of the old record (schema 1, fixed profiles) is not
        // current: `auto` runs the family on `rust`, loudly
        assert_eq!(
            on(ExecutorChoice::Auto, &stale),
            Ok((Executor::Rust, Reason::EngineStale))
        );
    }

    #[test]
    fn every_row_of_the_table_of_section_4_4() {
        let [current, missing, stale] = states();
        let (trt, rust) = (Executor::TensorRt, Executor::Rust);
        // `tensorrt`: the engine, or a refusal naming its cause
        assert_eq!(
            row(ExecutorChoice::TensorRt, trt, &current),
            Ok((trt, Reason::Chosen))
        );
        for (state, words) in [(&missing, "found none"), (&stale, "card.name")] {
            let why = row(ExecutorChoice::TensorRt, trt, state).expect_err("refused");
            assert!(why.contains("det") && why.contains("yolo"), "{why}");
            assert!(why.contains(words), "{why}");
        }
        // `auto` with the verdict `tensorrt`: the engine, else `rust` with the reason
        assert_eq!(
            row(ExecutorChoice::Auto, trt, &current),
            Ok((trt, Reason::Chosen))
        );
        assert_eq!(
            row(ExecutorChoice::Auto, trt, &missing),
            Ok((rust, Reason::EngineMissing))
        );
        assert_eq!(
            row(ExecutorChoice::Auto, trt, &stale),
            Ok((rust, Reason::EngineStale))
        );
        // `auto` with the verdict `rust`, and `rust`: always `rust`
        for state in states() {
            assert_eq!(
                row(ExecutorChoice::Auto, rust, &state),
                Ok((rust, Reason::VerdictRust))
            );
            for verdict in [trt, rust] {
                assert_eq!(
                    row(ExecutorChoice::Rust, verdict, &state),
                    Ok((rust, Reason::Chosen))
                );
            }
        }
    }

    #[test]
    fn a_fallback_carries_the_engines_refusal() {
        let [_, missing, _] = states();
        let r = resolve(
            Family::Yolo,
            "det",
            ExecutorChoice::Auto,
            Executor::TensorRt,
            &missing,
        )
        .expect("falls back");
        assert_eq!(
            r.to_string(),
            "rust (engine_missing): missing: engine.json: expected a folder, found none"
        );
    }

    #[test]
    fn every_family_starts_at_tensorrt_and_a_family_override_wins() {
        assert_eq!(VERDICTS.len(), Family::ALL.len());
        for family in Family::ALL {
            assert_eq!(verdict(family), Executor::TensorRt, "{family:?}");
        }
        let choices = ExecutorChoices {
            default: ExecutorChoice::Rust,
            families: vec![(Family::Yolo, ExecutorChoice::TensorRt)],
        };
        assert_eq!(choices.of(Family::Yolo), ExecutorChoice::TensorRt);
        assert_eq!(choices.of(Family::Faces), ExecutorChoice::Rust);
        assert!(choices.may_use_tensorrt());
        assert_eq!(choices.requires_tensorrt(), Some(Family::Yolo));
        let all_rust = ExecutorChoices {
            default: ExecutorChoice::Rust,
            families: Vec::new(),
        };
        assert!(!all_rust.may_use_tensorrt());
        assert!(ExecutorChoices::default().may_use_tensorrt());
        assert_eq!(ExecutorChoices::default().requires_tensorrt(), None);
    }
}
