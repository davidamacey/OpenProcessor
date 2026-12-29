//! `Plates`: the product's settings for it, what a call asks, and the engine's answer in the call's own
//! names. A plate is read by the line reader alone, as the contract's one text and one score ask; the
//! product's default reads each plate with the page reader too and keeps what both agree on.

use std::collections::{BTreeSet, HashMap};

use op_vision_proto::reason::Reason;
use op_vision_proto::v1beta1::{self as pb, Task};
use serde::Deserialize;
use serde_json::{Value, json};

use super::answer::{clamped, origin};
use super::map::{branch_outcome, plates};
use super::plan::VisionError;
use super::spaces::{Defaults, SpacesError};
use super::tasks::{Miss, is_a_box};
use crate::branches::plates::{MOST, PlatesAnswer};
use crate::wire::branch_status::BranchState;
use crate::wire::contract::contract;
use crate::wire::plan::{
    LineReaderSpec, PlateRules, PlateSearch, PlatesSpec, RegionDetectorSpec, parse_plan,
};

/// The settings of a plate search where a call asks for nothing else: all of them, since a call says
/// only where to look.
#[derive(Debug)]
pub(super) struct PlateDefaults {
    pub(super) detector: RegionDetectorSpec,
    pub(super) reader: LineReaderSpec,
    pub(super) rules: PlateRules,
}

/// `defaults.plates` of `contracts/json/vision_spaces.json`.
#[derive(Deserialize)]
struct Shipped {
    detector: Value,
    line_reader: Value,
    #[serde(flatten)]
    rules: PlateRules,
}

impl PlateDefaults {
    /// The product's settings, its two models read by the plan's own parser.
    ///
    /// # Errors
    ///
    /// Settings the file does not hold, or that the parser refuses: a defect of the build.
    pub(super) fn of(defaults: &Defaults) -> Result<Self, VisionError> {
        let missing = |why: &str| SpacesError::File(format!("no plates defaults: {why}"));
        let spec = |name: &str| defaults.specs.get(name).cloned().unwrap_or_default();
        let shipped: Shipped =
            serde_json::from_value(spec("plates")).map_err(|e| missing(&e.to_string()))?;
        let mut page = spec("text");
        page["line_reader"] = shipped.line_reader;
        let text = json!({
            "version": contract().model.protocol_version,
            "branches": ["region", "ocr"],
            "region_detector": shipped.detector,
            "ocr": page,
        });
        let plan = parse_plan(text.to_string().as_bytes(), true, false)?;
        let reader = plan.ocr.and_then(|page| page.line_reader);
        Ok(Self {
            detector: plan.region_detector.ok_or_else(|| missing("detector"))?,
            reader: reader.ok_or_else(|| missing("line_reader"))?,
            rules: shipped.rules,
        })
    }

    /// The models of a plate search: the detector, then the reader.
    pub(super) fn models(&self) -> [&str; 2] {
        [&self.detector.model, &self.reader.model]
    }
}

/// Where a call looks for plates.
#[derive(Debug, Clone)]
enum Inside {
    WholeImage,
    /// The call's own boxes, how many.
    Own(usize),
    /// The rows of `detect` of these classes.
    Rows(BTreeSet<String>),
    /// Rows that were answered before the picture is run: the place of each in the answer, and whether
    /// there were more.
    Answered(Vec<usize>, bool),
}

/// A box as the plan states it.
fn corners(area: &pb::Box) -> [f64; 4] {
    let area = clamped(area);
    [area.x1, area.y1, area.x2, area.y2].map(f64::from)
}

/// The plates of the picture.
#[derive(Debug, Clone)]
pub(super) struct PlateTask {
    pub(super) spec: PlatesSpec,
    inside: Inside,
    /// The detector, then the reader.
    pub(super) models: Vec<pb::ModelRef>,
}

impl PlateTask {
    /// What `asked` looks for under `defaults`. `classes` are the detector's numbers of its vehicle
    /// classes, `if_detected` those the condition of the task waits for.
    pub(super) fn new(
        defaults: &PlateDefaults,
        asked: pb::PlatesSpec,
        classes: BTreeSet<u32>,
        if_detected: Option<BTreeSet<u32>>,
        models: Vec<pb::ModelRef>,
    ) -> Self {
        let (inside, search) = if !asked.vehicle_boxes.is_empty() {
            let boxes: Vec<_> = asked.vehicle_boxes.iter().map(corners).collect();
            (Inside::Own(boxes.len()), PlateSearch::Boxes(boxes))
        } else if !asked.vehicle_classes.is_empty() {
            let names = asked.vehicle_classes.into_iter().collect();
            (Inside::Rows(names), PlateSearch::Detected(classes))
        } else {
            (Inside::WholeImage, PlateSearch::WholeFrame)
        };
        Self {
            spec: PlatesSpec {
                detector: defaults.detector.clone(),
                reader: defaults.reader.clone(),
                inside: search,
                if_detected,
                rules: defaults.rules.clone(),
            },
            inside,
            models,
        }
    }

    /// Whether the task feeds from the rows of `detect`.
    pub(super) fn on_rows(&self) -> bool {
        matches!(self.inside, Inside::Rows(_))
    }

    /// Looks for the plates of named classes in `rows`, the best first: what a frame of a video is
    /// answered with, whose picture runs no detector of its own.
    pub(super) fn look_in(&mut self, rows: &[pb::TrackedDetection]) {
        let Inside::Rows(names) = &self.inside else {
            return;
        };
        let matched = rows.iter().enumerate().filter_map(|(at, row)| {
            let row = row.detection.as_ref()?;
            let area = row.r#box.as_ref()?;
            names.contains(&row.class_name).then(|| (at, corners(area)))
        });
        let (mut places, mut boxes): (Vec<_>, Vec<_>) = matched.unzip();
        let truncated = places.len() > MOST;
        places.truncate(MOST);
        boxes.truncate(MOST);
        self.spec.inside = PlateSearch::Boxes(boxes);
        self.inside = Inside::Answered(places, truncated);
    }

    /// The result of the task: `found` is the engine's answer, `detect` the answered detections and
    /// the engine's row of each.
    ///
    /// # Errors
    ///
    /// Why there is none.
    pub(super) fn result(
        self,
        found: Option<&PlatesAnswer>,
        detect: Option<&Result<(pb::DetectResult, Vec<usize>), Miss>>,
    ) -> Result<pb::PlatesResult, Miss> {
        let found = found.ok_or(Miss::Failed(Reason::EngineFault, None))?;
        if let Some(reason) = branch_outcome(&found.state) {
            return Err(Miss::Failed(reason, None));
        }
        if found.state == BranchState::NotRun {
            return Err(Miss::Skipped);
        }
        let (rows, models) = (&found.rows, self.models);
        Ok(match self.inside {
            Inside::WholeImage => plates(rows, models, false, |_| None),
            Inside::Own(count) => plates(rows, models, false, |at| {
                (at < count).then(|| origin(Task::Unspecified, at))
            }),
            Inside::Answered(places, truncated) => plates(rows, models, truncated, |at| {
                places.get(at).map(|at| origin(Task::Detect, *at))
            }),
            Inside::Rows(names) => {
                let Some(Ok((answered, engine_rows))) = detect else {
                    return Err(Miss::DEPENDENCY);
                };
                let matched = answered.detections.iter();
                let matched = matched.filter(|d| names.contains(&d.class_name)).count();
                let places: HashMap<usize, usize> = engine_rows
                    .iter()
                    .enumerate()
                    .map(|(at, row)| (*row, at))
                    .collect();
                plates(rows, models, matched > MOST, |row| {
                    places.get(&row).map(|at| origin(Task::Detect, *at))
                })
            }
        })
    }
}

/// The rules between the fields of a plates spec: classes name rows of a `detect` in the same call,
/// boxes are boxes. The field that breaks one, within the spec.
pub(super) fn broken_field(
    asked: &pb::PlatesSpec,
    alone: bool,
    detect: bool,
) -> Option<&'static str> {
    let by_class = asked.vehicle_boxes.is_empty() && !asked.vehicle_classes.is_empty();
    if alone && !asked.vehicle_classes.is_empty() || by_class && !detect {
        return Some("vehicle_classes");
    }
    (!asked.vehicle_boxes.iter().all(is_a_box)).then_some("vehicle_boxes")
}
