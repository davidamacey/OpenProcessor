//! From the tasks of a call to the plan the engine runs. The settings of a task are those the product
//! sends (`contracts/json/vision_spaces.json`), read once at the start by the plan's own parser; a
//! call changes only what it asked for.

use std::collections::BTreeSet;

use op_vision_proto::v1beta1::BoxFilter;

use super::map::Floors;
use super::plates::PlateDefaults;
use super::spaces::{ImageSpace, SpacesError, Square, defaults};
use crate::settings::{Env, SettingsError};
use crate::wire::contract::contract;
use crate::wire::plan::{
    CropClassifySpec, CropEmbedSpec, Crops, DetectorSpec, EmbedSpec, EnginePlan, ExpressionSpec,
    FaceSpec, OcrSpec, PlanError, PlatesSpec, PoseSpec, SuppressionSpec, parse_plan,
};

/// The variables the product names its default detector, pose model and text readers by.
const DETECTOR_MODEL: &str = "YOLO_MODEL";
const POSE_MODEL: &str = "OP_POSE_MODEL";
const TEXT_DETECTOR_MODEL: &str = "OCR_DET_MODEL";
const TEXT_READER_MODEL: &str = "OCR_REC_MODEL";

/// Why the engine does not start its task layer.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum VisionError {
    /// The spaces, or the embedded file they are read from.
    #[error(transparent)]
    Spaces(#[from] SpacesError),
    /// A default the plan parser refuses: a defect of the build.
    #[error("contracts/json/vision_spaces.json, defaults: {0}")]
    Defaults(#[from] PlanError),
    /// A setting the engine cannot read.
    #[error(transparent)]
    Setting(#[from] SettingsError),
    /// The tokenizer of the text towers, and why: a defect of the build.
    #[error("the tokenizer of the text towers does not load: {0}")]
    Words(String),
}

/// Each task's settings where a call asks for nothing else.
#[derive(Debug)]
pub(super) struct Templates {
    pub(super) detector: DetectorSpec,
    pub(super) pose: PoseSpec,
    pub(super) classify: CropClassifySpec,
    pub(super) faces: FaceSpec,
    pub(super) expressions: ExpressionSpec,
    pub(super) ocr: OcrSpec,
    /// The scores under which the product answers no line of text.
    pub(super) text_floors: Floors,
    pub(super) plates: PlateDefaults,
    crop_batch: u32,
}

impl Templates {
    /// The product's settings, with the models this deployment names.
    pub(super) fn from_settings(
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<Self, VisionError> {
        let defaults = defaults()?;
        let spec = |name: &str| defaults.specs.get(name);
        let text = serde_json::json!({
            "version": contract().model.protocol_version,
            "branches": ["detect", "pose", "classify_crops", "faces", "expressions", "ocr"],
            "detector": spec("detector"),
            "pose": spec("pose"),
            "crop_classify": spec("classify"),
            "faces": spec("faces"),
            "expressions": spec("expressions"),
            "ocr": spec("text"),
        });
        let plan = parse_plan(text.to_string().as_bytes(), false, false)?;
        let missing = |name| SpacesError::File(format!("no {name} defaults"));
        let env = Env(lookup);
        let mut detector = plan.detector.ok_or_else(|| missing("detector"))?;
        let mut pose = plan.pose.ok_or_else(|| missing("pose"))?;
        if let Some(model) = env.raw(DETECTOR_MODEL) {
            detector.model = model;
        }
        if let Some(model) = env.raw(POSE_MODEL) {
            pose.model = model;
        }
        let mut ocr = plan.ocr.ok_or_else(|| missing("text"))?;
        if let Some(model) = env.raw(TEXT_DETECTOR_MODEL) {
            ocr.detector = model;
        }
        if let Some(model) = env.raw(TEXT_READER_MODEL) {
            ocr.recogniser = model;
        }
        Ok(Self {
            detector,
            pose,
            classify: plan.crop_classify.ok_or_else(|| missing("classify"))?,
            faces: plan.faces.ok_or_else(|| missing("faces"))?,
            expressions: plan.expressions.ok_or_else(|| missing("expressions"))?,
            ocr,
            text_floors: defaults.text_floors,
            plates: PlateDefaults::of(defaults)?,
            crop_batch: defaults.crop_batch,
        })
    }

    /// The whole picture into `space`, cut as `frame` says.
    pub(super) fn embed(space: &ImageSpace, frame: &Square) -> EmbedSpec {
        EmbedSpec {
            model: space.image_model.clone(),
            size: frame.input_size,
            frame_recipe: frame.recipe.clone(),
        }
    }

    /// Boxes into `space`, cut as `crop` says.
    pub(super) fn crop_embed(&self, space: &ImageSpace, crop: &Square) -> CropEmbedSpec {
        CropEmbedSpec {
            model: space.image_model.clone(),
            size: crop.input_size,
            batch: self.crop_batch,
            crop_recipe: crop.recipe.clone(),
            fill: crop.fill,
        }
    }
}

/// The most rows the engine keeps of one detector in one picture.
pub(super) fn most_rows() -> u32 {
    u32::try_from(contract().plan.suppression_max_det).unwrap_or(u32::MAX)
}

/// What a detector's call asks of the suppression: `base` with the fields `filter` sets. The row
/// limit is left out when classes are filtered too: the engine cuts before the class is looked at, so
/// rows of other classes would take the places. The answer is cut instead.
pub(super) fn suppression(
    base: Option<SuppressionSpec>,
    filter: Option<&BoxFilter>,
) -> Option<SuppressionSpec> {
    let mut spec = base.unwrap_or_default();
    if let Some(filter) = filter {
        spec.conf = filter.score_min.map(f64::from).or(spec.conf);
        spec.iou = filter.iou.map(f64::from).or(spec.iou);
        spec.agnostic = filter.class_agnostic.or(spec.agnostic);
        if filter.class_names.is_empty() {
            spec.max_det = filter
                .max_results
                .and_then(|n| u32::try_from(n).ok())
                .map(|n| n.min(most_rows()))
                .or(spec.max_det);
        }
    }
    (!spec.is_empty()).then_some(spec)
}

/// The faces of a call.
#[derive(Debug, Clone)]
pub(super) struct FaceWork {
    pub(super) spec: FaceSpec,
    /// Whether the recogniser runs too.
    pub(super) identity: bool,
    pub(super) expressions: Option<ExpressionSpec>,
    /// Run only when the detector finds one of these class numbers; `None` always runs.
    pub(super) if_detected: Option<Vec<u32>>,
}

/// The text of a call.
#[derive(Debug, Clone)]
pub(super) struct OcrWork {
    pub(super) spec: OcrSpec,
    /// Run only when the detector finds one of these class numbers; `None` always runs.
    pub(super) if_detected: Option<Vec<u32>>,
}

/// The settings of the tasks a call runs, one plan for all of them.
#[derive(Debug, Default)]
pub(super) struct Work {
    pub(super) detect: Option<DetectorSpec>,
    pub(super) pose: Option<PoseSpec>,
    pub(super) classify: Option<CropClassifySpec>,
    pub(super) faces: Option<FaceWork>,
    pub(super) text: Option<OcrWork>,
    pub(super) plates: Option<PlatesSpec>,
    pub(super) embed_image: Option<EmbedSpec>,
    pub(super) embed_boxes: Option<CropEmbedSpec>,
    /// The class numbers of the detector that get a vector; `None` is every box.
    pub(super) embed_classes: Option<BTreeSet<u32>>,
}

impl Work {
    /// The plan, or `None` when nothing is left to run.
    pub(super) fn plan(self) -> Option<EnginePlan> {
        let faces = self.faces.as_ref();
        let runs = |branch: &str| match branch {
            "detect" => self.detect.is_some(),
            "pose" => self.pose.is_some(),
            "embed_frame" => self.embed_image.is_some(),
            "embed_crops" => self.embed_boxes.is_some(),
            "classify_crops" => self.classify.is_some(),
            "faces" => faces.is_some(),
            "face_embed" => faces.is_some_and(|f| f.identity),
            "expressions" => faces.is_some_and(|f| f.expressions.is_some()),
            "ocr" => self.text.is_some(),
            _ => false,
        };
        let c = contract();
        let branches: Vec<String> = c.branches.iter().filter(|b| runs(b)).cloned().collect();
        if branches.is_empty() && self.plates.is_none() {
            return None;
        }
        let embed_classes = self
            .embed_classes
            .filter(|_| self.detect.is_some() && self.embed_boxes.is_some());
        let (faces, expressions, faces_when) = match self.faces {
            Some(f) => (Some(f.spec), f.expressions, f.if_detected),
            None => (None, None, None),
        };
        let (ocr, text_when) = match self.text {
            Some(t) => (Some(t.spec), t.if_detected),
            None => (None, None),
        };
        let conditions = [("faces", faces_when), ("ocr", text_when)];
        Some(EnginePlan {
            version: u32::try_from(c.model.protocol_version).unwrap_or(1),
            branches,
            crops: Crops::None,
            detector: self.detect,
            embed: self.embed_image,
            crop_embed: self.embed_boxes,
            embed_classes,
            if_detected: conditions
                .into_iter()
                .filter_map(|(branch, classes)| Some((branch.to_owned(), classes?)))
                .collect(),
            faces,
            expressions,
            ocr,
            derivatives: Vec::new(),
            more_detectors: Vec::new(),
            region_detector: None,
            pose: self.pose,
            obb: None,
            crop_classify: self.classify,
            plates: self.plates,
            square: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::plan::PlateSearch;

    fn templates() -> Templates {
        Templates::from_settings(&|_| None).expect("the embedded file")
    }

    fn every_task() -> Work {
        let t = templates();
        let spaces = super::super::spaces::Spaces::from_settings(&|_| None).expect("the file");
        let frame = &spaces.image()[0];
        let crop = &spaces.image()[1];
        Work {
            detect: Some(t.detector.clone()),
            pose: Some(t.pose.clone()),
            classify: Some(t.classify.clone()),
            faces: Some(FaceWork {
                spec: t.faces.clone(),
                identity: true,
                expressions: Some(t.expressions.clone()),
                if_detected: Some(vec![0, 7]),
            }),
            text: Some(OcrWork {
                spec: t.ocr.clone(),
                if_detected: Some(vec![2]),
            }),
            plates: None,
            embed_image: Some(Templates::embed(
                frame,
                frame.frame.as_ref().expect("a frame"),
            )),
            embed_boxes: Some(t.crop_embed(crop, crop.crop.as_ref().expect("a crop"))),
            embed_classes: Some(BTreeSet::from([0])),
        }
    }

    /// What the plan parser makes of the plan's own text.
    fn read_back(plan: &EnginePlan, has_boxes: bool) -> Result<EnginePlan, PlanError> {
        let text = serde_json::to_vec(plan).expect("a plan is JSON");
        parse_plan(&text, has_boxes, false)
    }

    #[test]
    fn a_plan_of_every_task_is_one_the_parser_accepts() {
        let plan = every_task().plan().expect("work");
        assert_eq!(read_back(&plan, false).expect("a valid plan"), plan);
        assert_eq!(plan.branches.len(), 9);
        assert_eq!(plan.if_detected["faces"], [0, 7]);
        assert_eq!(plan.if_detected["ocr"], [2]);
        assert!(Work::default().plan().is_none());
    }

    #[test]
    fn a_plan_of_any_one_task_is_one_the_parser_accepts() {
        type Take = fn(&mut Work, Work);
        let alone: [(Take, bool); 7] = [
            (|w, all| w.detect = all.detect, false),
            (|w, all| w.pose = all.pose, false),
            (|w, all| w.classify = all.classify, true),
            (|w, all| w.embed_image = all.embed_image, false),
            (|w, all| w.embed_boxes = all.embed_boxes, true),
            (
                |w, all| {
                    w.text = all.text.map(|t| OcrWork {
                        if_detected: None,
                        ..t
                    });
                },
                false,
            ),
            (
                |w, all| {
                    w.faces = all.faces.map(|f| FaceWork {
                        if_detected: None,
                        ..f
                    });
                },
                false,
            ),
        ];
        for (take, has_boxes) in alone {
            let mut work = Work {
                // a class list is dropped with the detector it belongs to
                embed_classes: Some(BTreeSet::from([0])),
                ..Work::default()
            };
            take(&mut work, every_task());
            let plan = work.plan().expect("work");
            assert_eq!(read_back(&plan, has_boxes).expect("a valid plan"), plan);
        }
    }

    /// The plan's text never holds them: they are the task layer's own.
    #[test]
    fn plates_alone_are_a_plan_of_no_branch() {
        let t = templates();
        let plates = PlatesSpec {
            detector: t.plates.detector.clone(),
            reader: t.plates.reader.clone(),
            inside: PlateSearch::WholeFrame,
            if_detected: None,
            rules: t.plates.rules,
        };
        let work = Work {
            plates: Some(plates.clone()),
            ..Work::default()
        };
        let plan = work.plan().expect("work");
        assert_eq!((plan.branches.len(), &plan.plates), (0, &Some(plates)));
        let text = serde_json::to_string(&plan).expect("a plan is JSON");
        assert!(!text.contains("plate"), "{text}");
    }

    #[test]
    fn a_deployment_names_its_own_models() {
        let set = Templates::from_settings(&|name| match name {
            "YOLO_MODEL" => Some("mine".to_owned()),
            "OP_POSE_MODEL" => Some(" my_pose ".to_owned()),
            "OCR_DET_MODEL" => Some("my_lines".to_owned()),
            "OCR_REC_MODEL" => Some("my_reader".to_owned()),
            _ => None,
        })
        .expect("settings");
        assert_eq!(
            (&*set.detector.model, &*set.pose.model),
            ("mine", "my_pose")
        );
        assert_eq!(
            (&*set.ocr.detector, &*set.ocr.recogniser),
            ("my_lines", "my_reader")
        );
        let shipped = templates();
        assert_eq!(shipped.ocr.detector, "paddleocr_det_trt_uint8");
        assert_eq!(shipped.ocr.recogniser, "paddleocr_rec_trt_uint8");
        assert_eq!(templates().detector.model, "yolo26_small_trt");
        assert_eq!(templates().pose.model, "yolo26_small_pose");
    }

    #[test]
    fn a_filter_replaces_only_what_it_sets() {
        let base = templates().pose.suppression;
        assert_eq!(base.and_then(|s| s.conf), Some(0.25));
        assert_eq!(suppression(base, None), base);
        assert_eq!(suppression(None, Some(&BoxFilter::default())), None);
        let asked = BoxFilter {
            iou: Some(0.5),
            max_results: Some(1000),
            class_agnostic: Some(true),
            ..BoxFilter::default()
        };
        let got = suppression(base, Some(&asked)).expect("something is asked");
        assert_eq!((got.conf, got.iou), (Some(0.25), Some(0.5)));
        assert_eq!((got.agnostic, got.max_det), (Some(true), Some(300)));
    }

    #[test]
    fn a_row_limit_beside_a_class_filter_is_not_the_engines() {
        let asked = BoxFilter {
            max_results: Some(3),
            class_names: vec!["cat".to_owned()],
            ..BoxFilter::default()
        };
        assert_eq!(suppression(None, Some(&asked)), None);
        let every_class = BoxFilter {
            class_names: Vec::new(),
            ..asked
        };
        let got = suppression(None, Some(&every_class)).expect("a limit");
        assert_eq!(got.max_det, Some(3));
    }
}
