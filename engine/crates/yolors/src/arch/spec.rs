//! The architecture of a model, from its manifest: family, scale, task, classes, `reg_max`,
//! `end2end`, the strides and the list of layers with every module's attributes.
//!
//! The source is the manifest's `spec`, the graph the P2.1 converter read from the live
//! Ultralytics modules ([`super::live`]): the pickled attributes define the graph, not the yaml
//! (montgomery's bring-up rule). The family's built-in template is only a check. Ultralytics'
//! models are defined by a `yaml` (rows of `[from, repeats, module, args]` plus a depth, width
//! and channel cap per scale) that `parse_model` of `nn/tasks.py` turns into modules; this crate
//! keeps that yaml per family (`templates/yolo26.json`), resolves it for the manifest's scale and
//! class count the way `parse_model` does (`make_divisible(min(c, max) * width, 8)`, repeats
//! scaled by depth and rounded half to even, `c3k` forced on for `m`, `l` and `x`) and requires
//! the live graph to be the same: any difference is a typed refusal
//! ([`SpecError::Disagrees`]), as is a module the template or the manifest names that is not in
//! [`Module`] ([`SpecError::UnknownModule`]). The manifest's tensor table is held to the result
//! by [`crate::weights::check_manifest`] (the converter rule of diana, "fail closed on a shape").

use gpu_nn::shape::{AngleForm, KeypointForm, Suppress};
use serde::Deserialize;

use super::live;
use crate::SpecError;
use crate::manifest::Manifest;

/// The tasks of the Ultralytics models. The manifest names one; a task whose head is not built
/// is refused by [`crate::heads::check_task`], never served as another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Task {
    /// Boxes and classes.
    Detect,
    /// Boxes, classes and instance masks.
    Segment,
    /// Boxes, classes and keypoints.
    Pose,
    /// One class per image.
    Classify,
    /// Oriented boxes.
    Obb,
}

impl Task {
    /// The manifest's name of the task.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Detect => "detect",
            Self::Segment => "segment",
            Self::Pose => "pose",
            Self::Classify => "classify",
            Self::Obb => "obb",
        }
    }

    /// The task called `name`.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownTask`] for any other string.
    pub fn parse(name: &str) -> Result<Self, SpecError> {
        [
            Self::Detect,
            Self::Segment,
            Self::Pose,
            Self::Classify,
            Self::Obb,
        ]
        .into_iter()
        .find(|t| t.name() == name)
        .ok_or_else(|| SpecError::UnknownTask(name.to_owned()))
    }
}

/// The form of a detection head's class branch (`cv3`): YOLO11 and YOLO26 build a depthwise tower, the
/// families of `legacy = True` in `parse_model` (`YOLOv3`, v5, v8, v9) two 3x3 convolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ClassTower {
    /// `Sequential(Sequential(DWConv, Conv 1x1), Sequential(DWConv, Conv 1x1), Conv2d 1x1)`.
    #[default]
    Depthwise,
    /// `Sequential(Conv 3x3, Conv 3x3, Conv2d 1x1)`, the form of the box branch.
    Plain,
}

/// A module of the YOLO yaml, with the attributes the build needs after `parse_model`.
#[derive(Debug, Clone, PartialEq)]
pub enum Module {
    /// `Conv`: convolution, folded batch norm, `SiLU`.
    Conv {
        /// Output channels.
        c_out: usize,
        /// Kernel side.
        k: usize,
        /// Stride.
        s: usize,
    },
    /// `C2f` of `YOLOv8`: a 1x1 convolution to `2 * hidden` channels, `n` bottlenecks (two 3x3 convolutions,
    /// hidden ratio 1) each reading the one before and a 1x1 convolution over everything.
    C2f {
        /// Output channels.
        c_out: usize,
        /// Inner blocks.
        n: usize,
        /// Hidden channels, `int(c_out * 0.5)`.
        hidden: usize,
        /// The bottlenecks add their input (the yaml's `shortcut`).
        shortcut: bool,
    },
    /// `C2` of the `YOLOv8` P6 yaml's neck: a 1x1 convolution to `2 * hidden` channels split in two halves, `n`
    /// bottlenecks (two 3x3 convolutions, hidden ratio 1) in a row over the first, and a 1x1 convolution over the
    /// result and the second half (`cv2(cat(m(a), b))`).
    C2 {
        /// Output channels.
        c_out: usize,
        /// Inner blocks.
        n: usize,
        /// Hidden channels, `int(c_out * 0.5)`.
        hidden: usize,
        /// The bottlenecks add their input (the yaml's `shortcut`).
        shortcut: bool,
    },
    /// `C3` of `YOLOv5`: two 1x1 convolutions to `hidden` channels, `n` bottlenecks (a 1x1 and a 3x3 convolution,
    /// hidden ratio 1) over one of them, and a 1x1 convolution over the concatenation of the two.
    C3 {
        /// Output channels.
        c_out: usize,
        /// Inner blocks.
        n: usize,
        /// Hidden channels, `int(c_out * 0.5)`.
        hidden: usize,
        /// The bottlenecks add their input (the yaml's `shortcut`).
        shortcut: bool,
    },
    /// `C3k2`: a C2f whose inner blocks are bottlenecks, `C3k`s or bottleneck plus attention.
    C3k2 {
        /// Output channels.
        c_out: usize,
        /// Inner blocks.
        n: usize,
        /// Inner `C3k` blocks (never together with `attn`).
        c3k: bool,
        /// Hidden channels, `int(c_out * e)` of the module.
        hidden: usize,
        /// Bottleneck plus `PSABlock` inner blocks.
        attn: bool,
    },
    /// `SPPF`: three chained 5x5 max pools.
    Sppf {
        /// Output channels.
        c_out: usize,
        /// Pool side.
        k: usize,
        /// Pool count.
        n: usize,
        /// The input is added to the output (the module's `add`: shortcut and equal channels).
        add: bool,
        /// `cv1` has the `SiLU` activation: a row of the yaml with at most two arguments is a
        /// legacy one (YOLO11's), which `parse_model` of 8.4.220 gives the default activation;
        /// YOLO26's `SPPF` row spells four and keeps `cv1` linear.
        silu: bool,
    },
    /// `C2PSA`: position-sensitive attention blocks on half the channels.
    C2psa {
        /// Output channels (equal to the input's).
        c_out: usize,
        /// Attention blocks.
        n: usize,
    },
    /// Nearest upsample.
    Upsample {
        /// The factor, 2.
        factor: usize,
    },
    /// Concatenation along channels.
    Concat,
    /// The detection head over the listed layers.
    Detect,
    /// The anchor-based detection head of the original `YOLOv5` over the listed layers, `na` anchors per level.
    DetectAnchors {
        /// Anchors per pixel of every level.
        na: usize,
    },
    /// The oriented-box head over the listed layers (`OBB` of YOLO11, `OBB26` of YOLO26).
    Obb {
        /// What its angle branch outputs.
        angle: AngleForm,
    },
    /// The segmentation head over the listed layers (`Segment` of YOLO11 with `Proto`, `Segment26` of
    /// YOLO26 with `Proto26`).
    Segment {
        /// Mask coefficients per detection and prototype channels.
        nm: usize,
        /// The prototype head's hidden width, `make_divisible(min(256, max) * width, 8)`.
        npr: usize,
        /// `Proto26` (YOLO26: P4 and P5 added to P3 first) instead of `Proto`.
        proto26: bool,
    },
    /// The pose head over the listed layers (`Pose` of YOLO11, `Pose26` of YOLO26).
    Pose {
        /// Keypoints per detection and values per keypoint (2, or 3 with the visibility).
        kpt: [usize; 2],
        /// How the raw keypoint values become pixels.
        form: KeypointForm,
    },
    /// The classification head: a 1x1 `Conv` to [`CLASSIFY_HIDDEN`] channels, the mean over the
    /// map, a linear layer and a softmax.
    Classify,
}

/// The width of the classification head's convolution (`c_ = 1280` in `Classify.__init__`, the
/// size of EfficientNet-B0's last layer).
pub const CLASSIFY_HIDDEN: usize = 1280;

impl Module {
    /// Whether the module is a head: the last layer, which turns feature maps into the answer.
    #[must_use]
    pub const fn is_head(&self) -> bool {
        self.reads_levels() || matches!(self, Self::Classify)
    }

    /// The task a head module serves; `None` for a module that is no head.
    #[must_use]
    pub const fn task(&self) -> Option<Task> {
        match self {
            Self::Detect | Self::DetectAnchors { .. } => Some(Task::Detect),
            Self::Obb { .. } => Some(Task::Obb),
            Self::Segment { .. } => Some(Task::Segment),
            Self::Pose { .. } => Some(Task::Pose),
            Self::Classify => Some(Task::Classify),
            _ => None,
        }
    }

    /// Whether the module is a head over the three feature levels (every task but classification).
    #[must_use]
    pub const fn reads_levels(&self) -> bool {
        matches!(
            self,
            Self::Detect
                | Self::DetectAnchors { .. }
                | Self::Obb { .. }
                | Self::Segment { .. }
                | Self::Pose { .. }
        )
    }
}

/// One layer: its inputs (absolute layer indices, `-1` resolved) and its module.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// Absolute indices of the input layers; the network input is `usize::MAX`.
    pub from: Vec<usize>,
    /// The module.
    pub module: Module,
    /// Output channels after `parse_model`'s width rule (the head's: the class count).
    pub c_out: usize,
}

/// The detector families this crate builds, each with the text of its template. The list of
/// [`ARCHITECTURES`] is this table's names, so the families the crate serves and the ones
/// [`Template::builtin`] builds cannot differ.
const TEMPLATES: [(&str, &str); 9] = [
    ("yolo26", include_str!("templates/yolo26.json")),
    ("yolo11", include_str!("templates/yolo11.json")),
    ("yolov8", include_str!("templates/yolov8.json")),
    ("yolov8-p6", include_str!("templates/yolov8_p6.json")),
    ("yolov5u", include_str!("templates/yolov5u.json")),
    ("yolov5u-p6", include_str!("templates/yolov5u_p6.json")),
    ("yolov5", include_str!("templates/yolov5.json")),
    ("yolov5-p6", include_str!("templates/yolov5_p6.json")),
    ("yolov5-v5", include_str!("templates/yolov5_v5.json")),
];

/// The `architecture` names of a manifest this crate builds a box detector for, in the order of
/// `SERVED_ARCHITECTURES` in `src/domain/model_families.py` (`contracts/json/yolo_architectures.json`
/// is rendered from that constant; `tests/served_architectures.rs` holds the two together).
pub const ARCHITECTURES: [&str; TEMPLATES.len()] = {
    let mut names = [""; TEMPLATES.len()];
    let mut i = 0;
    while i < TEMPLATES.len() {
        names[i] = TEMPLATES[i].0;
        i += 1;
    }
    names
};

/// The rows of a family's yaml, before scale and class count.
#[derive(Debug, Clone, Deserialize)]
pub struct Template {
    family: String,
    reg_max: usize,
    end2end: bool,
    #[serde(default)]
    class_tower: ClassTower,
    scales: std::collections::BTreeMap<String, [f64; 3]>,
    layers: Vec<(Vec<i64>, f64, String, Vec<serde_json::Value>)>,
    heads: std::collections::BTreeMap<String, (Vec<i64>, f64, String, Vec<serde_json::Value>)>,
}

impl Template {
    /// The built-in template of `architecture` for `task`: the rows of the family's yaml, then the
    /// task's head row. The two classification yamls of Ultralytics 8.4.220 (`yolo11-cls.yaml`,
    /// `yolo26-cls.yaml`) are the same graph, so one body serves both families.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for a family this crate has no template for;
    /// [`SpecError::TaskNotBuilt`] for a task the family has no head row for.
    pub fn builtin(architecture: &str, task: Task) -> Result<Self, SpecError> {
        let text = match (architecture, task) {
            ("yolo26" | "yolo11", Task::Classify) => include_str!("templates/cls.json"),
            _ => TEMPLATES
                .iter()
                .find(|(name, _)| *name == architecture)
                .map(|(_, text)| *text)
                .ok_or_else(|| SpecError::UnknownArchitecture(architecture.to_owned()))?,
        };
        let mut template = Self::parse(text)?;
        if task == Task::Classify {
            architecture.clone_into(&mut template.family);
        }
        template.for_task(task)
    }

    /// The template with the head row of `task` appended to its layers.
    ///
    /// # Errors
    ///
    /// [`SpecError::TaskNotBuilt`] when the template has no head row for `task`.
    pub fn for_task(mut self, task: Task) -> Result<Self, SpecError> {
        let head = self
            .heads
            .remove(task.name())
            .ok_or(SpecError::TaskNotBuilt { task })?;
        self.layers.push(head);
        self.heads.clear();
        Ok(self)
    }

    /// A template from its JSON text (a custom family or a test's variant).
    ///
    /// # Errors
    ///
    /// [`SpecError::Manifest`] for text that is not a template.
    pub fn parse(text: &str) -> Result<Self, SpecError> {
        serde_json::from_str(text).map_err(|e| SpecError::Manifest(format!("template: {e}")))
    }

    /// The template with one more scale `[depth, width, max_channels]`: how a synthetic or
    /// promoted model of a custom size is described.
    #[must_use]
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_scale(mut self, name: &str, constants: [f64; 3]) -> Self {
        self.scales.insert(name.to_owned(), constants);
        self
    }
}

/// A model's architecture, ready to lower.
#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    /// The family, `yolo26`.
    pub family: String,
    /// The task.
    pub task: Task,
    /// The scale.
    pub scale: String,
    /// The class names, in head order.
    pub class_names: Vec<String>,
    /// DFL bins per box side; 1 means no DFL.
    pub reg_max: usize,
    /// The one-to-one head (NMS-free output).
    pub end2end: bool,
    /// The head's stride per level; empty for a spec built from a template alone, which knows no
    /// input size.
    pub strides: Vec<usize>,
    /// The hidden width of the head's class towers, which the weights fix (a model given other classes keeps
    /// its tower); `None` for a classifier and for a spec built from a template alone, which knows no weights.
    pub class_hidden: Option<usize>,
    /// The form of the head's class branch.
    pub class_tower: ClassTower,
    /// The suppression of a head that needs one (every one-to-many head: YOLO11's detect, segment, pose and
    /// oriented-box heads); `None` for
    /// the NMS-free heads and a template alone, which does not know the recipe.
    pub nms: Option<Suppress>,
    /// The layers, backbone then head.
    pub layers: Vec<Layer>,
}

/// Round half to even, as Python's `round`.
fn py_round(x: f64) -> usize {
    x.round_ties_even() as usize
}

/// `ceil(x / 8) * 8`, `make_divisible` of Ultralytics.
fn make_divisible(x: f64) -> usize {
    (x / 8.0).ceil() as usize * 8
}

impl Spec {
    /// The architecture of `manifest`, checked against the family's built-in template.
    ///
    /// # Errors
    ///
    /// As [`Self::from_manifest_with`]; [`SpecError::UnknownArchitecture`] for a family with no
    /// template.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        let task = Task::parse(manifest.task.as_deref().unwrap_or(""))?;
        Self::from_manifest_with(manifest, &Template::builtin(&manifest.architecture, task)?)
    }

    /// The architecture the manifest's `spec` describes, which `template` (at the manifest's scale
    /// and class count) must reproduce.
    ///
    /// # Errors
    ///
    /// The refusals of the live spec ([`SpecError::Live`], [`SpecError::UnknownModule`],
    /// [`SpecError::BadArguments`], [`SpecError::UnknownTask`]); [`SpecError::UnknownScale`] when
    /// the template has no such scale; [`SpecError::Disagrees`] when the two differ.
    pub fn from_manifest_with(manifest: &Manifest, template: &Template) -> Result<Self, SpecError> {
        let live = live::build(manifest)?;
        let expected = Self::from_template(template, manifest)?;
        live.agrees_with(&expected)?;
        Ok(live)
    }

    /// Fails unless `self` and `template` (a spec built from the template alone) are the same graph.
    fn agrees_with(&self, template: &Self) -> Result<(), SpecError> {
        let differ = |layer, what: String| Err(SpecError::Disagrees { layer, what });
        for (name, a, b) in [
            ("family", &self.family, &template.family),
            ("scale", &self.scale, &template.scale),
        ] {
            if a != b {
                return differ(None, format!("{name} `{a}` against `{b}`"));
            }
        }
        if self.task != template.task || self.class_names != template.class_names {
            return differ(None, "task or class names".to_owned());
        }
        if self.class_tower != template.class_tower {
            return differ(
                None,
                format!(
                    "class tower {:?} against {:?}",
                    self.class_tower, template.class_tower
                ),
            );
        }
        if (self.reg_max, self.end2end) != (template.reg_max, template.end2end) {
            return differ(
                None,
                format!(
                    "head reg_max {} end2end {} against reg_max {} end2end {}",
                    self.reg_max, self.end2end, template.reg_max, template.end2end
                ),
            );
        }
        if self.layers.len() != template.layers.len() {
            return differ(
                None,
                format!(
                    "{} layers against {}",
                    self.layers.len(),
                    template.layers.len()
                ),
            );
        }
        for (i, (a, b)) in self.layers.iter().zip(&template.layers).enumerate() {
            if a != b {
                return differ(Some(i), format!("manifest {a:?}, template {b:?}"));
            }
        }
        Ok(())
    }

    /// The architecture of `manifest` from `template`.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownTask`] for a missing or unknown task; [`SpecError::UnknownScale`];
    /// [`SpecError::UnknownModule`] and [`SpecError::BadArguments`] for a row that is not a
    /// module of this crate.
    pub fn from_template(template: &Template, manifest: &Manifest) -> Result<Self, SpecError> {
        let task = Task::parse(manifest.task.as_deref().unwrap_or(""))?;
        let [depth, width, max_channels] =
            *template
                .scales
                .get(&manifest.scale)
                .ok_or_else(|| SpecError::UnknownScale {
                    family: template.family.clone(),
                    scale: manifest.scale.clone(),
                })?;
        let kpt = kpt_shape(manifest);
        let mut layers: Vec<Layer> = Vec::with_capacity(template.layers.len());
        for (index, (from, repeats, name, args)) in template.layers.iter().enumerate() {
            let from = resolve_from(index, from)?;
            let ctx = Row {
                index,
                name,
                args,
                depth,
                width,
                max_channels,
                scale: &manifest.scale,
                kpt,
            };
            let layer = ctx.build(&layers, from, *repeats, manifest.num_classes)?;
            layers.push(layer);
        }
        Ok(Self {
            family: template.family.clone(),
            task,
            scale: manifest.scale.clone(),
            class_names: manifest.class_names.clone(),
            reg_max: template.reg_max,
            end2end: template.end2end,
            strides: Vec::new(),
            class_hidden: None,
            class_tower: template.class_tower,
            nms: None,
            layers,
        })
    }
}

/// The `kpt_shape` of the manifest's head, when it has one.
fn kpt_shape(manifest: &Manifest) -> Option<[usize; 2]> {
    let head = manifest.spec.layers.last()?;
    match head.module.attrs.get("kpt_shape")?.as_array()?.as_slice() {
        [a, b] => Some([
            usize::try_from(a.as_u64()?).ok()?,
            usize::try_from(b.as_u64()?).ok()?,
        ]),
        _ => None,
    }
}

/// Absolute input indices: `-1` is the previous layer (the network input for layer 0).
pub(super) fn resolve_from(index: usize, from: &[i64]) -> Result<Vec<usize>, SpecError> {
    from.iter()
        .map(|f| {
            let at = if *f < 0 { index as i64 + f } else { *f };
            match usize::try_from(at) {
                Ok(v) if v < index => Ok(v),
                _ if at == -1 && index == 0 => Ok(usize::MAX),
                _ => Err(SpecError::BadArguments {
                    layer: index,
                    module: "from".to_owned(),
                    reason: format!("input {f} is not an earlier layer"),
                }),
            }
        })
        .collect()
}

/// One yaml row with the scale constants it is resolved under.
struct Row<'a> {
    index: usize,
    name: &'a str,
    args: &'a [serde_json::Value],
    depth: f64,
    width: f64,
    max_channels: f64,
    scale: &'a str,
    /// The keypoints of a pose model: data, not family, so the manifest's own spec says.
    kpt: Option<[usize; 2]>,
}

impl Row<'_> {
    fn bad(&self, reason: impl Into<String>) -> SpecError {
        SpecError::BadArguments {
            layer: self.index,
            module: self.name.to_owned(),
            reason: reason.into(),
        }
    }

    fn int(&self, at: usize) -> Result<usize, SpecError> {
        self.args
            .get(at)
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| self.bad(format!("argument {at} is not a count")))
    }

    fn count_or(&self, at: usize, default: usize) -> Result<usize, SpecError> {
        self.args.get(at).map_or(Ok(default), |v| {
            v.as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| self.bad(format!("argument {at} is not a count")))
        })
    }

    fn flag(&self, at: usize, default: bool) -> Result<bool, SpecError> {
        self.args.get(at).map_or(Ok(default), |v| {
            v.as_bool()
                .ok_or_else(|| self.bad(format!("argument {at} is not a flag")))
        })
    }

    fn ratio(&self, at: usize, default: f64) -> Result<f64, SpecError> {
        self.args.get(at).map_or(Ok(default), |v| {
            v.as_f64()
                .ok_or_else(|| self.bad(format!("argument {at} is not a number")))
        })
    }

    /// Output channels of a width-scaled module: `make_divisible(min(c, max) * width, 8)`.
    fn scaled(&self, c: usize) -> usize {
        make_divisible((c as f64).min(self.max_channels) * self.width)
    }

    /// Repeats under the depth multiple: `max(round(n * depth), 1)` when `n > 1`.
    fn repeats(&self, n: f64) -> usize {
        if n > 1.0 {
            py_round(n * self.depth).max(1)
        } else {
            n as usize
        }
    }

    /// `C2f`, `C2` or `C3`: the width, the repeats and the `shortcut` of the row (`C2f(c1, c2, n, shortcut=False)`,
    /// `C2(c1, c2, n, shortcut=True)`, `C3(c1, c2, n, shortcut=True)`: the second argument overrides the module's
    /// own default).
    fn csp(&self, repeats: f64) -> Result<(Module, usize), SpecError> {
        let c = self.scaled(self.int(0)?);
        let c2f = self.name == "C2f";
        let (c_out, n, hidden, shortcut) = (c, self.repeats(repeats), c / 2, self.flag(1, !c2f)?);
        let module = match self.name {
            "C2f" => Module::C2f {
                c_out,
                n,
                hidden,
                shortcut,
            },
            "C2" => Module::C2 {
                c_out,
                n,
                hidden,
                shortcut,
            },
            _ => Module::C3 {
                c_out,
                n,
                hidden,
                shortcut,
            },
        };
        Ok((module, c))
    }

    /// A head row: the module and the class count it writes.
    fn head(&self, nc: usize) -> Result<(Module, usize), SpecError> {
        let module = match self.name {
            "Detect" => (Module::Detect, nc),
            "DetectAnchors" => (
                Module::DetectAnchors {
                    na: self.count_or(0, 3)?,
                },
                nc,
            ),
            "OBB" | "OBB26" => {
                let angle = if self.name == "OBB26" {
                    AngleForm::Raw
                } else {
                    AngleForm::SigmoidShifted
                };
                (Module::Obb { angle }, nc)
            }
            "Segment" | "Segment26" => (
                Module::Segment {
                    nm: self.int(1)?,
                    npr: self.scaled(self.int(2)?),
                    proto26: self.name == "Segment26",
                },
                nc,
            ),
            "Pose" | "Pose26" => {
                let kpt = self
                    .kpt
                    .ok_or_else(|| self.bad("the manifest's head names no kpt_shape"))?;
                let form = if self.name == "Pose26" {
                    KeypointForm::Plain
                } else {
                    KeypointForm::Scaled
                };
                (Module::Pose { kpt, form }, nc)
            }
            "Classify" => (Module::Classify, nc),
            _ => return Err(self.bad("not a head")),
        };
        Ok(module)
    }

    fn build(
        &self,
        done: &[Layer],
        from: Vec<usize>,
        repeats: f64,
        nc: usize,
    ) -> Result<Layer, SpecError> {
        let c_in = |l: &usize| if *l == usize::MAX { 3 } else { done[*l].c_out };
        let first = from.first().map_or(3, c_in);
        let (module, c_out) = match self.name {
            "Conv" => {
                let c = self.scaled(self.int(0)?);
                (
                    Module::Conv {
                        c_out: c,
                        k: self.int(1)?,
                        s: self.int(2)?,
                    },
                    c,
                )
            }
            "C2f" | "C2" | "C3" => self.csp(repeats)?,
            "C3k2" => {
                let c = self.scaled(self.int(0)?);
                let forced = matches!(self.scale, "m" | "l" | "x");
                // `attn` wins over `c3k` in `C3k2.__init__`, so a `c3k` flag beside it builds nothing.
                let attn = self.flag(3, false)?;
                let module = Module::C3k2 {
                    c_out: c,
                    n: self.repeats(repeats),
                    c3k: (forced || self.flag(1, false)?) && !attn,
                    hidden: (c as f64 * self.ratio(2, 0.5)?) as usize,
                    attn,
                };
                (module, c)
            }
            "SPPF" => {
                let c = self.scaled(self.int(0)?);
                let module = Module::Sppf {
                    c_out: c,
                    k: self.int(1)?,
                    n: self.count_or(2, 3)?,
                    add: self.flag(3, false)? && first == c,
                    silu: self.args.len() <= 2,
                };
                (module, c)
            }
            "C2PSA" => {
                let c = self.scaled(self.int(0)?);
                if c != first {
                    return Err(self.bad("C2PSA keeps its channels"));
                }
                (
                    Module::C2psa {
                        c_out: c,
                        n: self.repeats(repeats),
                    },
                    c,
                )
            }
            "Upsample" => (
                Module::Upsample {
                    factor: self.int(0)?,
                },
                first,
            ),
            "Concat" => (Module::Concat, from.iter().map(c_in).sum()),
            "Detect" | "DetectAnchors" | "OBB" | "OBB26" | "Segment" | "Segment26" | "Pose"
            | "Pose26" | "Classify" => self.head(nc)?,
            other => {
                return Err(SpecError::UnknownModule {
                    layer: self.index,
                    module: other.to_owned(),
                });
            }
        };
        Ok(Layer {
            from,
            module,
            c_out,
        })
    }
}
