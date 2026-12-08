//! The architecture of a model, from its manifest: family, scale, task, classes, `reg_max`,
//! `end2end` and the list of layers with every module's attributes.
//!
//! Ultralytics' models are defined by their `yaml` (a list of `[from, repeats, module, args]`
//! rows plus a depth, width and channel cap per scale) and `parse_model` of `nn/tasks.py` turns
//! that into modules; the pickled checkpoint's live attributes (`c3k`, `attn`, `shortcut`, `e`)
//! are the same facts after the build. This crate keeps the yaml as a built-in template per
//! family (`templates/yolo26.json`), resolves it for the manifest's scale and class count the way
//! `parse_model` does (`make_divisible(min(c, max) * width, 8)`, repeats scaled by depth and
//! rounded half to even, `c3k` forced on for `m`, `l` and `x`), and then holds the manifest's
//! tensor table to the result: a missing or extra tensor or a shape that differs is a typed
//! refusal. A module name that is not in [`Module`] is refused at parse time
//! ([`SpecError::UnknownModule`]). Montgomery's bring-up rule ("the live attributes define the
//! graph") and the converter rule of diana ("fail closed on a shape") are the two sources.

use serde::Deserialize;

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
    /// `C3k2`: a C2f whose inner blocks are bottlenecks, `C3k`s or bottleneck plus attention.
    C3k2 {
        /// Output channels.
        c_out: usize,
        /// Inner blocks.
        n: usize,
        /// Inner `C3k` blocks.
        c3k: bool,
        /// Hidden-channel ratio.
        e: f64,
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
        /// Residual when the channel counts match.
        shortcut: bool,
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

/// The rows of a family's yaml, before scale and class count.
#[derive(Debug, Clone, Deserialize)]
pub struct Template {
    family: String,
    reg_max: usize,
    end2end: bool,
    scales: std::collections::BTreeMap<String, [f64; 3]>,
    layers: Vec<(Vec<i64>, f64, String, Vec<serde_json::Value>)>,
}

impl Template {
    /// The built-in template of `architecture`.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for a family this crate has no template for.
    pub fn builtin(architecture: &str) -> Result<Self, SpecError> {
        let text = match architecture {
            "yolo26" => include_str!("templates/yolo26.json"),
            other => return Err(SpecError::UnknownArchitecture(other.to_owned())),
        };
        Self::parse(text)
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
    /// The architecture of `manifest`: its built-in template at its scale.
    ///
    /// # Errors
    ///
    /// Any [`SpecError`] of the template, scale, task or module checks.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        let template = Template::builtin(&manifest.architecture)?;
        Self::from_template(&template, manifest)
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
            layers,
        })
    }
}

/// Absolute input indices: `-1` is the previous layer (the network input for layer 0).
fn resolve_from(index: usize, from: &[i64]) -> Result<Vec<usize>, SpecError> {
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
            "C3k2" => {
                let c = self.scaled(self.int(0)?);
                let forced = matches!(self.scale, "m" | "l" | "x");
                let module = Module::C3k2 {
                    c_out: c,
                    n: self.repeats(repeats),
                    c3k: forced || self.flag(1, false)?,
                    e: self.ratio(2, 0.5)?,
                    attn: self.flag(3, false)?,
                };
                (module, c)
            }
            "SPPF" => {
                let c = self.scaled(self.int(0)?);
                let module = Module::Sppf {
                    c_out: c,
                    k: self.int(1)?,
                    n: self.int(2)?,
                    shortcut: self.flag(3, false)?,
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
            "Detect" => (Module::Detect, nc),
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
