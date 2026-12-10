//! The live graph of a manifest: `model.json`'s `spec`, as the P2.1 converter writes it
//! (`export/weights/yolo_spec.py`, `describe_model`), read into a [`Spec`].
//!
//! The converter reads every module from the live Ultralytics object (class, the attributes the
//! forward pass uses, the children), because the pickled modules and not the yaml define the graph
//! (montgomery's bring-up rule). This module turns that description into the architecture the
//! lowering builds from: the layer list, each layer's channels, the inner-block form of a `C3k2`,
//! the `SPPF` and attention attributes, the head's `reg_max`, `end2end` and strides. Anything that
//! is not a module this crate builds, and any attribute that disagrees with what the lowering
//! derives (channel counts, attention heads), is a typed refusal. The family's built-in template
//! is then only a check ([`super::Spec::from_manifest_with`]).

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::Value;

use super::spec::{CLASSIFY_HIDDEN, ClassTower, Layer, Module, Spec, Task, resolve_from};
use crate::SpecError;
use crate::heads::MAX_DET;
use crate::manifest::Manifest;
use gpu_nn::shape::{AngleForm, KeypointForm, Suppress};

/// `spec` of `model.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct LiveSpec {
    /// The family, `yolo26`.
    pub family: String,
    /// The scale, `n` to `x`.
    pub scale: String,
    /// The network input.
    pub input: LiveInput,
    /// How the served rows are produced from the head.
    pub postprocess: LivePost,
    /// The layers, backbone then head.
    pub layers: Vec<LiveLayer>,
}

/// The network input of a [`LiveSpec`].
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct LiveInput {
    /// Height and width.
    pub size: [usize; 2],
    /// Input channels.
    pub channels: usize,
}

/// The post-processing of a [`LiveSpec`]: `topk` for the one-to-one head, `nms` for the
/// one-to-many one, `softmax` for a classifier.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct LivePost {
    /// `topk`, `nms` or `softmax`.
    pub kind: String,
    /// Rows kept (0 for a classifier).
    pub max_det: usize,
    /// Whether the selection ignores classes.
    pub agnostic: bool,
    /// The score floor of an `nms` recipe.
    #[serde(default)]
    pub conf: Option<f32>,
    /// The overlap threshold of an `nms` recipe.
    #[serde(default)]
    pub iou: Option<f32>,
}

/// `from` of a layer as Ultralytics stores it: an index or a list of them.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum LiveFrom {
    /// One input layer, `-1` the previous.
    One(i64),
    /// Several, as a concatenation or the head has.
    Many(Vec<i64>),
}

/// A module as the converter describes it: its class, its attributes and its children.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct LiveModule {
    /// The Ultralytics class name.
    #[serde(rename = "type")]
    pub kind: String,
    /// The attributes the forward pass uses.
    #[serde(default)]
    pub attrs: BTreeMap<String, Value>,
    /// The child modules by attribute name or list index.
    #[serde(default)]
    pub children: BTreeMap<String, Self>,
}

/// One layer of the model: where it reads from and what it is.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct LiveLayer {
    /// The layer number, equal to its position.
    pub index: usize,
    /// The input layers.
    pub from: LiveFrom,
    /// The module.
    #[serde(flatten)]
    pub module: LiveModule,
}

/// Where an error is: the layer and the module class.
struct At<'a> {
    layer: usize,
    module: &'a str,
}

impl At<'_> {
    fn bad(&self, reason: impl Into<String>) -> SpecError {
        SpecError::BadArguments {
            layer: self.layer,
            module: self.module.to_owned(),
            reason: reason.into(),
        }
    }

    fn count(&self, m: &LiveModule, key: &str) -> Result<usize, SpecError> {
        m.attrs
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| self.bad(format!("attribute `{key}` is not a count")))
    }

    fn flag(&self, m: &LiveModule, key: &str) -> Result<bool, SpecError> {
        m.attrs
            .get(key)
            .and_then(Value::as_bool)
            .ok_or_else(|| self.bad(format!("attribute `{key}` is not a flag")))
    }

    fn real(&self, m: &LiveModule, key: &str) -> Result<f64, SpecError> {
        m.attrs
            .get(key)
            .and_then(Value::as_f64)
            .ok_or_else(|| self.bad(format!("attribute `{key}` is not a number")))
    }

    /// A `[a, a]` attribute (kernel, stride or padding of a square convolution).
    fn square(&self, m: &LiveModule, key: &str) -> Result<usize, SpecError> {
        match m
            .attrs
            .get(key)
            .and_then(Value::as_array)
            .map(Vec::as_slice)
        {
            Some([a, b]) if a == b => a
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| self.bad(format!("attribute `{key}` is not a count"))),
            _ => Err(self.bad(format!("attribute `{key}` is not a square pair"))),
        }
    }

    fn child<'m>(&self, m: &'m LiveModule, name: &str) -> Result<&'m LiveModule, SpecError> {
        m.children
            .get(name)
            .ok_or_else(|| self.bad(format!("child `{name}` is missing")))
    }

    fn expect(&self, m: &LiveModule, kind: &str, what: &str) -> Result<(), SpecError> {
        if m.kind == kind {
            Ok(())
        } else {
            Err(self.bad(format!("{what} is a `{}`, not a `{kind}`", m.kind)))
        }
    }

    fn same(&self, what: &str, have: usize, want: usize) -> Result<(), SpecError> {
        if have == want {
            Ok(())
        } else {
            Err(self.bad(format!("{what} is {have}, expected {want}")))
        }
    }
}

/// The geometry of a `Conv` child.
struct ConvAttrs {
    c1: usize,
    c2: usize,
    k: usize,
    s: usize,
}

/// A `Conv` (batch norm folded, no groups, "same" padding) read from `m`; `act` is its activation.
fn conv(at: &At<'_>, m: &LiveModule, what: &str, act: &str) -> Result<ConvAttrs, SpecError> {
    at.expect(m, "Conv", what)?;
    let c = ConvAttrs {
        c1: at.count(m, "c1")?,
        c2: at.count(m, "c2")?,
        k: at.square(m, "k")?,
        s: at.square(m, "s")?,
    };
    if at.count(m, "g")? != 1 || at.square(m, "p")? != (c.k - 1) / 2 {
        return Err(at.bad(format!(
            "{what} is grouped or not zero-padded to `(k - 1) / 2`"
        )));
    }
    let have = m.attrs.get("act").and_then(Value::as_str);
    if have != Some(act) {
        return Err(at.bad(format!("{what} has activation {have:?}, expected `{act}`")));
    }
    Ok(c)
}

/// A 1x1 `Conv` from `c1` to `c2` channels with `act`.
fn conv1x1(
    at: &At<'_>,
    m: &LiveModule,
    what: &str,
    (c1, c2, act): (usize, usize, &str),
) -> Result<(), SpecError> {
    let c = conv(at, m, what, act)?;
    at.same(&format!("{what} kernel"), c.k, 1)?;
    at.same(&format!("{what} stride"), c.s, 1)?;
    at.same(&format!("{what} input channels"), c.c1, c1)?;
    at.same(&format!("{what} output channels"), c.c2, c2)
}

/// A `Bottleneck` with its shortcut set.
fn bottleneck(at: &At<'_>, m: &LiveModule, what: &str) -> Result<(), SpecError> {
    at.expect(m, "Bottleneck", what)?;
    if !at.flag(m, "add")? {
        return Err(at.bad(format!("{what} has no shortcut")));
    }
    Ok(())
}

/// A `PSABlock` over `dim` channels: attention heads `max(dim / 64, 1)`, query and key width half
/// the head width, scale `key_dim ** -0.5`, the shortcuts set. Those are what the lowering derives
/// from `dim`, so a live module that differs is refused rather than lowered wrongly.
fn psa_block(at: &At<'_>, m: &LiveModule, what: &str, dim: usize) -> Result<(), SpecError> {
    at.expect(m, "PSABlock", what)?;
    if !at.flag(m, "add")? {
        return Err(at.bad(format!("{what} has no shortcut")));
    }
    let attn = at.child(m, "attn")?;
    at.expect(attn, "Attention", &format!("{what} attention"))?;
    let heads = at.count(attn, "num_heads")?;
    let head_dim = at.count(attn, "head_dim")?;
    let key_dim = at.count(attn, "key_dim")?;
    at.same(&format!("{what} heads"), heads, (dim / 64).max(1))?;
    at.same(&format!("{what} head width"), head_dim, dim / heads)?;
    at.same(&format!("{what} query width"), key_dim, head_dim / 2)?;
    let scale = at.real(attn, "scale")?;
    if (scale - (key_dim as f64).powf(-0.5)).abs() > 1e-6 {
        return Err(at.bad(format!(
            "{what} attention scale {scale} is not key_dim ** -0.5"
        )));
    }
    Ok(())
}

/// The numbered children `0..n` of a container, in order.
fn numbered<'m>(
    at: &At<'_>,
    m: &'m LiveModule,
    n: usize,
    what: &str,
) -> Result<Vec<&'m LiveModule>, SpecError> {
    at.same(&format!("{what} length"), m.children.len(), n)?;
    (0..n)
        .map(|i| at.child(m, &i.to_string()))
        .collect::<Result<_, _>>()
}

/// The shortcut flag shared by the `n` bottlenecks of a `C2f` or `C3` (the container's children): all add their
/// input or none does; a mix is refused.
fn inner_shortcut(at: &At<'_>, m: &LiveModule, n: usize) -> Result<bool, SpecError> {
    if n == 0 {
        return Err(at.bad("a block with no inner bottleneck"));
    }
    let blocks = numbered(at, m, n, "the inner blocks")?;
    let mut adds = Vec::with_capacity(n);
    for b in blocks {
        at.expect(b, "Bottleneck", "an inner block")?;
        adds.push(at.flag(b, "add")?);
    }
    if adds.iter().any(|a| *a != adds[0]) {
        return Err(at.bad("the inner bottlenecks do not agree on the shortcut"));
    }
    Ok(adds[0])
}

/// The inner blocks of a `C3k2` with hidden width `c`: `(c3k, attn)`.
fn c3k2_inner(
    at: &At<'_>,
    m: &LiveModule,
    (n, c): (usize, usize),
) -> Result<(bool, bool), SpecError> {
    at.expect(m, "ModuleList", "the inner blocks")?;
    let blocks = numbered(at, m, n, "the inner blocks")?;
    let kinds: Vec<&str> = blocks.iter().map(|b| b.kind.as_str()).collect();
    let Some(&kind) = kinds.first() else {
        return Err(at.bad("a C3k2 with no inner block"));
    };
    if kinds.iter().any(|k| *k != kind) {
        return Err(at.bad("the inner blocks are not all of one class"));
    }
    match kind {
        "Bottleneck" => {
            for b in &blocks {
                bottleneck(at, b, "an inner Bottleneck")?;
            }
            Ok((false, false))
        }
        "C3k" => {
            for b in &blocks {
                let inner = numbered(at, at.child(b, "m")?, 2, "a C3k's bottlenecks")?;
                for bn in inner {
                    bottleneck(at, bn, "a C3k bottleneck")?;
                }
            }
            Ok((true, false))
        }
        "Sequential" => {
            for b in &blocks {
                let parts = numbered(at, b, 2, "the attention inner block")?;
                bottleneck(at, parts[0], "the attention inner block's bottleneck")?;
                psa_block(at, parts[1], "the inner PSABlock", c)?;
            }
            Ok((false, true))
        }
        other => Err(at.bad(format!("inner block class `{other}`"))),
    }
}

/// The architecture a manifest's spec describes.
///
/// # Errors
///
/// [`SpecError::Live`] for a spec that disagrees with the manifest's own fields;
/// [`SpecError::UnknownModule`] and [`SpecError::BadArguments`] for a layer this crate has no
/// block for or whose attributes do not fit it; [`SpecError::UnknownTask`] for a missing task.
pub(super) fn build(manifest: &Manifest) -> Result<Spec, SpecError> {
    let task = Task::parse(manifest.task.as_deref().unwrap_or(""))?;
    let live = &manifest.spec;
    let live_error = |reason: String| Err(SpecError::Live(reason));
    if (&live.family, &live.scale) != (&manifest.architecture, &manifest.scale) {
        return live_error(format!(
            "family/scale {}/{} but the manifest says {}/{}",
            live.family, live.scale, manifest.architecture, manifest.scale
        ));
    }
    if manifest.input_hw()? != live.input.size.into() {
        return live_error(format!(
            "input {:?} but the manifest's input_shape is {:?}",
            live.input.size, manifest.input_shape
        ));
    }
    let mut layers: Vec<Layer> = Vec::with_capacity(live.layers.len());
    let mut head = None;
    for (i, l) in live.layers.iter().enumerate() {
        if l.index != i {
            return Err(SpecError::BadArguments {
                layer: i,
                module: l.module.kind.clone(),
                reason: format!("the layer is numbered {}", l.index),
            });
        }
        let raw = match &l.from {
            LiveFrom::One(f) => vec![*f],
            LiveFrom::Many(v) => v.clone(),
        };
        let from = resolve_from(i, &raw)?;
        let c_in = from.first().map_or(live.input.channels, |f| {
            if *f == usize::MAX {
                live.input.channels
            } else {
                layers[*f].c_out
            }
        });
        let at = At {
            layer: i,
            module: &l.module.kind,
        };
        let (module, c_out) = module_of(&at, &l.module, (c_in, &from, &layers, manifest))?;
        if module.reads_levels() {
            head = Some(detect_attrs(
                &at,
                &l.module,
                (&module, from.len()),
                manifest,
            )?);
        }
        layers.push(Layer {
            from,
            module,
            c_out,
        });
    }
    let last = layers
        .last()
        .map(|l| l.module.clone())
        .ok_or_else(|| SpecError::Live("the model has no layers".to_owned()))?;
    let (reg_max, end2end, strides, class_hidden, class_tower) = match (&last, head) {
        (Module::Classify, None) => (1, false, Vec::new(), None, ClassTower::default()),
        (m, Some(h)) if m.reads_levels() => (
            h.reg_max,
            h.end2end,
            h.strides,
            h.class_hidden,
            h.class_tower,
        ),
        _ => return live_error("the last layer is not a head of the task".to_owned()),
    };
    let nms = postprocess(&live.postprocess, (&last, end2end))?;
    Ok(Spec {
        family: manifest.architecture.clone(),
        task,
        scale: manifest.scale.clone(),
        class_names: manifest.class_names.clone(),
        reg_max,
        end2end,
        strides,
        class_hidden,
        class_tower,
        nms,
        layers,
    })
}

/// Checks the recipe the manifest records against the head and returns the suppression an `nms`
/// recipe carries.
fn postprocess(
    post: &LivePost,
    (last, end2end): (&Module, bool),
) -> Result<Option<Suppress>, SpecError> {
    let bad = || {
        SpecError::Live(format!(
            "postprocess {post:?} does not fit the head (end2end {end2end}), {MAX_DET} rows"
        ))
    };
    match (last, post.kind.as_str()) {
        (Module::Classify, "softmax") if post.max_det == 0 && !post.agnostic => Ok(None),
        (
            Module::Detect | Module::Obb { .. } | Module::Segment { .. } | Module::Pose { .. },
            "topk",
        ) if end2end && post.max_det == MAX_DET && !post.agnostic => Ok(None),
        (
            Module::Detect
            | Module::DetectAnchors { .. }
            | Module::Segment { .. }
            | Module::Pose { .. }
            | Module::Obb { .. },
            "nms",
        ) if !end2end
            && post.max_det == MAX_DET
            && (post.agnostic || matches!(last, Module::Obb { .. })) =>
        {
            let (Some(conf), Some(iou)) = (post.conf, post.iou) else {
                return Err(SpecError::Live(
                    "an nms recipe without its score floor and overlap threshold".to_owned(),
                ));
            };
            if !(0.0..=1.0).contains(&conf) || !(0.0..=1.0).contains(&iou) {
                return Err(bad());
            }
            Ok(Some(Suppress {
                conf,
                iou,
                agnostic: post.agnostic,
            }))
        }
        _ => Err(bad()),
    }
}

/// The head's attributes.
struct Head {
    reg_max: usize,
    end2end: bool,
    strides: Vec<usize>,
    class_hidden: Option<usize>,
    class_tower: ClassTower,
}

/// The hidden width and form of the class towers, read from the converter's description of the class branch.
///
/// Ultralytics 8.4.220 `nn/modules/head.py` builds each level's tower with `c3 = max(ch[0], min(nc, 100))` at construction
/// (`Detect.__init__`, `v10Detect`'s `one2one_cv3` the same): the depthwise form
/// `Sequential(Sequential(DWConv, Conv 1x1), Sequential(DWConv, Conv 1x1), Conv2d 1x1)` (YOLO11, YOLO26) or, when
/// `legacy` is set (`YOLOv3`, v5, v8, v9: `parse_model`), `Sequential(Conv 3x3, Conv 3x3, Conv2d 1x1)`. A trained model
/// that is given other classes keeps the tower it was built with and has only its last convolution replaced, so the
/// formula of the class count is not the width the weights have. The tower itself is the source: every hidden
/// convolution of every level must have one width, and the last convolution reads it and writes the classes.
fn class_hidden(
    at: &At<'_>,
    m: &LiveModule,
    (branch, levels, nc): (&str, usize, usize),
) -> Result<(usize, ClassTower), SpecError> {
    let mut width = None;
    let mut form = None;
    for tower in numbered(at, at.child(m, branch)?, levels, "the class branch")? {
        let parts = numbered(at, tower, 3, "a class tower")?;
        let this = if parts[0].kind == "Sequential" {
            ClassTower::Depthwise
        } else {
            ClassTower::Plain
        };
        if *form.get_or_insert(this) != this {
            return Err(at.bad("the levels' class towers are not of one form"));
        }
        for block in &parts[..2] {
            let hidden = match this {
                ClassTower::Depthwise => {
                    let pair = numbered(at, block, 2, "a class tower block")?;
                    at.expect(pair[0], "DWConv", "a class tower's depthwise convolution")?;
                    let point = conv(at, pair[1], "a class tower's pointwise convolution", "silu")?;
                    at.same("a class tower's pointwise kernel", point.k, 1)?;
                    at.same("a class tower's pointwise stride", point.s, 1)?;
                    point.c2
                }
                ClassTower::Plain => {
                    let c = conv(at, block, "a class tower's convolution", "silu")?;
                    at.same("a class tower's kernel", c.k, 3)?;
                    at.same("a class tower's stride", c.s, 1)?;
                    c.c2
                }
            };
            let first = *width.get_or_insert(hidden);
            at.same("a class tower's hidden width", hidden, first)?;
        }
        at.expect(parts[2], "Conv2d", "a class tower's output convolution")?;
    }
    let hidden = width.ok_or_else(|| at.bad("the class branch has no levels".to_owned()))?;
    for tower in numbered(at, at.child(m, branch)?, levels, "the class branch")? {
        let out = at.child(tower, "2")?;
        at.same(
            "the class convolution's inputs",
            at.count(out, "c1")?,
            hidden,
        )?;
        at.same("the class convolution's outputs", at.count(out, "c2")?, nc)?;
    }
    Ok((hidden, form.unwrap_or_default()))
}

fn detect_attrs(
    at: &At<'_>,
    m: &LiveModule,
    (module, inputs): (&Module, usize),
    manifest: &Manifest,
) -> Result<Head, SpecError> {
    if matches!(module, Module::DetectAnchors { .. }) {
        let strides = strides_of(m, inputs, at)?;
        return Ok(Head {
            reg_max: 1,
            end2end: false,
            strides,
            class_hidden: None,
            class_tower: ClassTower::default(),
        });
    }
    at.same("the class count", at.count(m, "nc")?, manifest.num_classes)?;
    at.same("the level count", at.count(m, "nl")?, inputs)?;
    let end2end = at.flag(m, "end2end")?;
    let prefix = if end2end { "one2one_" } else { "" };
    let mut branches = vec![
        ("box_branch", format!("{prefix}cv2")),
        ("cls_branch", format!("{prefix}cv3")),
    ];
    if matches!(module, Module::Obb { .. }) {
        at.same("the extra values of an oriented box", at.count(m, "ne")?, 1)?;
        branches.push(("angle_branch", format!("{prefix}cv4")));
    }
    match module {
        Module::Segment { .. } => branches.push(("mask_branch", format!("{prefix}cv4"))),
        Module::Pose { .. } => branches.push(("kpt_branch", format!("{prefix}cv4"))),
        _ => {}
    }
    for (key, want) in &branches {
        if m.attrs.get(*key).and_then(Value::as_str) != Some(want.as_str()) {
            return Err(at.bad(format!("`{key}` is not `{want}`")));
        }
    }
    let strides = strides_of(m, inputs, at)?;
    let (class_hidden, class_tower) = class_hidden(
        at,
        m,
        (&format!("{prefix}cv3"), inputs, manifest.num_classes),
    )?;
    Ok(Head {
        reg_max: at.count(m, "reg_max")?,
        end2end,
        strides,
        class_hidden: Some(class_hidden),
        class_tower,
    })
}

/// The head's stride per level, one for each of its `inputs`.
fn strides_of(m: &LiveModule, inputs: usize, at: &At<'_>) -> Result<Vec<usize>, SpecError> {
    let strides: Vec<usize> = m
        .attrs
        .get("strides")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()))
        .collect();
    at.same("the stride count", strides.len(), inputs)?;
    Ok(strides)
}

/// A `C2f` (`YOLOv8`): the two 1x1 convolutions around `n` bottlenecks of hidden width `c`.
fn c2f_module(at: &At<'_>, m: &LiveModule, c_in: usize) -> Result<(Module, usize), SpecError> {
    let (c, n) = (at.count(m, "c")?, at.count(m, "n")?);
    let cv2 = at.child(m, "cv2")?;
    let c_out = at.count(cv2, "c2")?;
    conv1x1(at, at.child(m, "cv1")?, "cv1", (c_in, 2 * c, "silu"))?;
    conv1x1(at, cv2, "cv2", ((2 + n) * c, c_out, "silu"))?;
    let shortcut = inner_shortcut(at, at.child(m, "m")?, n)?;
    Ok((
        Module::C2f {
            c_out,
            n,
            hidden: c,
            shortcut,
        },
        c_out,
    ))
}

/// A `C2` (the `YOLOv8` P6 neck): a 1x1 convolution to two halves of `c` channels, `n` bottlenecks over the first,
/// a 1x1 over the result and the second half.
fn c2_module(at: &At<'_>, m: &LiveModule, c_in: usize) -> Result<(Module, usize), SpecError> {
    let (c, n) = (at.count(m, "c")?, at.count(m, "n")?);
    let cv2 = at.child(m, "cv2")?;
    let c_out = at.count(cv2, "c2")?;
    conv1x1(at, at.child(m, "cv1")?, "cv1", (c_in, 2 * c, "silu"))?;
    conv1x1(at, cv2, "cv2", (2 * c, c_out, "silu"))?;
    let shortcut = inner_shortcut(at, at.child(m, "m")?, n)?;
    Ok((
        Module::C2 {
            c_out,
            n,
            hidden: c,
            shortcut,
        },
        c_out,
    ))
}

/// A `C3` (`YOLOv5`): two 1x1 convolutions to `hidden` channels, `n` bottlenecks, a 1x1 over the pair.
fn c3_module(at: &At<'_>, m: &LiveModule, c_in: usize) -> Result<(Module, usize), SpecError> {
    let blocks = at.child(m, "m")?;
    let n = blocks.children.len();
    let hidden = at.count(at.child(m, "cv1")?, "c2")?;
    let c_out = at.count(at.child(m, "cv3")?, "c2")?;
    conv1x1(at, at.child(m, "cv1")?, "cv1", (c_in, hidden, "silu"))?;
    conv1x1(at, at.child(m, "cv2")?, "cv2", (c_in, hidden, "silu"))?;
    conv1x1(at, at.child(m, "cv3")?, "cv3", (2 * hidden, c_out, "silu"))?;
    let shortcut = inner_shortcut(at, blocks, n)?;
    Ok((
        Module::C3 {
            c_out,
            n,
            hidden,
            shortcut,
        },
        c_out,
    ))
}

/// One layer's module and output channels.
fn module_of(
    at: &At<'_>,
    m: &LiveModule,
    (c_in, from, done, manifest): (usize, &[usize], &[Layer], &Manifest),
) -> Result<(Module, usize), SpecError> {
    match m.kind.as_str() {
        "Conv" => {
            let c = conv(at, m, "the convolution", "silu")?;
            at.same("input channels", c.c1, c_in)?;
            Ok((
                Module::Conv {
                    c_out: c.c2,
                    k: c.k,
                    s: c.s,
                },
                c.c2,
            ))
        }
        "C2f" => c2f_module(at, m, c_in),
        "C2" => c2_module(at, m, c_in),
        "C3" => c3_module(at, m, c_in),
        "C3k2" => {
            let (c, n) = (at.count(m, "c")?, at.count(m, "n")?);
            let cv2 = at.child(m, "cv2")?;
            let c_out = at.count(cv2, "c2")?;
            conv1x1(at, at.child(m, "cv1")?, "cv1", (c_in, 2 * c, "silu"))?;
            conv1x1(at, cv2, "cv2", ((2 + n) * c, c_out, "silu"))?;
            let (c3k, attn) = c3k2_inner(at, at.child(m, "m")?, (n, c))?;
            Ok((
                Module::C3k2 {
                    c_out,
                    n,
                    c3k,
                    hidden: c,
                    attn,
                },
                c_out,
            ))
        }
        "SPPF" => {
            let (k, n, add) = (at.count(m, "k")?, at.count(m, "n")?, at.flag(m, "add")?);
            let cv2 = at.child(m, "cv2")?;
            let c_out = at.count(cv2, "c2")?;
            let hidden = at.count(at.child(m, "cv1")?, "c2")?;
            let silu = at.child(m, "cv1")?.attrs.get("act").and_then(Value::as_str) == Some("silu");
            let first_act = if silu { "silu" } else { "identity" };
            conv1x1(at, at.child(m, "cv1")?, "cv1", (c_in, hidden, first_act))?;
            conv1x1(at, cv2, "cv2", (hidden * (n + 1), c_out, "silu"))?;
            if add && c_in != c_out {
                return Err(at.bad("a shortcut over different channel counts"));
            }
            Ok((
                Module::Sppf {
                    c_out,
                    k,
                    n,
                    add,
                    silu,
                },
                c_out,
            ))
        }
        "C2PSA" => {
            let (c, n) = (at.count(m, "c")?, at.count(m, "n")?);
            let cv2 = at.child(m, "cv2")?;
            let c_out = at.count(cv2, "c2")?;
            conv1x1(at, at.child(m, "cv1")?, "cv1", (c_in, 2 * c, "silu"))?;
            conv1x1(at, cv2, "cv2", (2 * c, c_out, "silu"))?;
            at.same("the output channels", c_out, c_in)?;
            let blocks = numbered(at, at.child(m, "m")?, n, "the PSABlocks")?;
            if blocks.is_empty() {
                return Err(at.bad("a C2PSA with no block"));
            }
            for b in blocks {
                psa_block(at, b, "a PSABlock", c)?;
            }
            Ok((Module::C2psa { c_out, n }, c_out))
        }
        "Upsample" => {
            let factor = at.count(m, "scale_factor")?;
            if m.attrs.get("mode").and_then(Value::as_str) != Some("nearest") {
                return Err(at.bad("only nearest upsampling is built"));
            }
            Ok((Module::Upsample { factor }, c_in))
        }
        "Concat" => {
            at.same("the concatenation dimension", at.count(m, "d")?, 1)?;
            let widths: Option<Vec<usize>> =
                from.iter().map(|f| done.get(*f).map(|l| l.c_out)).collect();
            let widths = widths.ok_or_else(|| at.bad("a concatenation reads the network input"))?;
            Ok((Module::Concat, widths.iter().sum()))
        }
        "Detect" => Ok((Module::Detect, manifest.num_classes)),
        "DetectV5" => anchor_module(at, m, manifest),
        "OBB" | "OBB26" => obb_module(at, m, manifest),
        "Segment" | "Segment26" => segment_module(at, m, manifest),
        "Pose" | "Pose26" => pose_module(at, m, manifest),
        "Classify" => classify_module(at, m, (c_in, manifest)),
        other => Err(SpecError::UnknownModule {
            layer: at.layer,
            module: other.to_owned(),
        }),
    }
}

/// The original `YOLOv5` head (`DetectV5`): `nl` plain 1x1 convolutions to `na * (5 + nc)` channels.
fn anchor_module(
    at: &At<'_>,
    m: &LiveModule,
    manifest: &Manifest,
) -> Result<(Module, usize), SpecError> {
    let (nc, na, nl) = (at.count(m, "nc")?, at.count(m, "na")?, at.count(m, "nl")?);
    at.same("the class count", nc, manifest.num_classes)?;
    at.same("the outputs per anchor", at.count(m, "no")?, nc + 5)?;
    let convs = numbered(at, at.child(m, "m")?, nl, "the output convolutions")?;
    for conv in convs {
        at.expect(conv, "Conv2d", "an output convolution")?;
        at.same("an output convolution's kernel", at.square(conv, "k")?, 1)?;
        at.same(
            "an output convolution's outputs",
            at.count(conv, "c2")?,
            na * (nc + 5),
        )?;
    }
    Ok((Module::DetectAnchors { na }, nc))
}

/// An `OBB` or `OBB26` head: YOLO11's shifts a sigmoid, YOLO26's keeps the raw value; the class says
/// which, and the converter's attribute must agree (a mislabelled angle is a wrong box).
fn obb_module(
    at: &At<'_>,
    m: &LiveModule,
    manifest: &Manifest,
) -> Result<(Module, usize), SpecError> {
    let (name, form) = match m.kind.as_str() {
        "OBB26" => ("raw", AngleForm::Raw),
        _ => ("sigmoid_shifted", AngleForm::SigmoidShifted),
    };
    if m.attrs.get("angle").and_then(Value::as_str) != Some(name) {
        return Err(at.bad(format!("the angle form of a {} is `{name}`", m.kind)));
    }
    Ok((Module::Obb { angle: form }, manifest.num_classes))
}

/// A `Segment` or `Segment26` head: the prototype head is `Proto` for YOLO11 and `Proto26` (P4 and P5 added to
/// P3 through two refining convolutions) for YOLO26; the class says which, and the converter's child must agree.
fn segment_module(
    at: &At<'_>,
    m: &LiveModule,
    manifest: &Manifest,
) -> Result<(Module, usize), SpecError> {
    let proto26 = m.kind == "Segment26";
    let proto = at.child(m, "proto")?;
    at.expect(
        proto,
        if proto26 { "Proto26" } else { "Proto" },
        "the prototype head",
    )?;
    if proto26 {
        at.same("the refining convolutions", at.count(proto, "refine")?, 2)?;
    }
    let (nm, npr) = (at.count(m, "nm")?, at.count(m, "npr")?);
    Ok((Module::Segment { nm, npr, proto26 }, manifest.num_classes))
}

/// A `Pose` or `Pose26` head: the decode form and the keypoint branch's tail follow the class (YOLO26's
/// output convolution is a branch of its own), and the converter's attributes must agree.
fn pose_module(
    at: &At<'_>,
    m: &LiveModule,
    manifest: &Manifest,
) -> Result<(Module, usize), SpecError> {
    let plain = m.kind == "Pose26";
    let (form_name, form) = if plain {
        ("plain", KeypointForm::Plain)
    } else {
        ("scaled", KeypointForm::Scaled)
    };
    if m.attrs.get("kpt_form").and_then(Value::as_str) != Some(form_name) {
        return Err(at.bad(format!(
            "the keypoint form of a {} is `{form_name}`",
            m.kind
        )));
    }
    let prefix = if at.flag(m, "end2end")? {
        "one2one_"
    } else {
        ""
    };
    let tail = m.attrs.get("kpt_tail").and_then(Value::as_str);
    let want_tail = plain.then(|| format!("{prefix}cv4_kpts"));
    if tail != want_tail.as_deref() {
        return Err(at.bad(format!(
            "the keypoint tail is {tail:?}, expected {want_tail:?}"
        )));
    }
    let shape: Vec<usize> = m
        .attrs
        .get("kpt_shape")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()))
        .collect();
    match shape[..] {
        [count, dims @ (2 | 3)] if count > 0 => Ok((
            Module::Pose {
                kpt: [count, dims],
                form,
            },
            manifest.num_classes,
        )),
        _ => Err(at.bad(format!("kpt_shape {shape:?} is not (keypoints, 2 or 3)"))),
    }
}

/// The `Classify` head: a 1x1 `Conv` to [`CLASSIFY_HIDDEN`] channels and a `Linear` to the classes.
fn classify_module(
    at: &At<'_>,
    m: &LiveModule,
    (c_in, manifest): (usize, &Manifest),
) -> Result<(Module, usize), SpecError> {
    let nc = at.count(m, "nc")?;
    at.same("the class count", nc, manifest.num_classes)?;
    at.same(
        "the hidden width",
        at.count(m, "c_hidden")?,
        CLASSIFY_HIDDEN,
    )?;
    conv1x1(
        at,
        at.child(m, "conv")?,
        "conv",
        (c_in, CLASSIFY_HIDDEN, "silu"),
    )?;
    let linear = at.child(m, "linear")?;
    at.expect(linear, "Linear", "the classifier")?;
    at.same(
        "the classifier inputs",
        at.count(linear, "in_features")?,
        CLASSIFY_HIDDEN,
    )?;
    at.same(
        "the classifier outputs",
        at.count(linear, "out_features")?,
        nc,
    )?;
    Ok((Module::Classify, nc))
}
