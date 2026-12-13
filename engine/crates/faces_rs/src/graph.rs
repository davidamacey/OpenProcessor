//! The TFLite graph that a MediaPipe face-model manifest carries as its `spec`
//! (`export/weights/tflite_graph.py`, `export/weights/face_landmarker.py`): the operators in
//! execution order, each with its builtin options, and the activations by reference.
//!
//! A reference `x<n>` is an activation (`n` is the source graph's tensor index); `w:<name>` is a
//! weight of the file. Integer operands (paddings, shapes, axes, permutations, slice bounds) live in
//! the options, never in the file. Layout is TFLite's: activations NHWC, a `CONV_2D` filter
//! `[out, kh, kw, in]`, a `DEPTHWISE_CONV_2D` filter `[1, kh, kw, in * multiplier]`.
//!
//! Every field the converter writes is read; one it does not write is refused (`deny_unknown_fields`),
//! so a manifest of another converter version cannot be half read.

use serde::Deserialize;
use std::collections::BTreeMap;

/// The prefix of a weight reference.
pub const WEIGHT: &str = "w:";

/// One end of the graph: the input or an output.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Port {
    /// Our name for it (`image`, `points`, `face_landmarks`, `presence`, `blendshapes`).
    pub name: String,
    /// The activation reference.
    #[serde(rename = "ref")]
    pub reference: String,
    /// Its shape in the source graph, batch first.
    pub shape: Vec<usize>,
    /// Landmark points an output of 3 values each holds.
    #[serde(default)]
    pub points: Option<usize>,
    /// A function MediaPipe applies to the output outside the model (`sigmoid`).
    #[serde(default)]
    pub apply: Option<String>,
}

/// The pixel scale a converter folded into the one filter that reads the input.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fold {
    /// The factor the filter was multiplied by (`1 / 255`).
    pub scale: f64,
    /// The weight it was folded into.
    pub folded_into: String,
    /// The pixel range the folded model reads.
    pub input_range: [f64; 2],
}

/// The builtin options and integer operands of one operator; the fields an operator does not have
/// are `None`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    /// `SAME` or `VALID`.
    pub padding: Option<String>,
    /// Stride down and across.
    pub stride: Option<[usize; 2]>,
    /// Dilation down and across.
    pub dilation: Option<[usize; 2]>,
    /// Pooling window.
    pub filter: Option<[usize; 2]>,
    /// The fused activation, `NONE` or `RELU`.
    pub activation: Option<String>,
    /// The depthwise channel multiplier.
    pub depth_multiplier: Option<usize>,
    /// `PAD`: `[before, after]` of every axis.
    pub paddings: Option<Vec<[usize; 2]>>,
    /// `RESHAPE`: the new shape.
    pub shape: Option<Vec<i64>>,
    /// `TRANSPOSE`: the permutation.
    pub perm: Option<Vec<usize>>,
    /// `MEAN`, `SUM`: the axes.
    pub axes: Option<Vec<i64>>,
    /// `MEAN`, `SUM`: whether the reduced axes stay as extent 1.
    pub keep_dims: Option<bool>,
    /// `CONCATENATION`: the axis.
    pub axis: Option<i64>,
    /// `STRIDED_SLICE`: begin, end and strides of every axis.
    pub begin: Option<Vec<i64>>,
    /// See [`Self::begin`].
    pub end: Option<Vec<i64>>,
    /// See [`Self::begin`].
    pub strides: Option<Vec<i64>>,
    /// `STRIDED_SLICE`: axes whose begin is ignored.
    pub begin_mask: Option<u32>,
    /// `STRIDED_SLICE`: axes whose end is ignored.
    pub end_mask: Option<u32>,
    /// `STRIDED_SLICE`: axes taken as one index and dropped.
    pub shrink_axis_mask: Option<u32>,
}

/// One operator.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Op {
    /// The TFLite builtin's name (`CONV_2D`).
    pub op: String,
    /// Its inputs: activations and weights.
    pub inputs: Vec<String>,
    /// Its one output.
    pub outputs: Vec<String>,
    /// Its options.
    pub options: Options,
}

impl Op {
    /// The name of the weight an input reference names, if it is one.
    #[must_use]
    pub fn weight(reference: &str) -> Option<&str> {
        reference.strip_prefix(WEIGHT)
    }

    /// The one output reference.
    #[must_use]
    pub fn out(&self) -> &str {
        self.outputs.first().map_or("", String::as_str)
    }
}

/// The `spec` of a MediaPipe face model's manifest.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphSpec {
    /// `tflite`.
    pub graph: String,
    /// `NHWC`.
    pub layout: String,
    /// The filter layout of each convolution kind.
    pub filter_layout: BTreeMap<String, String>,
    /// The member of the bundle the graph was read from.
    pub member: String,
    /// Its SHA-256.
    pub member_sha256: String,
    /// The graph's input.
    pub input: Port,
    /// The graph's outputs, in the order the converter keeps them.
    pub outputs: Vec<Port>,
    /// The operators in execution order.
    pub ops: Vec<Op>,
    /// The pixel scale folded into the first filter, for a model that reads pixels.
    #[serde(default)]
    pub normalize: Option<Fold>,
    /// The landmark indices the blendshape model reads.
    #[serde(default)]
    pub landmark_subset: Option<Vec<usize>>,
    /// Where the output names come from.
    #[serde(default)]
    pub names_source: Option<String>,
}

impl GraphSpec {
    /// How many operators read each activation reference, and one more for each output.
    #[must_use]
    pub fn uses(&self) -> BTreeMap<&str, usize> {
        let mut out: BTreeMap<&str, usize> = BTreeMap::new();
        for op in &self.ops {
            for input in &op.inputs {
                if Op::weight(input).is_none() {
                    *out.entry(input.as_str()).or_default() += 1;
                }
            }
        }
        for port in &self.outputs {
            *out.entry(port.reference.as_str()).or_default() += 1;
        }
        out
    }

    /// The names of the weights the operators read, each once.
    #[must_use]
    pub fn weight_names(&self) -> std::collections::BTreeSet<&str> {
        self.ops
            .iter()
            .flat_map(|op| op.inputs.iter())
            .filter_map(|r| Op::weight(r))
            .collect()
    }
}
