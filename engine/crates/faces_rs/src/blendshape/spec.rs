//! The blendshape model's graph, read from the manifest's `spec` and matched against the structure
//! this crate builds: the input normalisation (done on the host, [`super::points`]), two token-embedding
//! products and a learned token, mixer blocks (a layer norm, a product over the tokens between two
//! transposes, a layer norm, a product over the channels, each with its residual) and a head on the
//! learned token. Any other graph is a [`SpecError::NotBuilt`], never a guess.

use std::collections::BTreeMap;

use crate::SpecError;
use crate::graph::{GraphSpec, Op};
use crate::manifest::Manifest;
use crate::weights::{Checkpoint, TensorPlan};

/// The points the model reads.
pub const POINTS: usize = 146;

/// The layer-norm epsilon of the published model: a float16 constant, 17 * 2^-24.
pub const LAYER_NORM_EPS: f32 = 1.013_279e-6;

/// The factor the published model applies to its normalised points before the first product.
pub const INPUT_SCALE: f32 = 0.5;

/// A product `[n][1][1][k]` with its bias.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Product {
    /// The filter tensor.
    pub weight: String,
    /// The bias tensor.
    pub bias: String,
    /// Output channels and input channels.
    pub shape: (usize, usize),
}

/// One mixer block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// The gain of the layer norm before the token mixing.
    pub norm_tokens: String,
    /// The two products over the tokens (the first with a `ReLU`).
    pub tokens: [Product; 2],
    /// The gain of the layer norm before the channel mixing.
    pub norm_channels: String,
    /// The two products over the channels (the first with a `ReLU`).
    pub channels: [Product; 2],
}

/// The blendshape model's structure.
#[derive(Debug, Clone, PartialEq)]
pub struct BlendshapeSpec {
    /// The operator list.
    pub graph: GraphSpec,
    /// The shape of every weight tensor, from the manifest.
    pub shapes: BTreeMap<String, Vec<usize>>,
    /// The 52 score names in model order.
    pub names: Vec<String>,
    /// The tensor holding the input factor ([`INPUT_SCALE`]).
    pub scale: String,
    /// The tensor holding the layer-norm epsilon ([`LAYER_NORM_EPS`]).
    pub eps: String,
    /// The product over the 146 points (one row of x, one of y) into the embedding's tokens.
    pub points: Product,
    /// The product over x and y of every token into its channels.
    pub xy: Product,
    /// The learned token written before the embedding's.
    pub token: String,
    /// The mixer blocks.
    pub blocks: Vec<Block>,
    /// The head on the learned token.
    pub head: Product,
}

impl BlendshapeSpec {
    /// Tokens: the learned one and the embedding's.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.points.shape.0 + 1
    }

    /// Channels of a token.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.xy.shape.0
    }

    /// Reads the spec of a manifest and matches its graph.
    ///
    /// # Errors
    ///
    /// [`SpecError::UnknownArchitecture`] for another family, [`SpecError::Spec`] for a malformed or
    /// inconsistent attribute and [`SpecError::NotBuilt`] for a graph this crate does not build.
    pub fn from_manifest(manifest: &Manifest) -> Result<Self, SpecError> {
        let graph: GraphSpec = manifest.spec_of("blendshape_v2")?;
        let shapes: BTreeMap<String, Vec<usize>> = manifest
            .tensors
            .iter()
            .map(|(n, t)| (n.clone(), t.shape.clone()))
            .collect();
        check_ends(&graph, manifest)?;
        let mut m = Matcher {
            graph: &graph,
            shapes: &shapes,
            at: 0,
        };
        let parsed = m.structure()?;
        let wanted = graph.weight_names();
        if let Some(name) = shapes.keys().find(|n| !wanted.contains(n.as_str())) {
            return Err(SpecError::Spec(format!(
                "`{name}` is in the manifest but no operator reads it"
            )));
        }
        let names = manifest.class_names.clone();
        if names.len() != parsed.head.shape.0 {
            return Err(SpecError::Spec(format!(
                "{} score names for a head of {}",
                names.len(),
                parsed.head.shape.0
            )));
        }
        Ok(Self {
            graph,
            shapes,
            names,
            scale: parsed.scale,
            eps: parsed.eps,
            points: parsed.points,
            xy: parsed.xy,
            token: parsed.token,
            blocks: parsed.blocks,
            head: parsed.head,
        })
    }

    /// The checkpoint tensors the model needs, with their shapes.
    #[must_use]
    pub fn tensors(&self) -> Vec<TensorPlan> {
        tensors(self)
    }

    /// Fails unless the two constants the program takes as its own are the published model's.
    ///
    /// # Errors
    ///
    /// [`SpecError::NotBuilt`] naming the tensor and its value.
    pub fn check_constants(&self, ckpt: &Checkpoint) -> Result<(), SpecError> {
        for (name, want) in [(&self.scale, INPUT_SCALE), (&self.eps, LAYER_NORM_EPS)] {
            let got = ckpt.get(name).map_err(|e| SpecError::Spec(e.to_string()))?;
            if got != [want] {
                return Err(SpecError::NotBuilt(format!(
                    "`{name}` holds {got:?}, the program is built for {want}"
                )));
            }
        }
        Ok(())
    }
}

/// The checkpoint tensors the model of `spec` needs, with their shapes.
#[must_use]
pub fn tensors(spec: &BlendshapeSpec) -> Vec<TensorPlan> {
    spec.shapes
        .iter()
        .map(|(name, shape)| TensorPlan::new(name.clone(), shape))
        .collect()
}

fn check_ends(graph: &GraphSpec, manifest: &Manifest) -> Result<(), SpecError> {
    let bad = |reason: String| Err(SpecError::Spec(reason));
    if graph.graph != "tflite" || graph.layout != "NHWC" {
        return bad(format!("a {} graph in {}", graph.graph, graph.layout));
    }
    if graph.input.shape != [1, POINTS, 2] || manifest.input_shape != [POINTS, 2] {
        return bad(format!(
            "input {:?}, [1, {POINTS}, 2] expected",
            graph.input.shape
        ));
    }
    let [out] = &graph.outputs[..] else {
        return bad("the blendshape model has one output".into());
    };
    if out.name != "blendshapes" || out.shape.len() != 1 {
        return bad(format!("output {} of shape {:?}", out.name, out.shape));
    }
    let subset = graph.landmark_subset.as_deref().unwrap_or(&[]);
    if subset != super::points::LANDMARK_SUBSET || manifest.class_names.len() != out.shape[0] {
        return bad("the landmark subset or the score names do not fit the model".into());
    }
    Ok(())
}

/// A cursor over the operators that checks each against the structure.
struct Matcher<'a> {
    graph: &'a GraphSpec,
    shapes: &'a BTreeMap<String, Vec<usize>>,
    at: usize,
}

fn not_built(what: impl Into<String>) -> SpecError {
    SpecError::NotBuilt(what.into())
}

impl<'a> Matcher<'a> {
    fn peek(&self) -> Option<&'a Op> {
        self.graph.ops.get(self.at)
    }

    /// The next operator, which must be `name` and read `from` (an activation) first.
    fn take(&mut self, name: &str, from: Option<&str>) -> Result<&'a Op, SpecError> {
        let op = self
            .peek()
            .ok_or_else(|| not_built(format!("the graph ends before a {name}")))?;
        if op.op != name || from.is_some_and(|f| !op.inputs.iter().any(|i| i == f)) {
            return Err(not_built(format!(
                "operator {} is {} (reading {:?}), a {name} is expected",
                self.at, op.op, op.inputs
            )));
        }
        self.at += 1;
        Ok(op)
    }

    fn shape(&self, weight: &str) -> Result<&'a [usize], SpecError> {
        let name =
            Op::weight(weight).ok_or_else(|| not_built(format!("`{weight}` is no weight")))?;
        self.shapes
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| SpecError::Spec(format!("no tensor `{name}`")))
    }

    fn weight_name(op: &Op, slot: usize) -> Result<String, SpecError> {
        op.inputs
            .get(slot)
            .and_then(|r| Op::weight(r))
            .map(str::to_owned)
            .ok_or_else(|| not_built(format!("{} reads no weight in slot {slot}", op.op)))
    }

    /// A 1 x 1 convolution at stride 1 of `from`, with the fused activation `act`.
    fn product(&mut self, from: &str, act: &str) -> Result<(Product, &'a str), SpecError> {
        let op = self.take("CONV_2D", Some(from))?;
        let o = &op.options;
        if op.inputs[0] != from
            // a 1 x 1 window at stride 1 pads nothing, whichever the padding says
            || !matches!(o.padding.as_deref(), Some("VALID" | "SAME"))
            || o.stride != Some([1, 1])
            || o.dilation != Some([1, 1])
            || o.activation.as_deref() != Some(act)
        {
            return Err(not_built(format!(
                "operator {} is not a 1 x 1 convolution of {from} with activation {act}: {o:?}",
                self.at - 1
            )));
        }
        let [n, 1, 1, k] = self.shape(&op.inputs[1])?[..] else {
            return Err(not_built("a product whose filter is not [n, 1, 1, k]"));
        };
        let bias = Self::weight_name(op, 2)?;
        if self.shape(&op.inputs[2])? != [n] {
            return Err(SpecError::Spec(format!("bias `{bias}` is not [{n}]")));
        }
        let weight = Self::weight_name(op, 1)?;
        Ok((
            Product {
                weight,
                bias,
                shape: (n, k),
            },
            op.out(),
        ))
    }

    fn transpose(&mut self, from: &str) -> Result<&'a str, SpecError> {
        let op = self.take("TRANSPOSE", Some(from))?;
        if op.options.perm.as_deref() != Some(&[0, 1, 3, 2]) {
            return Err(not_built("a transpose of other axes than the last two"));
        }
        Ok(op.out())
    }

    /// The layer norm `(x - mean) * rsqrt(var + eps) * gain` as ten operators, over the channels.
    fn layer_norm(&mut self, x: &str) -> Result<(String, String, &'a str), SpecError> {
        let mean = self.take("MEAN", Some(x))?;
        let neg = self.take("NEG", Some(mean.out()))?;
        let sq = self.take("SQUARED_DIFFERENCE", Some(mean.out()))?;
        let var = self.take("MEAN", Some(sq.out()))?;
        let eps = self.take("ADD", Some(var.out()))?;
        let inv = self.take("RSQRT", Some(eps.out()))?;
        let scale = self.take("MUL", Some(inv.out()))?;
        let a = self.take("MUL", Some(scale.out()))?;
        let b = self.take("MUL", Some(scale.out()))?;
        let out = self.take("ADD", Some(a.out()))?;
        let axes_ok = [mean, var]
            .iter()
            .all(|m| m.options.axes.as_deref() == Some(&[3]) && m.options.keep_dims == Some(true));
        let wired = sq.inputs.first().map(String::as_str) == Some(x)
            && a.inputs.first().map(String::as_str) == Some(x)
            && b.inputs.first().map(String::as_str) == Some(neg.out())
            && out.inputs.get(1).map(String::as_str) == Some(b.out());
        if !(axes_ok && wired) {
            return Err(not_built(
                "a layer norm wired other than (x - mean) * rsqrt(var + eps) * gain",
            ));
        }
        let gain = Self::weight_name(scale, 1)?;
        let channels = self.shape(&scale.inputs[1])?;
        if channels.len() != 1 {
            return Err(not_built("a layer-norm gain that is not a vector"));
        }
        Ok((gain, Self::weight_name(eps, 1)?, out.out()))
    }

    fn residual(&mut self, a: &str, b: &str) -> Result<&'a str, SpecError> {
        let op = self.take("ADD", None)?;
        let ins: Vec<&str> = op.inputs.iter().map(String::as_str).collect();
        if ins != [a, b] && ins != [b, a] {
            return Err(not_built(
                "a residual add that is not of the block's input and output",
            ));
        }
        Ok(op.out())
    }
}

/// What the matcher found.
struct Parsed {
    scale: String,
    eps: String,
    points: Product,
    xy: Product,
    token: String,
    blocks: Vec<Block>,
    head: Product,
}

impl<'a> Matcher<'a> {
    /// The host-side normalisation, the embedding, the blocks and the head, in the order of the graph.
    fn structure(&mut self) -> Result<Parsed, SpecError> {
        let mut at = self.graph.input.reference.as_str();
        for name in [
            "MEAN",
            "SUB",
            "MUL",
            "SUM",
            "SQRT",
            "MEAN",
            "DIV",
            "RESHAPE",
            "STRIDED_SLICE",
        ] {
            at = self.take(name, Some(at))?.out();
        }
        let mul = self.take("MUL", Some(at))?;
        let scale = Self::weight_name(mul, 1)?;
        self.scalar(&mul.inputs[1])?;
        let t = self.transpose(mul.out())?;
        let (points, out) = self.product(t, "NONE")?;
        let t = self.transpose(out)?;
        let (xy, out) = self.product(t, "NONE")?;
        let cat = self.take("CONCATENATION", Some(out))?;
        let token = Self::weight_name(cat, 0)?;
        if cat.options.axis != Some(-2) || cat.inputs.len() != 2 || cat.inputs[1] != out {
            return Err(not_built(
                "a concatenation that is not the learned token before the embedding",
            ));
        }
        let (d1, c) = (points.shape.0, xy.shape.0);
        if points.shape.1 != POINTS
            || xy.shape.1 != 2
            || self.shape(&cat.inputs[0])? != [1, 1, 1, c]
        {
            return Err(SpecError::Spec(format!(
                "an embedding of {:?} then {:?} for {POINTS} points and a token of {c} channels",
                points.shape, xy.shape
            )));
        }
        let mut x = cat.out();
        let (mut blocks, mut eps) = (Vec::new(), None::<String>);
        while self.peek().is_some_and(|o| o.op == "MEAN") {
            let (block, next, names) = self.block(x, d1 + 1, c)?;
            if eps.get_or_insert_with(|| names[0].clone()) != &names[0] || names[0] != names[1] {
                return Err(not_built("layer norms with different epsilons"));
            }
            blocks.push(block);
            x = next;
        }
        let head = self.head(x, c)?;
        let eps = eps.ok_or_else(|| not_built("a mixer with no blocks"))?;
        self.scalar(&format!("{}{eps}", crate::graph::WEIGHT))?;
        if self.peek().is_some() {
            return Err(not_built("operators after the head"));
        }
        Ok(Parsed {
            scale,
            eps,
            points,
            xy,
            token,
            blocks,
            head,
        })
    }

    fn scalar(&self, weight: &str) -> Result<(), SpecError> {
        if self.shape(weight)? == [1] {
            Ok(())
        } else {
            Err(not_built(format!("`{weight}` is not a one-value constant")))
        }
    }

    /// One mixer block over `tokens` tokens of `c` channels: its description, its output and the epsilon
    /// tensors of its two layer norms.
    fn block(
        &mut self,
        x: &str,
        tokens: usize,
        c: usize,
    ) -> Result<(Block, &'a str, [String; 2]), SpecError> {
        let (g1, eps1, a) = self.layer_norm(x)?;
        let t = self.transpose(a)?;
        let (m1, h) = self.product(t, "RELU")?;
        let (m2, o) = self.product(h, "NONE")?;
        let t = self.transpose(o)?;
        let mid = self.residual(t, x)?;
        let (g2, eps2, b) = self.layer_norm(mid)?;
        let (c1, h) = self.product(b, "RELU")?;
        let (c2, o) = self.product(h, "NONE")?;
        let out = self.residual(o, mid)?;
        let fits = m1.shape.1 == tokens
            && m2.shape == (tokens, m1.shape.0)
            && c1.shape.1 == c
            && c2.shape == (c, c1.shape.0);
        if !fits || self.shape(&format!("w:{g1}"))? != [c] || self.shape(&format!("w:{g2}"))? != [c]
        {
            return Err(SpecError::Spec(
                "a mixer block whose products do not fit its tokens and channels".into(),
            ));
        }
        let block = Block {
            norm_tokens: g1,
            tokens: [m1, m2],
            norm_channels: g2,
            channels: [c1, c2],
        };
        Ok((block, out, [eps1, eps2]))
    }

    /// The learned token (two slices) and the product of the head with its sigmoid.
    fn head(&mut self, x: &str, c: usize) -> Result<Product, SpecError> {
        let first = self.take("STRIDED_SLICE", Some(x))?;
        let token = self.take("STRIDED_SLICE", Some(first.out()))?;
        let (head, out) = self.product(token.out(), "NONE")?;
        let sig = self.take("LOGISTIC", Some(out))?;
        let flat = self.take("RESHAPE", Some(sig.out()))?;
        let last = self.take("STRIDED_SLICE", Some(flat.out()))?;
        if head.shape.1 != c || last.out() != self.graph.outputs[0].reference {
            return Err(SpecError::Spec(
                "a head that does not read the learned token into the output".into(),
            ));
        }
        Ok(head)
    }
}
