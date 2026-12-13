//! The lowering of the landmarker's operator list to a `gpu_nn` program (see the module docs of
//! [`super`] for the turned crop).
//!
//! Operator by operator, with the fusions the structure allows and nothing else:
//!
//! - `CONV_2D` of the input is the first layer (`FirstConv`, the pixels read as `v / 255`, so the
//!   weights are the file's times 255: the converter folded the model's own `1 / 255` into the filter);
//! - a `CONV_2D` followed by the `ADD` that is its only reader is one convolution with the `ADD`'s other
//!   operand as its residual (`act` is none, so `act(sum + bias) + residual` is the sum);
//! - the `PAD` of channels ahead of that `ADD` (the shortcut of a block that widens) splits the
//!   convolution in two over disjoint channel ranges of one buffer: the first channels with the pooled
//!   map as residual, the rest without;
//! - `PRELU` is the in-place step on the map of its only reader;
//! - the two convolutions that read the last map whole are products over it (`MapLinear`), each into
//!   its own part of the output row that starts and ends on 16 bytes ([`super::PRESENCE_CHANNEL`]).

use std::collections::{BTreeMap, HashMap};

use gpu_nn::net::faces::MapLinear;
use gpu_nn::net::{Conv, ConvKind, FirstConv, Step, View, Window};
use gpu_nn::shape::{Activation, WindowMode};

use super::TURNED;
use super::mesh::{OUTPUT_CHANNELS, PRESENCE_CHANNEL};
use super::spec::FacemeshSpec;
use crate::SpecError;
use crate::builder::{Builder, Lowered, Map, padded};
use crate::graph::{Op, Options};
use crate::recipe::{Factor, Ohwi, Recipe};
use crate::reference::tflite::axis_padding;

/// The factor of the first filter: the file's filter reads pixels 0 to 255, `FirstConv` reads `v / 255`.
const FIRST_SCALE: f64 = 255.0;

fn not_built(what: impl Into<String>) -> SpecError {
    SpecError::NotBuilt(what.into())
}

fn spec_err(what: impl Into<String>) -> SpecError {
    SpecError::Spec(what.into())
}

/// A value of the network: a map, or a map with zero channels after it (a `PAD` of channels).
#[derive(Debug, Clone, Copy)]
enum Val {
    Map(Map),
    Padded(Map, usize),
}

/// The geometry of one convolution or pool.
#[derive(Debug, Clone, Copy)]
struct Geometry {
    out: (usize, usize),
    pad: usize,
}

struct Lower<'a> {
    spec: &'a FacemeshSpec,
    b: Builder,
    vals: HashMap<&'a str, Val>,
    uses: BTreeMap<&'a str, usize>,
    out: Option<View>,
}

/// Lowers the landmarker for the crop size of its spec.
///
/// # Errors
///
/// [`SpecError::NotBuilt`] for an operator, a fusion or a padding this lowering does not build,
/// [`SpecError::Spec`] for tensors that do not fit the graph.
pub fn lower(spec: &FacemeshSpec) -> Result<Lowered, SpecError> {
    let side = spec.side;
    let mut l = Lower {
        spec,
        b: Builder::default(),
        vals: HashMap::new(),
        uses: spec.graph.uses(),
        out: None,
    };
    let mut i = 0;
    while i < spec.graph.ops.len() {
        i += l.step(i)?;
    }
    let out = l.out.ok_or_else(|| spec_err("no head was lowered"))?;
    Ok(l.b.finish((side, side), out.buf))
}

impl<'a> Lower<'a> {
    fn op(&self, i: usize) -> &'a Op {
        &self.spec.graph.ops[i]
    }

    fn step(&mut self, i: usize) -> Result<usize, SpecError> {
        let op = self.op(i);
        match op.op.as_str() {
            "CONV_2D" => self.conv(i),
            "DEPTHWISE_CONV_2D" => self.depthwise(op).map(|()| 1),
            "PRELU" => self.prelu(op).map(|()| 1),
            "MAX_POOL_2D" => self.pool(op).map(|()| 1),
            "PAD" => self.pad(op).map(|()| 1),
            other => Err(not_built(format!(
                "the landmarker operator {other} (operator {i})"
            ))),
        }
    }

    fn shape(&self, weight: &str) -> Result<&'a [usize], SpecError> {
        let name =
            Op::weight(weight).ok_or_else(|| spec_err(format!("`{weight}` is no weight")))?;
        self.spec
            .shapes
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| spec_err(format!("no tensor `{name}`")))
    }

    fn value(&self, reference: &str) -> Result<Val, SpecError> {
        self.vals
            .get(reference)
            .copied()
            .ok_or_else(|| spec_err(format!("`{reference}` is read before it is made")))
    }

    fn map(&self, reference: &str) -> Result<Map, SpecError> {
        match self.value(reference)? {
            Val::Map(m) => Ok(m),
            Val::Padded(..) => Err(not_built(
                "a channel-padded map read by anything but an add",
            )),
        }
    }

    fn sole_reader(&self, reference: &str) -> Result<(), SpecError> {
        if self.uses.get(reference) == Some(&1) {
            Ok(())
        } else {
            Err(not_built(format!(
                "`{reference}` is changed in place but read more than once"
            )))
        }
    }

    fn is_output(&self, reference: &str) -> bool {
        self.spec
            .graph
            .outputs
            .iter()
            .any(|o| o.reference == reference)
    }

    /// The padding of one convolution or pool of kernel `k`; `first` allows the one asymmetric `SAME`
    /// of the network's first layer, which the turned crop makes symmetric.
    fn geometry(
        size: (usize, usize),
        (k, stride, padding): (usize, usize, &str),
        first: bool,
    ) -> Result<Geometry, SpecError> {
        let (oh, top, bottom) = axis_padding(size.0, (k, stride), padding)?;
        let (ow, left, right) = axis_padding(size.1, (k, stride), padding)?;
        if padding == "VALID"
            && k > 1
            && (!(size.0 - k).is_multiple_of(stride) || !(size.1 - k).is_multiple_of(stride))
        {
            return Err(not_built("a VALID window that does not tile its map"));
        }
        let axis = |size: usize, out: usize, (before, after): (usize, usize)| {
            if before == after {
                Some(before)
            } else if first && before < after && (out - 1) * stride + k <= size + after {
                // the turned input is padded `after` in front and `before` behind; its last window
                // ends inside the map, so the symmetric pad `after` reads the same cells
                Some(after)
            } else {
                None
            }
        };
        match (
            axis(size.0, oh, (top, bottom)),
            axis(size.1, ow, (left, right)),
        ) {
            (Some(h), Some(w)) if h == w => Ok(Geometry {
                out: (oh, ow),
                pad: h,
            }),
            _ => Err(not_built(
                "a SAME padding that is asymmetric anywhere but the first layer",
            )),
        }
    }

    fn conv_shape(&self, op: &Op) -> Result<(usize, usize, usize), SpecError> {
        let [oc, kh, kw, ic] = self.shape(&op.inputs[1])?[..] else {
            return Err(spec_err("a convolution filter is OHWI"));
        };
        if kh != kw {
            return Err(not_built("a convolution with a kernel that is not square"));
        }
        Ok((oc, kh, ic))
    }

    fn conv(&mut self, i: usize) -> Result<usize, SpecError> {
        let op = self.op(i);
        check_conv_options(&op.options)?;
        if op.inputs[0] == self.spec.graph.input.reference {
            return self.first(op).map(|()| 1);
        }
        let src = self.map(&op.inputs[0])?;
        let (oc, k, ic) = self.conv_shape(op)?;
        if ic != src.real {
            return Err(spec_err(format!(
                "a {ic}-channel filter reads {} channels",
                src.real
            )));
        }
        if self.is_output(op.out()) {
            return self.head(op, src).map(|()| 1);
        }
        let (stride, padding) = stride_padding(&op.options)?;
        let geo = Self::geometry(src.hw, (k, stride, padding), false)?;
        let fused = self.fused_add(i);
        let (dst_ref, residual) = match fused {
            Some((add, other)) => (add.out(), Some(self.value(other)?)),
            None => (op.out(), None),
        };
        let dst = self.b.map(geo.out, oc);
        self.emit_conv(op, (src, dst), (k, stride, geo.pad), residual)?;
        self.vals.insert(dst_ref, Val::Map(dst));
        Ok(1 + usize::from(fused.is_some()))
    }

    /// The `ADD` that follows operator `i` and is the only reader of its output, with its other operand.
    fn fused_add(&self, i: usize) -> Option<(&'a Op, &'a str)> {
        let op = self.op(i);
        let next = self.spec.graph.ops.get(i + 1)?;
        let plain = next.options.activation.as_deref().unwrap_or("NONE") == "NONE";
        if next.op != "ADD" || !plain || self.uses.get(op.out()) != Some(&1) {
            return None;
        }
        let [a, b] = &next.inputs[..] else {
            return None;
        };
        let other = if a == op.out() { b } else { a };
        (a == op.out() || b == op.out()).then_some((next, other.as_str()))
    }

    fn first(&mut self, op: &'a Op) -> Result<(), SpecError> {
        let fold = self
            .spec
            .graph
            .normalize
            .as_ref()
            .ok_or_else(|| not_built("a landmarker with no pixel scale record"))?;
        let name = Op::weight(&op.inputs[1]).unwrap_or("");
        if fold.folded_into != name
            || fold
                .input_range
                .iter()
                .zip([0.0, 255.0])
                .any(|(a, b)| (a - b).abs() > 1e-9)
        {
            return Err(not_built(format!(
                "a pixel scale folded into `{}` for the range {:?}, the first filter `{name}` reading 0 to 255 is built",
                fold.folded_into, fold.input_range
            )));
        }
        let (oc, k, ic) = self.conv_shape(op)?;
        let (stride, padding) = stride_padding(&op.options)?;
        let side = self.spec.side;
        let geo = Self::geometry((side, side), (k, stride, padding), true)?;
        if ic != 3 || self.uses.get(op.out()) != Some(&1) {
            return Err(not_built(
                "a first layer that does not read three planes into one reader",
            ));
        }
        let dst = self.b.map(geo.out, oc);
        let wc = 3_usize.next_multiple_of(8);
        let weight = self.b.weight(
            Recipe::Ohwi(Ohwi {
                name: name.to_owned(),
                rows: (0, oc),
                k,
                ic: 3,
                wc,
                out_rows: dst.view.c,
                turn: TURNED && k > 1,
                scale: Factor::new(FIRST_SCALE),
            }),
            dst.view.c * k * k * wc,
        );
        let bias = self.bias(op, 0, oc, dst.view.c);
        self.b.push(Step::First(FirstConv {
            dst: dst.view,
            weight,
            bias,
            wc,
            k,
            stride,
            pad: geo.pad,
            act: Activation::None,
            centred: false,
            in_hw: (side, side),
        }));
        self.vals.insert(op.out(), Val::Map(dst));
        Ok(())
    }

    fn bias(&mut self, op: &Op, first: usize, len: usize, rows: usize) -> gpu_nn::net::WeightId {
        let name = Op::weight(&op.inputs[2]).unwrap_or("").to_owned();
        self.b.weight(
            Recipe::Slice {
                name,
                first,
                len,
                rows,
            },
            rows,
        )
    }

    fn emit_conv(
        &mut self,
        op: &Op,
        (src, dst): (Map, Map),
        (k, stride, pad): (usize, usize, usize),
        residual: Option<Val>,
    ) -> Result<(), SpecError> {
        let oc = dst.real;
        let geo = (k, stride, pad);
        match residual {
            None => self.dense(op, (src, dst.view), (0, oc), geo, None),
            Some(Val::Map(r)) => {
                if r.hw != dst.hw || r.view.c != dst.view.c {
                    return Err(spec_err("a residual of another shape than the convolution"));
                }
                self.dense(op, (src, dst.view), (0, oc), geo, Some(r.view));
            }
            Some(Val::Padded(pooled, full)) => {
                let c0 = pooled.real;
                if full != oc || c0 % 8 != 0 || oc % 8 != 0 || pooled.hw != dst.hw || c0 >= oc {
                    return Err(not_built(
                        "a channel pad that does not split the convolution on whole eight-channel rows",
                    ));
                }
                let range = |from: usize, c: usize| View {
                    c_off: dst.view.c_off + from,
                    c,
                    ..dst.view
                };
                self.dense(op, (src, range(0, c0)), (0, c0), geo, Some(pooled.view));
                self.dense(op, (src, range(c0, oc - c0)), (c0, oc - c0), geo, None);
            }
        }
        Ok(())
    }

    fn dense(
        &mut self,
        op: &Op,
        (src, dst): (Map, View),
        rows: (usize, usize),
        (k, stride, pad): (usize, usize, usize),
        residual: Option<View>,
    ) {
        let wc = padded(src.view.c);
        let weight = self.b.weight(
            Recipe::Ohwi(Ohwi {
                name: Op::weight(&op.inputs[1]).unwrap_or("").to_owned(),
                rows,
                k,
                ic: src.real,
                wc,
                out_rows: dst.c,
                turn: TURNED && k > 1,
                scale: Factor::ONE,
            }),
            dst.c * k * k * wc,
        );
        let bias = self.bias(op, rows.0, rows.1, dst.c);
        self.b.push(Step::Conv(Conv {
            kind: ConvKind::Dense,
            src: src.view,
            dst,
            residual,
            weight,
            bias,
            wc,
            k,
            stride,
            pad,
            act: Activation::None,
            in_hw: src.hw,
        }));
    }

    fn depthwise(&mut self, op: &'a Op) -> Result<(), SpecError> {
        let src = self.map(&op.inputs[0])?;
        let [_, k, kw, c] = self.shape(&op.inputs[1])?[..] else {
            return Err(spec_err("a depthwise filter is 1HWO"));
        };
        let (stride, padding) = stride_padding(&op.options)?;
        if k != kw || c != src.real || src.view.c != c || op.options.depth_multiplier != Some(1) {
            return Err(not_built(
                "a depthwise convolution that is not square, of multiplier 1 over whole eight-channel rows",
            ));
        }
        let geo = Self::geometry(src.hw, (k, stride, padding), false)?;
        let dst = self.b.map(geo.out, c);
        let weight = self.b.weight(
            Recipe::Depth {
                name: Op::weight(&op.inputs[1]).unwrap_or("").to_owned(),
                k,
                c,
                turn: TURNED && k > 1,
            },
            k * k * c,
        );
        let bias = self.bias(op, 0, c, c);
        self.b.push(Step::Conv(Conv {
            kind: ConvKind::Depthwise,
            src: src.view,
            dst: dst.view,
            residual: None,
            weight,
            bias,
            wc: c,
            k,
            stride,
            pad: geo.pad,
            act: Activation::None,
            in_hw: src.hw,
        }));
        self.vals.insert(op.out(), Val::Map(dst));
        Ok(())
    }

    fn prelu(&mut self, op: &'a Op) -> Result<(), SpecError> {
        let x = self.map(&op.inputs[0])?;
        self.sole_reader(&op.inputs[0])?;
        let name = Op::weight(&op.inputs[1]).unwrap_or("");
        if self.shape(&op.inputs[1])? != [1, 1, x.real] {
            return Err(spec_err(format!(
                "PReLU slopes of {name} for {} channels",
                x.real
            )));
        }
        self.b.prelu(name, x);
        self.vals.insert(op.out(), Val::Map(x));
        Ok(())
    }

    fn pool(&mut self, op: &'a Op) -> Result<(), SpecError> {
        let x = self.map(&op.inputs[0])?;
        let o = &op.options;
        if o.filter != Some([2, 2])
            || o.stride != Some([2, 2])
            || o.padding.as_deref() != Some("VALID")
        {
            return Err(not_built(
                "a pool that is not 2 x 2 at stride 2 without padding",
            ));
        }
        let geo = Self::geometry(x.hw, (2, 2, "VALID"), false)?;
        let dst = self.b.map(geo.out, x.real);
        self.b.push(Step::Window(Window {
            mode: WindowMode::Max,
            src: x.view,
            dst: dst.view,
            in_hw: x.hw,
            window: (2, 2),
            stride: (2, 2),
            pad_end: (0, 0),
        }));
        self.vals.insert(op.out(), Val::Map(dst));
        Ok(())
    }

    fn pad(&mut self, op: &'a Op) -> Result<(), SpecError> {
        let x = self.map(&op.inputs[0])?;
        self.sole_reader(&op.inputs[0])?;
        let paddings = op.options.paddings.as_deref().unwrap_or(&[]);
        let [[0, 0], [0, 0], [0, 0], [0, extra]] = paddings[..] else {
            return Err(not_built("a PAD of anything but trailing channels"));
        };
        self.vals.insert(op.out(), Val::Padded(x, x.real + extra));
        Ok(())
    }

    /// A convolution whose kernel is the whole last map: one product over it, into its channels of the
    /// output row.
    fn head(&mut self, op: &'a Op, src: Map) -> Result<(), SpecError> {
        let (n, k, _) = self.conv_shape(op)?;
        if src.hw != (k, k)
            || src.view.c != src.real
            || op.options.padding.as_deref() != Some("VALID")
        {
            return Err(not_built(
                "a head that does not read a whole square map of whole eight-channel rows",
            ));
        }
        let row = *self
            .out
            .get_or_insert_with(|| self.b.buffer(1, OUTPUT_CHANNELS));
        // Each head is a product into its own 16-byte part of the row (`PRESENCE_CHANNEL`), and
        // writes the whole part: its weight and bias rows past the head's own are zeros.
        let (first, width) = self
            .spec
            .graph
            .outputs
            .iter()
            .find(|o| o.reference == op.out())
            .map_or((0, PRESENCE_CHANNEL), |o| {
                if o.name == "face_landmarks" {
                    (0, PRESENCE_CHANNEL)
                } else {
                    (PRESENCE_CHANNEL, OUTPUT_CHANNELS - PRESENCE_CHANNEL)
                }
            });
        if n > width {
            return Err(spec_err(format!(
                "a head of {n} values for {width} channels of the output row"
            )));
        }
        let dst = View {
            c_off: first,
            c: width,
            ..row
        };
        let weight = self.b.weight(
            Recipe::Ohwi(Ohwi {
                name: Op::weight(&op.inputs[1]).unwrap_or("").to_owned(),
                rows: (0, n),
                k,
                ic: src.real,
                wc: src.real,
                out_rows: width,
                turn: TURNED && k > 1,
                scale: Factor::ONE,
            }),
            width * k * k * src.real,
        );
        let bias = self.bias(op, 0, n, width);
        self.b.push(Step::MapLinear(MapLinear {
            src: src.view,
            dst,
            hw: src.hw,
            weight,
            bias,
        }));
        Ok(())
    }
}

fn stride_padding(o: &Options) -> Result<(usize, &str), SpecError> {
    match (o.stride, o.padding.as_deref()) {
        (Some([sh, sw]), Some(p)) if sh == sw => Ok((sh, p)),
        _ => Err(not_built("a convolution with unequal strides")),
    }
}

fn check_conv_options(o: &Options) -> Result<(), SpecError> {
    if o.dilation.is_some_and(|d| d != [1, 1])
        || o.activation.as_deref().is_some_and(|a| a != "NONE")
    {
        return Err(not_built(
            "a dilated convolution or one with a fused activation",
        ));
    }
    Ok(())
}
