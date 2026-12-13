//! The reference of the MediaPipe face models: the manifest's operator list run in `f64` with the
//! semantics of TFLite's builtin operators (`tensorflow/lite/kernels/{conv,depthwise_conv,pooling,
//! reduce,strided_slice}.cc`, `padding.h` `ComputePaddingHeightWidth`), over single images of the
//! source layout (NHWC, `SAME` padding with the extra row or column at the end).
//!
//! It shares nothing with the lowering (no `gpu_nn` step, no recipe, no flip of the kernels): a lowered
//! program that equals it at the outputs is a program that computes the source graph, asymmetric
//! padding included.

use std::collections::BTreeMap;

use crate::SpecError;
use crate::graph::{GraphSpec, Op, Options};

/// A tensor of `f64`, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    /// The extent of every axis.
    pub shape: Vec<usize>,
    /// The values.
    pub data: Vec<f64>,
}

impl Tensor {
    /// A tensor of `data` (the product of `shape` values).
    ///
    /// # Panics
    ///
    /// When the count is not the product of the shape.
    #[must_use]
    pub fn new(shape: Vec<usize>, data: Vec<f64>) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "shape {shape:?}"
        );
        Self { shape, data }
    }

    /// A tensor of `f32` values.
    #[must_use]
    pub fn from_f32(shape: Vec<usize>, data: &[f32]) -> Self {
        Self::new(shape, data.iter().map(|v| f64::from(*v)).collect())
    }

    fn strides(&self) -> Vec<usize> {
        let mut out = vec![1; self.shape.len()];
        for i in (0..self.shape.len().saturating_sub(1)).rev() {
            out[i] = out[i + 1] * self.shape[i + 1];
        }
        out
    }
}

/// The weights of a graph by name.
pub type Weights = BTreeMap<String, Tensor>;

fn bad(reason: String) -> SpecError {
    SpecError::Spec(reason)
}

/// `(out, before, after)` of one axis (`ComputePaddingHeightWidth`).
///
/// # Errors
///
/// [`SpecError::Spec`] for another padding than `SAME` or `VALID`.
pub fn axis_padding(
    size: usize,
    (k, stride): (usize, usize),
    padding: &str,
) -> Result<(usize, usize, usize), SpecError> {
    match padding {
        "SAME" => {
            let out = size.div_ceil(stride);
            let total = ((out - 1) * stride + k).saturating_sub(size);
            Ok((out, total / 2, total - total / 2))
        }
        "VALID" => Ok(((size - k) / stride + 1, 0, 0)),
        other => Err(bad(format!("padding {other}"))),
    }
}

fn activate(mut t: Tensor, name: Option<&str>) -> Result<Tensor, SpecError> {
    match name.unwrap_or("NONE") {
        "NONE" => {}
        "RELU" => t.data.iter_mut().for_each(|v| *v = v.max(0.0)),
        other => return Err(bad(format!("fused activation {other}"))),
    }
    Ok(t)
}

/// A windowed reduction over NHWC: `taps` of the kernel, the padded cells skipped.
fn window(
    x: &Tensor,
    k: [usize; 2],
    options: &Options,
    mut visit: impl FnMut(usize, usize, usize, usize, usize, usize, f64),
) -> Result<(usize, usize), SpecError> {
    let [sh, sw] = options.stride.ok_or_else(|| bad("no stride".into()))?;
    let padding = options
        .padding
        .as_deref()
        .ok_or_else(|| bad("no padding".into()))?;
    let [n, h, w, c] = x.shape[..] else {
        return Err(bad("a windowed op reads NHWC".into()));
    };
    let (oh, top, _) = axis_padding(h, (k[0], sh), padding)?;
    let (ow, left, _) = axis_padding(w, (k[1], sw), padding)?;
    for b in 0..n {
        for oy in 0..oh {
            for ox in 0..ow {
                for ky in 0..k[0] {
                    for kx in 0..k[1] {
                        let (Some(iy), Some(ix)) = (
                            (oy * sh + ky).checked_sub(top),
                            (ox * sw + kx).checked_sub(left),
                        ) else {
                            continue;
                        };
                        if iy >= h || ix >= w {
                            continue;
                        }
                        for ch in 0..c {
                            let at = ((b * h + iy) * w + ix) * c + ch;
                            visit(b, oy * ow + ox, ky * k[1] + kx, ch, oh * ow, at, x.data[at]);
                        }
                    }
                }
            }
        }
    }
    Ok((oh, ow))
}

fn conv(a: &[&Tensor], op: &Op) -> Result<Tensor, SpecError> {
    let [x, w, bias] = a else {
        return Err(bad("CONV_2D reads input, filter and bias".into()));
    };
    let [oc, kh, kw, ic] = w.shape[..] else {
        return Err(bad("a CONV_2D filter is OHWI".into()));
    };
    if x.shape.last() != Some(&ic) {
        return Err(bad(format!("a {ic}-channel filter on {:?}", x.shape)));
    }
    let [n, h, wd, _] = x.shape[..] else {
        return Err(bad("CONV_2D reads NHWC".into()));
    };
    let [sh, sw] = op.options.stride.unwrap_or([1, 1]);
    let (oh, _, _) = axis_padding(h, (kh, sh), pad(op)?)?;
    let (ow, _, _) = axis_padding(wd, (kw, sw), pad(op)?)?;
    let mut out = vec![0.0; n * oh * ow * oc];
    window(x, [kh, kw], &op.options, |b, pix, tap, ch, _, _, v| {
        for o in 0..oc {
            out[(b * oh * ow + pix) * oc + o] += v * w.data[(o * kh * kw + tap) * ic + ch];
        }
    })?;
    for (i, v) in out.iter_mut().enumerate() {
        *v += bias.data[i % oc];
    }
    activate(
        Tensor::new(vec![n, oh, ow, oc], out),
        op.options.activation.as_deref(),
    )
}

fn pad(op: &Op) -> Result<&str, SpecError> {
    op.options
        .padding
        .as_deref()
        .ok_or_else(|| bad("no padding".into()))
}

fn depthwise(a: &[&Tensor], op: &Op) -> Result<Tensor, SpecError> {
    let [x, w, bias] = a else {
        return Err(bad("DEPTHWISE_CONV_2D reads input, filter and bias".into()));
    };
    let c = x.shape.last().copied().unwrap_or(0);
    let [_, kh, kw, oc] = w.shape[..] else {
        return Err(bad("a depthwise filter is 1HWO".into()));
    };
    let m = op.options.depth_multiplier.unwrap_or(1);
    if oc != c * m {
        return Err(bad(format!("a depthwise filter of {oc} for {c} x {m}")));
    }
    let [n, h, wd, _] = x.shape[..] else {
        return Err(bad("DEPTHWISE_CONV_2D reads NHWC".into()));
    };
    let [sh, sw] = op.options.stride.unwrap_or([1, 1]);
    let (oh, _, _) = axis_padding(h, (kh, sh), pad(op)?)?;
    let (ow, _, _) = axis_padding(wd, (kw, sw), pad(op)?)?;
    let mut out = vec![0.0; n * oh * ow * oc];
    window(x, [kh, kw], &op.options, |b, pix, tap, ch, _, _, v| {
        for j in 0..m {
            out[(b * oh * ow + pix) * oc + ch * m + j] += v * w.data[tap * oc + ch * m + j];
        }
    })?;
    for (i, v) in out.iter_mut().enumerate() {
        *v += bias.data[i % oc];
    }
    activate(
        Tensor::new(vec![n, oh, ow, oc], out),
        op.options.activation.as_deref(),
    )
}

fn max_pool(x: &Tensor, op: &Op) -> Result<Tensor, SpecError> {
    let f = op.options.filter.ok_or_else(|| bad("no filter".into()))?;
    let [fh0, fw0] = f;
    let [n, h, w, c] = x.shape[..] else {
        return Err(bad("MAX_POOL_2D reads NHWC".into()));
    };
    let [sh, sw] = op.options.stride.unwrap_or([1, 1]);
    let (oh, _, _) = axis_padding(h, (fh0, sh), pad(op)?)?;
    let (ow, _, _) = axis_padding(w, (fw0, sw), pad(op)?)?;
    let mut best = vec![f64::NEG_INFINITY; n * oh * ow * c];
    window(x, f, &op.options, |b, pix, _, ch, _, _, v| {
        let e = &mut best[(b * oh * ow + pix) * c + ch];
        *e = e.max(v);
    })?;
    activate(
        Tensor::new(vec![n, oh, ow, c], best),
        op.options.activation.as_deref(),
    )
}

/// The broadcast of two shapes, `NumPy`'s rule (which `TFLite`'s binary ops follow).
/// The two lifted shapes and their broadcast.
type Broadcast = (Vec<usize>, Vec<usize>, Vec<usize>);

fn broadcast(a: &Tensor, b: &Tensor) -> Result<Broadcast, SpecError> {
    let rank = a.shape.len().max(b.shape.len());
    let lift = |t: &Tensor| {
        let mut s = vec![1; rank - t.shape.len()];
        s.extend(&t.shape);
        s
    };
    let (sa, sb) = (lift(a), lift(b));
    let mut out = Vec::new();
    for (x, y) in sa.iter().zip(&sb) {
        if x != y && *x != 1 && *y != 1 {
            return Err(bad(format!(
                "shapes {:?} and {:?} do not broadcast",
                a.shape, b.shape
            )));
        }
        out.push(*x.max(y));
    }
    Ok((sa, sb, out))
}

fn index_in(shape: &[usize], out: &[usize], mut flat: usize) -> usize {
    let mut at = 0;
    let mut stride = 1;
    for (e, o) in shape.iter().zip(out).rev() {
        let i = flat % o;
        flat /= o;
        if *e != 1 {
            at += i * stride;
        }
        stride *= e;
    }
    at
}

fn binary(a: &Tensor, b: &Tensor, f: impl Fn(f64, f64) -> f64) -> Result<Tensor, SpecError> {
    let (sa, sb, out) = broadcast(a, b)?;
    let n: usize = out.iter().product();
    let data = (0..n)
        .map(|i| {
            f(
                a.data[index_in(&sa, &out, i)],
                b.data[index_in(&sb, &out, i)],
            )
        })
        .collect();
    Ok(Tensor::new(out, data))
}

fn reduce(x: &Tensor, op: &Op, mean: bool) -> Result<Tensor, SpecError> {
    let rank = x.shape.len() as i64;
    let axes: Vec<usize> = op
        .options
        .axes
        .as_ref()
        .ok_or_else(|| bad("no axes".into()))?
        .iter()
        .map(|a| a.rem_euclid(rank) as usize)
        .collect();
    let keep = op.options.keep_dims.unwrap_or(false);
    let kept: Vec<usize> = (0..x.shape.len())
        .map(|i| if axes.contains(&i) { 1 } else { x.shape[i] })
        .collect();
    let n: usize = kept.iter().product();
    let count: usize = axes.iter().map(|a| x.shape[*a]).product();
    let mut out = vec![0.0; n];
    for (i, v) in x.data.iter().enumerate() {
        out[index_in(&kept, &x.shape, i)] += v;
    }
    if mean {
        for v in &mut out {
            *v /= count as f64;
        }
    }
    let shape = if keep {
        kept
    } else {
        (0..x.shape.len())
            .filter(|i| !axes.contains(i))
            .map(|i| x.shape[i])
            .collect()
    };
    Ok(Tensor::new(shape, out))
}

fn transpose(x: &Tensor, perm: &[usize]) -> Tensor {
    let shape: Vec<usize> = perm.iter().map(|p| x.shape[*p]).collect();
    let src = x.strides();
    let mut data = Vec::with_capacity(x.data.len());
    let mut at = vec![0; shape.len()];
    for _ in 0..x.data.len() {
        data.push(x.data[at.iter().zip(perm).map(|(i, p)| i * src[*p]).sum::<usize>()]);
        for d in (0..shape.len()).rev() {
            at[d] += 1;
            if at[d] < shape[d] {
                break;
            }
            at[d] = 0;
        }
    }
    Tensor::new(shape, data)
}

fn concat(parts: &[&Tensor], axis: i64) -> Result<Tensor, SpecError> {
    let first = parts
        .first()
        .ok_or_else(|| bad("an empty concatenation".into()))?;
    let rank = first.shape.len();
    let axis = axis.rem_euclid(rank as i64) as usize;
    let outer: usize = first.shape[..axis].iter().product();
    let mut shape = first.shape.clone();
    shape[axis] = parts.iter().map(|p| p.shape[axis]).sum();
    let mut data = Vec::new();
    for o in 0..outer {
        for p in parts {
            let chunk: usize = p.shape[axis..].iter().product();
            data.extend(&p.data[o * chunk..(o + 1) * chunk]);
        }
    }
    Ok(Tensor::new(shape, data))
}

fn strided_slice(x: &Tensor, o: &Options) -> Result<Tensor, SpecError> {
    let (Some(begin), Some(end), Some(strides)) = (&o.begin, &o.end, &o.strides) else {
        return Err(bad("a slice with no bounds".into()));
    };
    let (bm, em, sm) = (
        o.begin_mask.unwrap_or(0),
        o.end_mask.unwrap_or(0),
        o.shrink_axis_mask.unwrap_or(0),
    );
    let mut picks: Vec<Vec<usize>> = Vec::new();
    let mut shape = Vec::new();
    for i in 0..x.shape.len() {
        let dim = x.shape[i] as i64;
        let fix = |v: i64| if v < 0 { v + dim } else { v };
        if sm >> i & 1 == 1 {
            picks.push(vec![fix(begin[i]) as usize]);
            continue;
        }
        let from = if bm >> i & 1 == 1 { 0 } else { fix(begin[i]) };
        let to = if em >> i & 1 == 1 { dim } else { fix(end[i]) };
        let idx: Vec<usize> = (from..to)
            .step_by(strides[i] as usize)
            .map(|v| v as usize)
            .collect();
        shape.push(idx.len());
        picks.push(idx);
    }
    let src = x.strides();
    let mut data = Vec::new();
    let mut at = vec![0; picks.len()];
    for _ in 0..picks.iter().map(Vec::len).product::<usize>() {
        data.push(
            x.data[at
                .iter()
                .enumerate()
                .map(|(d, i)| picks[d][*i] * src[d])
                .sum::<usize>()],
        );
        for d in (0..picks.len()).rev() {
            at[d] += 1;
            if at[d] < picks[d].len() {
                break;
            }
            at[d] = 0;
        }
    }
    Ok(Tensor::new(shape, data))
}

fn pad_op(x: &Tensor, paddings: &[[usize; 2]]) -> Tensor {
    let shape: Vec<usize> = x
        .shape
        .iter()
        .zip(paddings)
        .map(|(e, p)| e + p[0] + p[1])
        .collect();
    let dst = Tensor::new(shape.clone(), vec![0.0; shape.iter().product()]);
    let (src_s, dst_s) = (x.strides(), dst.strides());
    let mut data = dst.data;
    for (i, v) in x.data.iter().enumerate() {
        let to: usize = (0..shape.len())
            .map(|d| (i / src_s[d] % x.shape[d] + paddings[d][0]) * dst_s[d])
            .sum();
        data[to] = *v;
    }
    Tensor::new(shape, data)
}

fn run_op(op: &Op, a: &[&Tensor]) -> Result<Tensor, SpecError> {
    let unary = |f: fn(f64) -> f64| {
        a.first()
            .map(|x| Tensor::new(x.shape.clone(), x.data.iter().map(|v| f(*v)).collect()))
            .ok_or_else(|| bad(format!("{} reads one input", op.op)))
    };
    let two = || match a {
        [x, y] => Ok((*x, *y)),
        _ => Err(bad(format!("{} reads two inputs", op.op))),
    };
    let act = op.options.activation.as_deref();
    Ok(match op.op.as_str() {
        "CONV_2D" => conv(a, op)?,
        "DEPTHWISE_CONV_2D" => depthwise(a, op)?,
        "MAX_POOL_2D" => max_pool(a[0], op)?,
        "PRELU" => {
            let (x, alpha) = two()?;
            binary(x, alpha, |v, s| if v >= 0.0 { v } else { v * s })?
        }
        "ADD" | "SUB" | "MUL" | "DIV" => {
            let (x, y) = two()?;
            let f: fn(f64, f64) -> f64 = match op.op.as_str() {
                "ADD" => |p, q| p + q,
                "SUB" => |p, q| p - q,
                "MUL" => |p, q| p * q,
                _ => |p, q| p / q,
            };
            activate(binary(x, y, f)?, act)?
        }
        "SQUARED_DIFFERENCE" => {
            let (x, y) = two()?;
            binary(x, y, |p, q| (p - q) * (p - q))?
        }
        "NEG" => unary(|v| -v)?,
        "SQRT" => unary(f64::sqrt)?,
        "RSQRT" => unary(|v| 1.0 / v.sqrt())?,
        "LOGISTIC" => unary(|v| 1.0 / (1.0 + (-v).exp()))?,
        "MEAN" => reduce(a[0], op, true)?,
        "SUM" => reduce(a[0], op, false)?,
        "RESHAPE" => reshape(a[0], op)?,
        "TRANSPOSE" => transpose(a[0], op.options.perm.as_deref().unwrap_or(&[])),
        "PAD" => pad_op(a[0], op.options.paddings.as_deref().unwrap_or(&[])),
        "CONCATENATION" => activate(concat(a, op.options.axis.unwrap_or(0))?, act)?,
        "STRIDED_SLICE" => strided_slice(a[0], &op.options)?,
        other => return Err(bad(format!("operator {other} has no reference kernel"))),
    })
}

fn reshape(x: &Tensor, op: &Op) -> Result<Tensor, SpecError> {
    let want = op
        .options
        .shape
        .as_ref()
        .ok_or_else(|| bad("no shape".into()))?;
    let known: i64 = want.iter().filter(|d| **d >= 0).product();
    let shape = want
        .iter()
        .map(|d| {
            if *d < 0 {
                x.data.len() / known as usize
            } else {
                *d as usize
            }
        })
        .collect();
    Ok(Tensor::new(shape, x.data.clone()))
}

/// Every activation of `graph` for one input (shape `graph.input.shape`), by reference.
///
/// # Errors
///
/// [`SpecError::Spec`] for an operator or an option this reference does not run, or tensors of
/// shapes an operator cannot take.
pub fn run(
    graph: &GraphSpec,
    weights: &Weights,
    input: Tensor,
) -> Result<BTreeMap<String, Tensor>, SpecError> {
    let mut env = BTreeMap::from([(graph.input.reference.clone(), input)]);
    for op in &graph.ops {
        let mut args: Vec<&Tensor> = Vec::new();
        for r in &op.inputs {
            let t = match Op::weight(r) {
                Some(name) => weights.get(name),
                None => env.get(r),
            };
            args.push(t.ok_or_else(|| bad(format!("{}: `{r}` is not there", op.op)))?);
        }
        let out = run_op(op, &args)?;
        env.insert(op.out().to_owned(), out);
    }
    Ok(env)
}
