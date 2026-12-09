//! The tensors each network needs, by the converter's names (`export/weights/ppocr.py`
//! `expected_shapes` is the same table): the names and shapes a manifest and a weight file are held to.

use gpu_runtime::manifest::check_tensor_table;

use crate::manifest::Manifest;
use crate::spec::{DetSpec, RecSpec};
use crate::{BlockSpec, SpecError};

/// One tensor of the weight file: its name and shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPlan {
    /// The name in the weight file.
    pub name: String,
    /// The shape in the file.
    pub shape: Vec<usize>,
}

fn t(name: impl Into<String>, shape: &[usize]) -> TensorPlan {
    TensorPlan {
        name: name.into(),
        shape: shape.to_vec(),
    }
}

/// A layer's `.weight` and, when `bias` is given, its `.bias`.
fn layer(out: &mut Vec<TensorPlan>, name: &str, shape: &[usize], bias: Option<usize>) {
    out.push(t(format!("{name}.weight"), shape));
    if let Some(n) = bias {
        out.push(t(format!("{name}.bias"), &[n]));
    }
}

fn body(out: &mut Vec<TensorPlan>, stem: [usize; 4], pre: usize, blocks: &[BlockSpec]) {
    let [c0, c1, c2, c3] = stem;
    layer(out, "stem.conv0", &[c0, 3, 3, 3], Some(c0));
    layer(out, "stem.conv1", &[c1, c0, 2, 2], Some(c1));
    layer(out, "stem.conv2", &[c2, c1, 2, 2], Some(c2));
    layer(out, "stem.conv3", &[c3, c0 + c2, 3, 3], Some(c3));
    layer(out, "pre", &[pre, c3, 1, 1], Some(pre));
    for (i, b) in blocks.iter().enumerate() {
        let name = format!("blocks.{i}");
        layer(out, &format!("{name}.dw"), &[b.c_in, 1, 3, 3], Some(b.c_in));
        if b.se > 0 {
            layer(
                out,
                &format!("{name}.se1"),
                &[b.se, b.c_in, 1, 1],
                Some(b.se),
            );
            layer(
                out,
                &format!("{name}.se2"),
                &[b.c_in, b.se, 1, 1],
                Some(b.c_in),
            );
        }
        layer(
            out,
            &format!("{name}.pw1"),
            &[b.hidden, b.c_in, 1, 1],
            Some(b.hidden),
        );
        layer(
            out,
            &format!("{name}.pw2"),
            &[b.c_out, b.hidden, 1, 1],
            Some(b.c_out),
        );
    }
}

/// Every tensor of the detector.
#[must_use]
pub fn det_tensors(spec: &DetSpec) -> Vec<TensorPlan> {
    let mut out = Vec::new();
    body(&mut out, spec.stem, spec.pre, &spec.blocks);
    let n = &spec.neck;
    for (t, &i) in spec.taps.iter().enumerate() {
        let c = spec.blocks[i].c_out;
        layer(&mut out, &format!("neck.in{t}"), &[n.inner, c, 1, 1], None);
        layer(
            &mut out,
            &format!("neck.lk{t}.dw"),
            &[n.inner, 1, n.lk, n.lk],
            Some(n.inner),
        );
        layer(
            &mut out,
            &format!("neck.lk{t}.pw"),
            &[n.width, n.inner, 1, 1],
            Some(n.width),
        );
        if t + 1 < spec.taps.len() {
            layer(
                &mut out,
                &format!("neck.down{t}"),
                &[n.width, n.width, 3, 3],
                None,
            );
        }
        layer(
            &mut out,
            &format!("neck.refine{t}.dw"),
            &[n.width, 1, n.lk, n.lk],
            Some(n.width),
        );
        layer(
            &mut out,
            &format!("neck.refine{t}.pw"),
            &[n.width, n.width, 1, 1],
            Some(n.width),
        );
        layer(
            &mut out,
            &format!("neck.asf{t}.reduce"),
            &[n.mid, n.width, 1, 1],
            Some(n.mid),
        );
        for k in &n.ks {
            layer(
                &mut out,
                &format!("neck.asf{t}.k{k}"),
                &[n.mid, n.mid, *k, *k],
                Some(n.mid),
            );
        }
        layer(
            &mut out,
            &format!("neck.asf{t}.expand"),
            &[n.width, n.mid, 1, 1],
            Some(n.width),
        );
    }
    let w = n.width;
    layer(&mut out, "head.conv", &[w, 4 * w, 3, 3], Some(w));
    layer(&mut out, "head.up1", &[w, w, 2, 2], Some(w));
    layer(&mut out, "head.up2", &[w, 1, 2, 2], Some(1));
    out
}

/// Every tensor of the recogniser.
#[must_use]
pub fn rec_tensors(spec: &RecSpec) -> Vec<TensorPlan> {
    let mut out = Vec::new();
    body(&mut out, spec.stem, spec.pre, &spec.blocks);
    let w = spec.width;
    let last = spec.blocks.last().map_or(0, |b| b.c_out);
    layer(&mut out, "tail.a", &[w, last, 1, 1], Some(w));
    layer(&mut out, "tail.b", &[w, last, 1, 1], Some(w));
    layer(&mut out, "tail.dw", &[w, 1, 1, 7], Some(w));
    for (i, l) in spec.layers.iter().enumerate() {
        let name = format!("layers.{i}");
        layer(&mut out, &format!("{name}.ln1"), &[w], Some(w));
        layer(&mut out, &format!("{name}.qkv"), &[3 * w, w], Some(3 * w));
        layer(&mut out, &format!("{name}.proj"), &[w, w], Some(w));
        layer(&mut out, &format!("{name}.ln2"), &[w], Some(w));
        layer(
            &mut out,
            &format!("{name}.fc1"),
            &[l.hidden, w],
            Some(l.hidden),
        );
        layer(&mut out, &format!("{name}.fc2"), &[w, l.hidden], Some(w));
    }
    layer(&mut out, "norm", &[w], Some(w));
    layer(&mut out, "head", &[spec.classes, w], Some(spec.classes));
    out
}

/// Checks that the manifest's tensor table is exactly the tensors the architecture needs, with the
/// shapes it needs, all FP32.
///
/// # Errors
///
/// [`SpecError::Tensors`] naming the first difference: a missing tensor, an extra one, a shape.
pub fn check_manifest(manifest: &Manifest, plan: &[TensorPlan]) -> Result<(), SpecError> {
    check_tensor_table(
        &manifest.tensors,
        plan.iter().map(|p| (p.name.as_str(), p.shape.as_slice())),
    )
    .map_err(|e| SpecError::Tensors(e.to_string()))
}
