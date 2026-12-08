//! The whole network: the spec's layers run one by one on an NCHW batch, keeping every layer's
//! output (the cut points the `PyTorch` fixtures record), then the one-to-one head and its decode.

use super::blocks::{Block, BlockKind, C3k2Mode};
use super::decode::{Level, postprocess};
use super::ops::{Act, concat, conv2d, upsample2};
use super::tensor::{Tensor, Weights};
use crate::arch::spec::{Module, Spec};

/// A forward pass.
#[derive(Debug, Clone)]
pub struct Forward {
    /// The output of every layer before the head, `[n, c, h, w]`.
    pub layers: Vec<Tensor>,
    /// The head's box distances `[n, 4, anchors]`.
    pub boxes: Tensor,
    /// The head's class logits `[n, nc, anchors]`.
    pub logits: Tensor,
    /// The decoded rows `[n, k, 6]`.
    pub rows: Tensor,
}

fn conv(w: &Weights, name: &str, x: &Tensor, (stride, silu): (usize, bool)) -> Tensor {
    Block {
        kind: BlockKind::Conv { stride, silu },
    }
    .forward(w, name, x)
}

/// A plain `nn.Conv2d` 1x1 (`<name>.weight`).
fn plain(w: &Weights, name: &str, x: &Tensor) -> Tensor {
    conv2d(
        x,
        w.get(&format!("{name}.weight")),
        w.get(&format!("{name}.bias")),
        (1, 1),
        Act::None,
    )
}

fn layer_block(w: &Weights, module: &Module, name: &str, x: &Tensor) -> Tensor {
    let run = |kind| Block { kind }.forward(w, name, x);
    match module {
        Module::Conv { s, .. } => run(BlockKind::Conv {
            stride: *s,
            silu: true,
        }),
        Module::C3k2 { n, c3k, attn, .. } => {
            let mode = if *attn {
                C3k2Mode::Attn
            } else if *c3k {
                C3k2Mode::C3k
            } else {
                C3k2Mode::Bottleneck
            };
            run(BlockKind::C3k2 { n: *n, mode })
        }
        Module::Sppf { shortcut, .. } => {
            let add = *shortcut
                && w.get(&format!("{name}.cv1.conv.weight")).shape[1]
                    == w.get(&format!("{name}.cv2.conv.weight")).shape[0];
            run(BlockKind::Sppf { add })
        }
        Module::C2psa { n, .. } => run(BlockKind::C2psa { n: *n }),
        Module::Upsample { .. } => upsample2(x),
        Module::Concat | Module::Detect => x.clone(),
    }
}

/// The head's per-level raw outputs `([n, 4, h*w], [n, nc, h*w])`.
fn head_level(w: &Weights, name: &str, l: usize, x: &Tensor) -> (Tensor, Tensor) {
    let b = format!("{name}.one2one_cv2.{l}");
    let t = conv(
        w,
        &format!("{b}.1"),
        &conv(w, &format!("{b}.0"), x, (1, true)),
        (1, true),
    );
    let boxes = plain(w, &format!("{b}.2"), &t);
    let c = format!("{name}.one2one_cv3.{l}");
    let t = conv(
        w,
        &format!("{c}.0.1"),
        &conv(w, &format!("{c}.0.0"), x, (1, true)),
        (1, true),
    );
    let t = conv(
        w,
        &format!("{c}.1.1"),
        &conv(w, &format!("{c}.1.0"), &t, (1, true)),
        (1, true),
    );
    (flatten(&boxes), flatten(&plain(w, &format!("{c}.2"), &t)))
}

/// `[n, c, h, w]` to `[n, c, h * w]`.
fn flatten(x: &Tensor) -> Tensor {
    let (n, c, h, w) = x.dims();
    Tensor::new(vec![n, c, h * w], x.data.clone())
}

/// `torch.cat(parts, -1)` of `[n, c, a_i]` tensors.
fn join(parts: &[Tensor]) -> Tensor {
    let (n, c) = (parts[0].shape[0], parts[0].shape[1]);
    let total: usize = parts.iter().map(|p| p.shape[2]).sum();
    let mut data = Vec::with_capacity(n * c * total);
    for row in 0..n * c {
        for p in parts {
            let a = p.shape[2];
            data.extend_from_slice(&p.data[row * a..(row + 1) * a]);
        }
    }
    Tensor::new(vec![n, c, total], data)
}

/// Runs `spec` on `image` (`[n, 3, h, w]` values 0 to 255) with the checkpoint `w`.
///
/// # Panics
///
/// When a tensor is missing or a shape disagrees (the reference is for tests and tools).
#[must_use]
pub fn forward(spec: &Spec, w: &Weights, image: &Tensor) -> Forward {
    let x = Tensor::new(
        image.shape.clone(),
        image.data.iter().map(|v| v / 255.0).collect(),
    );
    let mut layers: Vec<Tensor> = Vec::new();
    let mut head = None;
    for (i, layer) in spec.layers.iter().enumerate() {
        let input: Vec<&Tensor> = layer
            .from
            .iter()
            .map(|f| if *f == usize::MAX { &x } else { &layers[*f] })
            .collect();
        if matches!(layer.module, Module::Detect) {
            head = Some((i, layer.from.clone()));
            break;
        }
        let out = match &layer.module {
            Module::Concat => concat(&input),
            module => layer_block(w, module, &format!("model.{i}"), input[0]),
        };
        layers.push(out);
    }
    let (index, from) = head.unwrap_or_else(|| panic!("the spec has no head"));
    let name = format!("model.{index}");
    let levels: Vec<(Tensor, Tensor)> = from
        .iter()
        .enumerate()
        .map(|(l, f)| head_level(w, &name, l, &layers[*f]))
        .collect();
    let boxes = join(&levels.iter().map(|l| l.0.clone()).collect::<Vec<_>>());
    let logits = join(&levels.iter().map(|l| l.1.clone()).collect::<Vec<_>>());
    let geometry: Vec<Level> = from
        .iter()
        .map(|f| {
            let (_, _, h, wd) = layers[*f].dims();
            Level {
                h,
                w: wd,
                stride: (image.dims().2 / h) as f32,
            }
        })
        .collect();
    let probs = Tensor::new(
        logits.shape.clone(),
        logits
            .data
            .iter()
            .map(|v| 1.0 / (1.0 + (-v).exp()))
            .collect(),
    );
    let rows = postprocess(&boxes, &probs, &geometry);
    Forward {
        layers,
        boxes,
        logits,
        rows,
    }
}
