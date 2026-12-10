//! The whole network: the spec's layers run one by one on an NCHW batch, keeping every layer's
//! output (the cut points the `PyTorch` fixtures record), then the one-to-one head and its decode.

use super::blocks::{Block, BlockKind, C3k2Mode};
use super::decode::Level;
use super::ops::{Act, concat, conv2d, upsample2};
use super::oriented;
use super::tasks;
use super::tensor::{Tensor, Weights};
use crate::arch::spec::{ClassTower, Module, Spec};
use gpu_nn::shape::{AngleForm, Suppress};

/// A forward pass.
#[derive(Debug, Clone)]
pub struct Forward {
    /// The output of every layer before the head, `[n, c, h, w]`.
    pub layers: Vec<Tensor>,
    /// The head's box distances `[n, 4, anchors]`.
    pub boxes: Tensor,
    /// The head's class logits `[n, nc, anchors]`.
    pub logits: Tensor,
    /// The served answer: the detection rows `[n, k, 6]`, the oriented rows
    /// `[n, k, 7]` (`x, y, w, h, score, class, angle`), or a classifier's probabilities `[n, nc]`.
    pub rows: Tensor,
    /// The oriented-box head's angles after the head's own transform, `[n, 1, anchors]`.
    pub angle: Option<Tensor>,
    /// A segmentation head's mask coefficients `[n, nm, anchors]`.
    pub coeffs: Option<Tensor>,
    /// A segmentation head's prototypes `[n, nm, 2h, 2w]`.
    pub protos: Option<Tensor>,
    /// A pose head's raw keypoints `[n, nk, anchors]`.
    pub kpts: Option<Tensor>,
}

pub(super) fn conv(w: &Weights, name: &str, x: &Tensor, (stride, silu): (usize, bool)) -> Tensor {
    Block {
        kind: BlockKind::Conv { stride, silu },
    }
    .forward(w, name, x)
}

/// A plain `nn.Conv2d` 1x1 (`<name>.weight`).
pub(super) fn plain(w: &Weights, name: &str, x: &Tensor) -> Tensor {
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
        Module::C2 { n, shortcut, .. } => run(BlockKind::C2 {
            n: *n,
            shortcut: *shortcut,
        }),
        Module::C2f { n, shortcut, .. } => run(BlockKind::C2f {
            n: *n,
            shortcut: *shortcut,
        }),
        Module::C3 { n, shortcut, .. } => run(BlockKind::C3 {
            n: *n,
            shortcut: *shortcut,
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
        Module::Sppf { add, silu, .. } => run(BlockKind::Sppf {
            add: *add,
            silu: *silu,
        }),
        Module::C2psa { n, .. } => run(BlockKind::C2psa { n: *n }),
        Module::Upsample { .. } => upsample2(x),
        Module::Concat
        | Module::Detect
        | Module::DetectAnchors { .. }
        | Module::Obb { .. }
        | Module::Segment { .. }
        | Module::Pose { .. }
        | Module::Classify => x.clone(),
    }
}

/// The head's per-level raw outputs `([n, 4 * reg_max, h*w], [n, nc, h*w])`, the box and class
/// branches named `<prefix>cv2.<l>` and `<prefix>cv3.<l>`.
fn head_level(
    w: &Weights,
    (name, prefix, tower): (&str, &str, ClassTower),
    l: usize,
    x: &Tensor,
) -> (Tensor, Tensor) {
    let b = format!("{name}.{prefix}cv2.{l}");
    let t = conv(
        w,
        &format!("{b}.1"),
        &conv(w, &format!("{b}.0"), x, (1, true)),
        (1, true),
    );
    let boxes = plain(w, &format!("{b}.2"), &t);
    let c = format!("{name}.{prefix}cv3.{l}");
    let t = match tower {
        ClassTower::Depthwise => {
            let t = conv(
                w,
                &format!("{c}.0.1"),
                &conv(w, &format!("{c}.0.0"), x, (1, true)),
                (1, true),
            );
            conv(
                w,
                &format!("{c}.1.1"),
                &conv(w, &format!("{c}.1.0"), &t, (1, true)),
                (1, true),
            )
        }
        ClassTower::Plain => conv(
            w,
            &format!("{c}.1"),
            &conv(w, &format!("{c}.0"), x, (1, true)),
            (1, true),
        ),
    };
    (flatten(&boxes), flatten(&plain(w, &format!("{c}.2"), &t)))
}

/// The angle branch `<prefix>cv4.<l>` of an oriented-box head: `[n, 1, h*w]`.
fn angle_level(w: &Weights, (name, prefix): (&str, &str), l: usize, x: &Tensor) -> Tensor {
    let a = format!("{name}.{prefix}cv4.{l}");
    let t = conv(
        w,
        &format!("{a}.1"),
        &conv(w, &format!("{a}.0"), x, (1, true)),
        (1, true),
    );
    flatten(&plain(w, &format!("{a}.2"), &t))
}

/// `[n, c, h, w]` to `[n, c, h * w]`.
fn flatten(x: &Tensor) -> Tensor {
    let (n, c, h, w) = x.dims();
    Tensor::new(vec![n, c, h * w], x.data.clone())
}

/// `torch.cat(parts, -1)` of `[n, c, a_i]` tensors.
pub(super) fn join(parts: &[Tensor]) -> Tensor {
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
    for (i, layer) in spec.layers.iter().enumerate() {
        let input: Vec<&Tensor> = layer
            .from
            .iter()
            .map(|f| if *f == usize::MAX { &x } else { &layers[*f] })
            .collect();
        if layer.module.is_head() {
            let name = format!("model.{i}");
            let head = match &layer.module {
                Module::Classify => classify_head(w, &name, input[0]),
                Module::DetectAnchors { na } => {
                    anchor_head(spec, w, (&name, *na), &input, image.dims().2)
                }
                module => levels_head(spec, w, (&name, module), &input, image.dims().2),
            };
            return Forward {
                layers,
                boxes: head.boxes,
                logits: head.logits,
                rows: head.rows,
                angle: head.angle,
                coeffs: head.coeffs,
                protos: head.protos,
                kpts: head.kpts,
            };
        }
        let out = match &layer.module {
            Module::Concat => concat(&input),
            module => layer_block(w, module, &format!("model.{i}"), input[0]),
        };
        layers.push(out);
    }
    panic!("the spec has no head")
}

/// What a head produces.
struct HeadOut {
    boxes: Tensor,
    logits: Tensor,
    rows: Tensor,
    angle: Option<Tensor>,
    coeffs: Option<Tensor>,
    protos: Option<Tensor>,
    kpts: Option<Tensor>,
}

/// The original `YOLOv5` head: the decoded boxes and scores stand where the other heads keep their distances and
/// logits (`boxes` `[n, A, 4]` xyxy pixels, `logits` `[n, A, nc]` objectness times class).
fn anchor_head(
    spec: &Spec,
    w: &Weights,
    (name, na): (&str, usize),
    input: &[&Tensor],
    net_h: usize,
) -> HeadOut {
    let (rule, size) = suppression(spec, net_h).expect("an anchor head has its suppression recipe");
    let (boxes, scores, rows) = tasks::anchor_head(w, (name, na), input, (rule, size));
    HeadOut {
        boxes,
        logits: scores,
        rows,
        angle: None,
        coeffs: None,
        protos: None,
        kpts: None,
    }
}

/// `Classify.forward`: the 1x1 `Conv`, the mean over the map, the `Linear`, `softmax(1)`.
fn classify_head(w: &Weights, name: &str, x: &Tensor) -> HeadOut {
    let hidden = conv(w, &format!("{name}.conv"), x, (1, true));
    let (n, c, h, wd) = hidden.dims();
    let weight = w.get(&format!("{name}.linear.weight"));
    let bias = w.get(&format!("{name}.linear.bias"));
    let classes = weight.shape[0];
    let mut logits = Vec::with_capacity(n * classes);
    let mut probs = Vec::with_capacity(n * classes);
    for image in 0..n {
        let pooled: Vec<f64> = (0..c)
            .map(|ch| {
                let plane = &hidden.data[(image * c + ch) * h * wd..(image * c + ch + 1) * h * wd];
                plane.iter().map(|v| f64::from(*v)).sum::<f64>() / (h * wd) as f64
            })
            .collect();
        let row: Vec<f64> = (0..classes)
            .map(|j| {
                f64::from(bias.data[j])
                    + (0..c)
                        .map(|i| pooled[i] * f64::from(weight.data[j * c + i]))
                        .sum::<f64>()
            })
            .collect();
        let top = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = row.iter().map(|v| (v - top).exp()).sum();
        logits.extend(row.iter().map(|v| *v as f32));
        probs.extend(row.iter().map(|v| ((v - top).exp() / total) as f32));
    }
    HeadOut {
        boxes: Tensor::new(vec![0], Vec::new()),
        logits: Tensor::new(vec![n, classes], logits),
        rows: Tensor::new(vec![n, classes], probs),
        angle: None,
        coeffs: None,
        protos: None,
        kpts: None,
    }
}

/// The recipe and the network input's side a one-to-many head's NMS runs with; `None` for the one-to-one head.
///
/// # Panics
///
/// When a one-to-many spec has no recipe (the lowering refuses it before a reference is asked for rows).
fn suppression(spec: &Spec, net_h: usize) -> Option<(&Suppress, usize)> {
    match (spec.end2end, spec.nms.as_ref()) {
        (true, _) => None,
        (false, Some(rule)) => Some((rule, net_h)),
        (false, None) => panic!("the spec has no suppression recipe"),
    }
}

/// The detection head and the oriented-box heads, which read three levels.
fn levels_head(
    spec: &Spec,
    w: &Weights,
    (name, module): (&str, &Module),
    input: &[&Tensor],
    net_h: usize,
) -> HeadOut {
    let prefix = if spec.end2end { "one2one_" } else { "" };
    let per_level: Vec<(Tensor, Tensor)> = input
        .iter()
        .enumerate()
        .map(|(l, x)| head_level(w, (name, prefix, spec.class_tower), l, x))
        .collect();
    let boxes = join(&per_level.iter().map(|l| l.0.clone()).collect::<Vec<_>>());
    let logits = join(&per_level.iter().map(|l| l.1.clone()).collect::<Vec<_>>());
    let geometry: Vec<Level> = input
        .iter()
        .map(|t| {
            let (_, _, h, wd) = t.dims();
            Level {
                h,
                w: wd,
                stride: (net_h / h) as f32,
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
    let plain = |rows: Tensor| HeadOut {
        boxes: boxes.clone(),
        logits: logits.clone(),
        rows,
        angle: None,
        coeffs: None,
        protos: None,
        kpts: None,
    };
    let dist = oriented::distances(&boxes, spec.reg_max);
    let nms = suppression(spec, net_h);
    let inputs = (&dist, &probs, &geometry[..]);
    let (rows, task) = match module {
        Module::Segment { proto26, .. } => {
            let (rows, coeffs, protos) =
                tasks::segment(w, (name, prefix), input, inputs, (*proto26, nms));
            (rows, Some((Some(coeffs), Some(protos), None)))
        }
        Module::Pose { kpt, form } => {
            let (rows, raw) = tasks::pose(w, (name, prefix), input, inputs, (kpt[1], *form, nms));
            (rows, Some((None, None, Some(raw))))
        }
        Module::Obb { .. } => (Tensor::new(vec![0], Vec::new()), None),
        _ => return plain(tasks::detect((&dist, &probs), &geometry, nms)),
    };
    if let Some((coeffs, protos, kpts)) = task {
        return HeadOut {
            coeffs,
            protos,
            kpts,
            ..plain(rows)
        };
    }
    let Module::Obb { angle: form } = module else {
        unreachable!("the match above left only the oriented-box head")
    };
    let raw = join(
        &input
            .iter()
            .enumerate()
            .map(|(l, x)| angle_level(w, (name, prefix), l, x))
            .collect::<Vec<_>>(),
    );
    let decoded = oriented::boxes(&dist, &raw, &geometry, *form);
    let rows = match (spec.end2end, spec.nms) {
        (true, _) => oriented::rows_topk(&decoded, &probs),
        (false, Some(rule)) => oriented::rows_nms(&decoded, &probs, &rule),
        (false, None) => panic!("the spec has no suppression recipe"),
    };
    let shifted = match form {
        AngleForm::SigmoidShifted => Tensor::new(
            raw.shape.clone(),
            raw.data
                .iter()
                .map(|a| {
                    ((1.0 / (1.0 + f64::from(-*a).exp()) - 0.25) * std::f64::consts::PI) as f32
                })
                .collect(),
        ),
        AngleForm::Raw => raw,
    };
    HeadOut {
        boxes,
        logits,
        rows,
        angle: Some(shifted),
        coeffs: None,
        protos: None,
        kpts: None,
    }
}
