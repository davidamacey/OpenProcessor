//! The FP32 forward of both networks as the converter's `NumPy` forward states it
//! (`export/weights/ppocr_numpy.py`): the oracle of the lowering, and through the committed
//! fixtures the thing held to ONNX Runtime. Every stage the converter compares is kept, by name.

mod det;
pub mod ops;
mod rec;

use std::collections::BTreeMap;

pub use det::det_forward;
pub use rec::rec_forward;

use self::ops::{
    Chw, ConvArgs, concat, conv, gelu, global_mean, hard_sigmoid, max_pool2_end, relu,
    scale_channels,
};
use crate::spec::{BlockSpec, InputSpec};
use crate::weights::{Checkpoint, LoadError};

/// The stages of a forward pass by name; maps are `[c][h][w]`, token tensors `[tokens][c]`.
pub type Stages = BTreeMap<String, Vec<f32>>;

/// The network's input: `(x / 255 - mean) / std` of `uint8` planes `[3][h][w]`, rounded as the
/// lowered program's first layer does (`x / 255` times `1 / std`, plus `-mean / std`).
///
/// # Panics
///
/// When `planes` is not `3 * h * w` bytes.
#[must_use]
pub fn normalise(planes: &[u8], (h, w): (usize, usize), input: &InputSpec) -> Chw {
    assert_eq!(planes.len(), 3 * h * w, "planes of the wrong size");
    let mut out = Chw::zeros(3, h, w);
    for c in 0..3 {
        for i in 0..h * w {
            out.data[c * h * w + i] = f32::from(planes[c * h * w + i]) / 255.0
                * (1.0 / input.std[c])
                + -input.mean[c] / input.std[c];
        }
    }
    out
}

/// A convolution of `x` by the layer `name` with the geometry `g`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub oc: usize,
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub pads: [usize; 4],
    pub depthwise: bool,
}

pub(crate) fn layer_conv(
    ckpt: &Checkpoint,
    name: &str,
    x: &Chw,
    g: Geometry,
    bias: bool,
) -> Result<Chw, LoadError> {
    let (w, b) = ops::layer(ckpt, name, bias)?;
    Ok(conv(
        x,
        &ConvArgs {
            weight: w,
            bias: b,
            oc: g.oc,
            kernel: g.kernel,
            stride: g.stride,
            pads: g.pads,
            depthwise: g.depthwise,
        },
    ))
}

pub(crate) fn dense(oc: usize, k: usize, stride: usize) -> Geometry {
    Geometry {
        oc,
        kernel: (k, k),
        stride: (stride, stride),
        pads: [k / 2; 4],
        depthwise: false,
    }
}

pub(crate) fn put(stages: &mut Stages, name: &str, x: &Chw) {
    stages.insert(name.to_owned(), x.data.clone());
}

/// The stem, the 1 x 1 convolution after it and the depthwise blocks; returns every block's output.
pub(crate) fn body(
    ckpt: &Checkpoint,
    (stem, pre, blocks): ([usize; 4], usize, &[BlockSpec]),
    x: &Chw,
    stages: &mut Stages,
) -> Result<Vec<Chw>, LoadError> {
    let [c0, c1, c2, c3] = stem;
    let a = relu(&layer_conv(ckpt, "stem.conv0", x, dense(c0, 3, 2), true)?);
    let end_pad = |oc| Geometry {
        oc,
        kernel: (2, 2),
        stride: (1, 1),
        pads: [0, 0, 1, 1],
        depthwise: false,
    };
    let b = relu(&layer_conv(ckpt, "stem.conv1", &a, end_pad(c1), true)?);
    let b = relu(&layer_conv(ckpt, "stem.conv2", &b, end_pad(c2), true)?);
    let joined = concat(&[&max_pool2_end(&a), &b]);
    let t = relu(&layer_conv(
        ckpt,
        "stem.conv3",
        &joined,
        dense(c3, 3, 2),
        true,
    )?);
    put(stages, "stem", &t);
    let mut cur = relu(&layer_conv(ckpt, "pre", &t, dense(pre, 1, 1), true)?);
    put(stages, "pre", &cur);
    let mut outs = Vec::new();
    for (i, blk) in blocks.iter().enumerate() {
        cur = block(ckpt, &format!("blocks.{i}"), blk, &cur)?;
        put(stages, &format!("block{i}"), &cur);
        outs.push(cur.clone());
    }
    Ok(outs)
}

fn block(ckpt: &Checkpoint, name: &str, blk: &BlockSpec, x: &Chw) -> Result<Chw, LoadError> {
    let mut dw = layer_conv(
        ckpt,
        &format!("{name}.dw"),
        x,
        Geometry {
            oc: blk.c_in,
            kernel: (3, 3),
            stride: blk.stride.into(),
            pads: [1; 4],
            depthwise: true,
        },
        true,
    )?;
    if blk.se > 0 {
        let gate = global_mean(&dw);
        let gate = relu(&layer_conv(
            ckpt,
            &format!("{name}.se1"),
            &gate,
            dense(blk.se, 1, 1),
            true,
        )?);
        let gate = hard_sigmoid(&layer_conv(
            ckpt,
            &format!("{name}.se2"),
            &gate,
            dense(blk.c_in, 1, 1),
            true,
        )?);
        dw = scale_channels(&dw, &gate);
    }
    let h = gelu(&layer_conv(
        ckpt,
        &format!("{name}.pw1"),
        &dw,
        dense(blk.hidden, 1, 1),
        true,
    )?);
    let y = layer_conv(
        ckpt,
        &format!("{name}.pw2"),
        &h,
        dense(blk.c_out, 1, 1),
        true,
    )?;
    Ok(if blk.residual { y.plus(&dw) } else { y })
}
