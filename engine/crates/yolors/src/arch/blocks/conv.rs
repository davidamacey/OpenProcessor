//! `Conv`: convolution with the batch norm folded in, then an activation.

use gpu_nn::net::ConvKind;
use gpu_nn::shape::Activation;

use crate::arch::graph::{ConvSpec, Lowering, Map, Params};

/// The output size of a convolution of `hw` with kernel `k`, stride `s` and padding `(k - 1) / 2` (`k / 2`
/// for an odd kernel; 2 for the 6 x 6 stem of `YOLOv5`, whose yaml row spells it).
#[must_use]
pub fn out_hw(hw: (usize, usize), k: usize, s: usize) -> (usize, usize) {
    let along = |size: usize| (size + 2 * ((k - 1) / 2) - k) / s + 1;
    (along(hw.0), along(hw.1))
}

/// A `Conv` of `src` written into `dst`, with an optional residual added after the activation.
pub fn conv_to(
    lw: &mut Lowering,
    name: &str,
    src: Map,
    dst: Map,
    (k, stride): (usize, usize),
    act: Activation,
    residual: Option<Map>,
) {
    lw.conv(&ConvSpec {
        params: Params::Folded(name),
        kind: ConvKind::Dense,
        src,
        dst,
        residual,
        k,
        stride,
        act,
    });
}

/// A `Conv` of `src` into a new map of `c_out` channels.
pub fn conv_new(
    lw: &mut Lowering,
    name: &str,
    src: Map,
    c_out: usize,
    geometry: (usize, usize),
    act: Activation,
) -> Map {
    let dst = lw.new_map(out_hw(src.hw, geometry.0, geometry.1), c_out);
    conv_to(lw, name, src, dst, geometry, act, None);
    dst
}

/// A depthwise `DWConv` (3x3, stride 1, `SiLU` unless `act` says otherwise) into a new map.
pub fn dwconv_new(lw: &mut Lowering, name: &str, src: Map, k: usize, act: Activation) -> Map {
    let dst = lw.new_map(src.hw, src.view.c);
    lw.conv(&ConvSpec {
        params: Params::Folded(name),
        kind: ConvKind::Depthwise,
        src,
        dst,
        residual: None,
        k,
        stride: 1,
        act,
    });
    dst
}
