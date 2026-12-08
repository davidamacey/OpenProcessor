// SPDX-License-Identifier: AGPL-3.0-or-later
//! The oriented-box head's kernels (cards P4.1, K14 and K15), after Ultralytics 8.4.220:
//!
//! - [`decode`]: the side distances and the raw angle to `[x, y, w, h, angle]` per anchor
//!   (`utils/tal.py` `dist2rbox` times the stride; `OBB.forward_head` and `OBB26.forward_head` for
//!   the angle);
//! - [`suppress`]: Fast-NMS over the probabilistic IoU (`utils/nms.py` `non_max_suppression(rotated=True)`,
//!   `TorchNMS.fast_nms`, `utils/metrics.py` `batch_probiou`), one thread per anchor, no sort: a box
//!   is dropped when any box ranked before it overlaps it above the threshold;
//! - [`rows`]: the two row writers, one after the NMS survivors' top-k and one after the one-to-one
//!   head's two selections.
//!
//! The selections themselves are the `norm` area's (`norm_argmax_f32`, `norm_topk_*`). This is its own
//! area because sin, cos and ln are libdevice calls (`__nv_sinf`, `__nv_cosf`, `__nv_logf`, CUDA's
//! own `sinf`, `cosf`, `logf`, as PyTorch's CUDA kernels call), and a libdevice call changes how
//! cuda-oxide links an area (see `gelu.rs`). Host references and emulations:
//! `gpu_nn::reference::obb`; launchers: `gpu_nn::kernels::obb`.
//!
//! Boxes are `[image][anchor][5]` (`x, y, w, h, angle`), anchors level by level in `y * width + x`
//! order, as the `yolo` area's decode lays them out.

pub mod decode;
pub mod rows;
pub mod suppress;

unsafe extern "C" {
    /// libdevice's single-precision sine.
    fn __nv_sinf(x: f32) -> f32;
    /// libdevice's single-precision cosine.
    fn __nv_cosf(x: f32) -> f32;
    /// libdevice's single-precision natural logarithm.
    fn __nv_logf(x: f32) -> f32;
}

/// `sin(x)`, CUDA's `sinf`.
#[inline(always)]
pub(crate) fn sin(x: f32) -> f32 {
    // SAFETY: `__nv_sinf` is a pure libdevice function defined for every `f32`.
    unsafe { __nv_sinf(x) }
}

/// `cos(x)`, CUDA's `cosf`.
#[inline(always)]
pub(crate) fn cos(x: f32) -> f32 {
    // SAFETY: `__nv_cosf` is a pure libdevice function defined for every `f32`.
    unsafe { __nv_cosf(x) }
}

/// `ln(x)`, CUDA's `logf`.
#[inline(always)]
pub(crate) fn ln(x: f32) -> f32 {
    // SAFETY: `__nv_logf` is a pure libdevice function defined for every `f32`.
    unsafe { __nv_logf(x) }
}
