//! The model inputs of one video frame as canvases for one `vprep_letterbox_u8` launch (plan 06
//! K4b): each canvas is one batch element of a call's input, a planar `uint8` tensor
//! `[3, height, width]` whose window holds the frame resampled and whose every other byte is the
//! call's fill.
//!
//! The photo path writes an input in pieces: a fill of the bytes no resample reaches, then two
//! launches per resample (the horizontal pass into a float scratch, the vertical pass into the
//! input). The letterbox kernel writes every byte of every canvas once, from the same weight sets
//! (`first i32[n] | count i32[n] | weights f32[n * kmax]`, [`WeightCache`](crate::kernels::WeightCache))
//! and the same fused multiply-adds in the same order, so the bytes are the two passes' (device
//! rows `tests/video_letterbox_device.rs`). This module is the host half: which canvas each
//! resample makes, checked against the input it writes.

use std::sync::Arc;

use gpu_frame::DeviceRange;
use gpu_nn::kernels::vprep::{CanvasPlan, WeightSet as DeviceSet};

use super::analyser::DeviceCall;
use crate::fault::GpuFault;
use crate::kernels::WeightSet;

/// The planes of a canvas: red, green and blue.
const PLANES: usize = 3;

fn refused(why: impl std::fmt::Display) -> GpuFault {
    GpuFault::Failed(format!("a video input cannot be one canvas: {why}"))
}

fn word<T: TryFrom<V>, V: Copy + std::fmt::Display>(v: V, what: &str) -> Result<T, GpuFault> {
    T::try_from(v).map_err(|_| refused(format_args!("{what} {v} does not fit the descriptor")))
}

/// One canvas per resample of `call`, in the call's order: batch element `i` of the input at
/// `input` (the device address of the call's input slot) is the canvas of the resample whose
/// destination lies in it. `sets` holds each resample's two weight sets, horizontal first.
///
/// # Errors
///
/// [`GpuFault::Failed`] when the input is not `n` whole three-plane canvases that the call's
/// resamples tile one to one, forward planes and rows, each window inside its canvas: such an
/// input is refused, never filled the old way.
pub fn canvas_plans<B: DeviceRange>(
    call: &DeviceCall<'_>,
    input: u64,
    sets: &[[Arc<WeightSet<B>>; 2]],
) -> Result<Vec<CanvasPlan>, GpuFault> {
    let [n, c, h, w] = call.input.shape;
    let (n, h, w) = (
        usize::try_from(n).unwrap_or(0),
        usize::try_from(h).unwrap_or(0),
        usize::try_from(w).unwrap_or(0),
    );
    if c != PLANES as i64 || n == 0 || h == 0 || w == 0 {
        return Err(refused(format_args!("shape {:?}", call.input.shape)));
    }
    if call.resamples.len() != n || sets.len() != n {
        return Err(refused(format_args!(
            "{} resamples and {} weight pairs for {n} canvases",
            call.resamples.len(),
            sets.len()
        )));
    }
    let (plane, canvas) = (w * h, PLANES * w * h);
    let mut taken = vec![false; n];
    let mut plans = Vec::with_capacity(n);
    for (r, [x, y]) in call.resamples.iter().zip(sets) {
        if r.plane != plane as i64 || r.row_stride != w as i64 {
            return Err(refused(format_args!(
                "plane {} and row {} against a {w} x {h} canvas",
                r.plane, r.row_stride
            )));
        }
        let (index, at) = (r.dst_offset / canvas, r.dst_offset % canvas);
        let (top, left) = (at / w, at % w);
        let (win_w, win_h) = (
            usize::try_from(r.window[2]).unwrap_or(0),
            usize::try_from(r.window[3]).unwrap_or(0),
        );
        let inside = at < plane && win_w > 0 && win_h > 0 && left + win_w <= w && top + win_h <= h;
        if index >= n || std::mem::replace(&mut taken[index], true) || !inside {
            return Err(refused(format_args!(
                "a {win_w} x {win_h} window at byte {} of a {w} x {h} input of {n}",
                r.dst_offset
            )));
        }
        let set = |s: &WeightSet<B>| -> Result<DeviceSet, GpuFault> {
            Ok(DeviceSet {
                address: s.buf.device_addr(),
                n: word(s.n, "weights")?,
                kmax: word(s.kmax, "kmax")?,
            })
        };
        plans.push(CanvasPlan {
            dst: input + (index * canvas) as u64,
            plane_stride: word(plane, "plane")?,
            width: word(w, "width")?,
            height: word(h, "height")?,
            window: [
                word(left, "left")?,
                word(top, "top")?,
                word(win_w, "window width")?,
                word(win_h, "window height")?,
            ],
            fill: call.fill,
            roi: [word(r.roi[0], "x0")?, word(r.roi[1], "y0")?],
            x: set(x)?,
            y: set(y)?,
        });
    }
    Ok(plans)
}

#[cfg(test)]
mod tests;
