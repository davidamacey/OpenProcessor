//! The one-network row sessions (the image encoders, the plate reader, the OCR networks) as
//! [`RowsRun`]: each wraps the family's device session with the counters of its model, so an FP16
//! batch that overflowed and was rerun in FP32 shows up in `op_frame_engine_model_fp16_fallbacks`
//! and `op_frame_engine_model_fp16_reruns` exactly as the detectors' and face networks' do. An FP32
//! session never falls back and counts nothing. The OCR networks lower an input shape on its first
//! call: such a call is counted in `op_frame_engine_model_shape_loads` and its seconds in
//! `op_frame_engine_model_shape_load_seconds`.

use std::time::Instant;

use gpu_nn::net::cuda::DeviceSource;
use gpu_runtime::Fault;
use ppocr_rs::buckets::Shape;

use super::{Reruns, ShapeLoads};
use crate::models::rows::{BestRows, RowsRun};
use crate::models::wired::fault;

/// A device session of a family and the counters of its model.
pub(super) struct Counted<S> {
    pub(super) session: S,
    pub(super) reruns: Reruns,
    /// The shape-load counters, for a session that lowers a shape on its first call.
    pub(super) loads: Option<ShapeLoads>,
}

impl Counted<ppocr_rs::exec::DeviceSession> {
    /// Runs `call` at `shape`, counting it as a shape load when the session does not hold `shape`.
    fn at_shape<T>(
        &mut self,
        shape: Shape,
        call: impl FnOnce(&mut ppocr_rs::exec::DeviceSession) -> T,
    ) -> T {
        let new = self.session.program(shape).is_none();
        let started = Instant::now();
        let out = call(&mut self.session);
        if let Some(loads) = self.loads.as_ref().filter(|_| new) {
            loads.record(started.elapsed());
        }
        out
    }
}

impl RowsRun for Counted<vit_rs::exec::DeviceSession> {
    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let hw = match trailing {
            [3, h, w] => usize::try_from(*h).ok().zip(usize::try_from(*w).ok()),
            _ => None,
        }
        .ok_or_else(|| Fault::Failed(format!("a PE input of shape {trailing:?}")))?;
        let out = self
            .session
            .run_from_device_at(hw, batch, parts)
            .map_err(|e| fault(&e))?;
        self.reruns.record(out.fell_back, out.reran);
        Ok(out.rows)
    }
}

impl RowsRun for Counted<vit_rs::clip::DeviceSession> {
    fn rows(
        &mut self,
        _trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let out = self
            .session
            .run_image_from_device_at(batch, parts)
            .map_err(|e| fault(&e))?;
        self.reruns.record(out.fell_back, out.reran);
        Ok(out.rows)
    }
}

impl RowsRun for Counted<vit_rs::cct::exec::DeviceSession> {
    fn rows(
        &mut self,
        _trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let out = self
            .session
            .run_from_device_at(batch, parts)
            .map_err(|e| fault(&e))?;
        self.reruns.record(out.fell_back, out.reran);
        Ok(out.rows)
    }
}

impl RowsRun for Counted<ppocr_rs::exec::DeviceSession> {
    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let shape = ocr_shape(trailing)?;
        let out = self
            .at_shape(shape, |s| s.run_from_device_at(shape, batch, parts))
            .map_err(|e| fault(&e))?;
        self.reruns.record(out.fell_back, out.reran);
        Ok(out.rows)
    }

    fn best_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[DeviceSource],
    ) -> Result<Option<BestRows>, Fault> {
        let shape = match trailing {
            [3, 48, w] => Shape::rec(usize::try_from(*w).unwrap_or(0)),
            other => {
                return Err(Fault::Failed(format!(
                    "a recogniser input of shape {other:?}"
                )));
            }
        }
        .map_err(|e| fault(&e))?;
        let out = self
            .at_shape(shape, |s| {
                s.best_classes_from_device_at(shape, batch, parts)
            })
            .map_err(|e| fault(&e))?;
        self.reruns.record(out.fell_back, out.reran);
        Ok(Some((out.classes, out.scores)))
    }
}

/// The OCR network input a call's trailing shape names: a recogniser line (height 48) or a
/// detector map.
fn ocr_shape(trailing: &[i64]) -> Result<Shape, Fault> {
    let dims: Vec<usize> = trailing
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(0))
        .collect();
    match dims.as_slice() {
        [3, 48, w] => Shape::rec(*w),
        [3, h, w] => Shape::det(*h, *w),
        other => return Err(Fault::Failed(format!("an OCR input of shape {other:?}"))),
    }
    .map_err(|e| fault(&e))
}
