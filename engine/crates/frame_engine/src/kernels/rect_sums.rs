//! The sums over rectangles of a frame: the Laplacian pair of `lap_sums` (`kernels/prep.cu`) and,
//! on request, the dark and bright counts of `exposure_rects` (`kernels/signals.cu`) over the same
//! rectangles, on one upload of the rectangles and one wait for the stream.

use std::sync::Arc;

use gpu_frame::{DeviceBuf, DeviceRange, FramePool, KernelArg, Stream};

use super::{FrameRef, PrepKernels, Staging, int, lap_launch, lap_values, rect_blob};
use crate::fault::GpuFault;

/// What [`PrepKernels::rect_sums`] read back, one pair per rectangle in the order sent.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct RectSums {
    /// `(sum, sum of squares)` of the Laplacian.
    pub laplacian: Vec<[i64; 2]>,
    /// `(dark, bright)` counts of the grey values at or below `signals::EXPOSURE_LOW` and at or
    /// above `signals::EXPOSURE_HIGH`; empty when the exposure was not asked for.
    pub exposure: Vec<[i64; 2]>,
}

impl PrepKernels {
    /// The Laplacian sums of each rectangle (`x1, y1, x2, y2`, clamped and not empty), waited for.
    ///
    /// # Errors
    ///
    /// A rectangle does not fit 32 bits, or an allocation, copy or launch fails.
    pub fn lap_sums(
        &self,
        pool: &FramePool,
        stream: &Arc<Stream>,
        staging: &mut Staging,
        frame: &dyn FrameRef,
        rects: &[[i64; 4]],
    ) -> Result<Vec<[i64; 2]>, GpuFault> {
        Ok(self
            .rect_sums(pool, stream, staging, frame, rects, false)?
            .laplacian)
    }

    /// The sums of each rectangle (`x1, y1, x2, y2`, clamped and not empty) of `frame`: the
    /// Laplacian pair of `lap_sums` and, when `exposure` is set, the dark and bright counts of
    /// `exposure_rects` over the same rectangles, on one upload of the rectangles and one wait.
    ///
    /// # Errors
    ///
    /// A rectangle does not fit 32 bits, or an allocation, copy or launch fails.
    pub fn rect_sums(
        &self,
        pool: &FramePool,
        stream: &Arc<Stream>,
        staging: &mut Staging,
        frame: &dyn FrameRef,
        rects: &[[i64; 4]],
        exposure: bool,
    ) -> Result<RectSums, GpuFault> {
        if rects.is_empty() {
            return Ok(RectSums::default());
        }
        let blob = rect_blob(rects)?;
        let on_card = pool.alloc(blob.len(), stream)?;
        stream.copy_from_host(&on_card, 0, &blob)?;
        let out = pool.alloc(rects.len() * 16, stream)?;
        stream.memset(&out, 0, out.len(), 0)?;
        let args = |out: &DeviceBuf| -> Result<[KernelArg; 6], GpuFault> {
            Ok([
                KernelArg::U64(frame.device_addr()),
                KernelArg::I32(int(i64::from(frame.height()), "frame height")?),
                KernelArg::I32(int(i64::from(frame.width()), "frame width")?),
                KernelArg::U64(on_card.device_addr()),
                KernelArg::I32(int(rects.len() as i64, "rectangles")?),
                KernelArg::U64(out.device_addr()),
            ])
        };
        let launch = lap_launch(rects.len())?;
        self.lap_sums.launch(&launch, stream, &args(&out)?)?;
        let counted = if exposure {
            let counts = pool.alloc(rects.len() * 16, stream)?;
            stream.memset(&counts, 0, counts.len(), 0)?;
            self.exposure_rects
                .launch(&launch, stream, &args(&counts)?)?;
            Some(counts)
        } else {
            None
        };
        let pinned = staging.at_least(out.len())?;
        let bytes = stream.copy_to_pinned(&out, 0, pinned, out.len())?.wait()?;
        let laplacian = lap_values(bytes);
        // the wait above covers the exposure launch, queued before the copy on the same stream
        let exposure = match counted {
            Some(counts) => lap_values(&stream.read_to_host(&counts)?),
            None => Vec::new(),
        };
        Ok(RectSums {
            laplacian,
            exposure,
        })
    }
}
