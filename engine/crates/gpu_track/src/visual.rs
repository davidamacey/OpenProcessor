//! The seam between the tracker and a visual tracker: what the tracker asks of one and what it
//! gets back.
//!
//! The tracker calls [`Visual::localize`] once per frame with every target's predicted box, uses
//! the answers for association (the visual similarity of a pair) and for the state update (the
//! localization as a measurement, and the tracker confidence that keeps a missed target active),
//! and calls [`Visual::learn`] with the boxes it settled on. [`NoVisual`] is the absence of a
//! visual tracker (`visualTrackerType: 0`): nothing is localized and a missed target goes to shadow
//! mode at once.

use std::convert::Infallible;

use crate::BBox;

/// A circular correlation response over the search region of one target.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseMap {
    n: usize,
    /// Frame pixels per feature pixel, horizontally and vertically.
    scale: (f32, f32),
    values: Vec<f32>,
    peak: f32,
}

impl ResponseMap {
    /// A map of `n x n` real samples (row-major, the origin at `(0, 0)`, displacements above `n / 2`
    /// wrapping to negative) whose feature pixel is `scale` frame pixels; `peak` is its maximum.
    ///
    /// # Panics
    ///
    /// When `values` does not hold `n * n` samples.
    #[must_use]
    pub fn new(n: usize, scale: (f32, f32), values: Vec<f32>, peak: f32) -> Self {
        assert_eq!(values.len(), n * n, "a response map is n x n");
        Self {
            n,
            scale,
            values,
            peak,
        }
    }

    /// The response at a displacement of `(dx, dy)` frame pixels from the search region's centre,
    /// over the map's peak, clamped to 0 to 1: how much of the best match's evidence a candidate at
    /// that displacement has. Bilinear between samples; a displacement outside the region is 0.
    #[must_use]
    pub fn similarity_at(&self, dx: f32, dy: f32) -> f32 {
        if self.peak <= 0.0 || self.n == 0 {
            return 0.0;
        }
        let half = self.n as f32 / 2.0;
        let (fx, fy) = (dx / self.scale.0, dy / self.scale.1);
        if !(fx.abs() <= half && fy.abs() <= half) {
            return 0.0;
        }
        let n = self.n as i64;
        let at = |y: i64, x: i64| self.values[(y.rem_euclid(n) * n + x.rem_euclid(n)) as usize];
        let (x0, y0) = (fx.floor(), fy.floor());
        let (ax, ay) = (fx - x0, fy - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let top = at(y0, x0) * (1.0 - ax) + at(y0, x0 + 1) * ax;
        let bottom = at(y0 + 1, x0) * (1.0 - ax) + at(y0 + 1, x0 + 1) * ax;
        ((top * (1.0 - ay) + bottom * ay) / self.peak).clamp(0.0, 1.0)
    }
}

/// Where the visual tracker finds one target.
#[derive(Debug, Clone, PartialEq)]
pub struct Localization {
    /// Movement of the target from its predicted box, in frame pixels (right, down).
    pub shift: (f32, f32),
    /// The visual tracking confidence, 0 to 1: the response peak.
    pub confidence: f32,
    /// The response over the search region, centred on the predicted box.
    pub response: ResponseMap,
}

/// A visual tracker as the tracker uses it.
pub trait Visual {
    /// Why a call failed.
    type Error;

    /// Localizes each `(target id, predicted box)` in the current frame. The answer holds one entry
    /// per target, in order; `None` for a target the visual tracker cannot place (no filter yet, an
    /// empty box, a search region outside the frame).
    ///
    /// # Errors
    /// The visual tracker's own.
    fn localize(
        &mut self,
        targets: &[(u64, BBox)],
    ) -> Result<Vec<Option<Localization>>, Self::Error>;

    /// Learns each target's appearance from its settled box in the current frame; a target with no
    /// filter yet gets one.
    ///
    /// # Errors
    /// The visual tracker's own.
    fn learn(&mut self, targets: &[(u64, BBox)]) -> Result<(), Self::Error>;

    /// Drops the filters of ended targets.
    fn forget(&mut self, ids: &[u64]);
}

/// No visual tracker.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoVisual;

impl Visual for NoVisual {
    type Error = Infallible;

    fn localize(
        &mut self,
        targets: &[(u64, BBox)],
    ) -> Result<Vec<Option<Localization>>, Infallible> {
        Ok(vec![None; targets.len()])
    }

    fn learn(&mut self, _targets: &[(u64, BBox)]) -> Result<(), Infallible> {
        Ok(())
    }

    fn forget(&mut self, _ids: &[u64]) {}
}
