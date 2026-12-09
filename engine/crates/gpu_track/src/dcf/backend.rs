//! The backend seam of the visual tracker and the adapter that makes one a [`Visual`].

use super::params::DcfParams;
use crate::BBox;
use crate::visual::{Localization, ResponseMap, Visual};

/// A refused or failed visual-tracker operation.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum DcfError {
    /// The configuration does not select the correlation-filter tracker.
    #[error("the configuration's visualTrackerType is not the correlation filter")]
    NotConfigured,
    /// The frame's pixel buffer does not match its size.
    #[error("a {width} x {height} RGB frame needs {expected} bytes, got {got}")]
    FrameSize {
        /// Width in pixels.
        width: usize,
        /// Height in pixels.
        height: usize,
        /// Bytes needed.
        expected: usize,
        /// Bytes given.
        got: usize,
    },
    /// More targets than `maxTargetsPerStream` asked for a filter.
    #[error("no free filter slot: the backend holds {capacity} targets")]
    Capacity {
        /// The slot count.
        capacity: usize,
    },
}

/// The search region of a box, `[left, top, width, height]` in frame pixels: centred on the box,
/// grown by `padding_scale * sqrt(w * h)` in width and in height.
#[must_use]
pub fn search_region(bbox: &BBox, padding_scale: f32) -> [f32; 4] {
    let grow = padding_scale * (bbox.width.max(0.0) * bbox.height.max(0.0)).sqrt();
    let (w, h) = (bbox.width + grow, bbox.height + grow);
    let (cx, cy) = (bbox.left + bbox.width / 2.0, bbox.top + bbox.height / 2.0);
    [cx - w / 2.0, cy - h / 2.0, w, h]
}

/// One target to localize.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request {
    /// The target id.
    pub id: u64,
    /// Its search region ([`search_region`]).
    pub region: [f32; 4],
}

/// One target to learn from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Update {
    /// The target id; one without a filter gets one.
    pub id: u64,
    /// Its search region on the settled box.
    pub region: [f32; 4],
}

/// A backend's answer for one target.
#[derive(Debug, Clone, PartialEq)]
pub struct Raw {
    /// Displacement of the response peak, in feature pixels (columns, rows).
    pub displacement: (f32, f32),
    /// The response at the peak.
    pub peak: f32,
    /// The real part of the response, `n * n` row-major.
    pub map: Vec<f32>,
}

/// Where the filters live and the kernels run: the host emulation, or a device.
pub trait VisualBackend {
    /// What a frame is for this backend (host pixels, a device buffer).
    type Frame: ?Sized;
    /// Why a call failed.
    type Error;

    /// The parameters the backend was built with.
    fn params(&self) -> &DcfParams;

    /// Responses for the requests, in order; `None` for a target with no filter or a region the
    /// frame does not reach.
    ///
    /// # Errors
    /// The backend's own.
    fn localize(
        &mut self,
        frame: &Self::Frame,
        requests: &[Request],
    ) -> Result<Vec<Option<Raw>>, Self::Error>;

    /// Moves each target's filter toward its patch in `frame` (a new target's filter is the patch).
    ///
    /// # Errors
    /// The backend's own.
    fn learn(&mut self, frame: &Self::Frame, updates: &[Update]) -> Result<(), Self::Error>;

    /// Frees the filters of ended targets.
    fn forget(&mut self, ids: &[u64]);
}

/// The correlation-filter tracker over a backend.
#[derive(Debug)]
pub struct Dcf<B> {
    backend: B,
}

impl<B: VisualBackend> Dcf<B> {
    /// A tracker over `backend`.
    #[must_use]
    pub fn new(backend: B) -> Self {
        Self { backend }
    }

    /// The tracker's [`Visual`] for one frame.
    pub fn frame<'a>(&'a mut self, frame: &'a B::Frame) -> DcfFrame<'a, B> {
        DcfFrame { dcf: self, frame }
    }

    /// The backend.
    #[must_use]
    pub fn backend(&self) -> &B {
        &self.backend
    }
}

/// The visual tracker bound to one frame.
#[derive(Debug)]
pub struct DcfFrame<'a, B: VisualBackend> {
    dcf: &'a mut Dcf<B>,
    frame: &'a B::Frame,
}

impl<B: VisualBackend> Visual for DcfFrame<'_, B> {
    type Error = B::Error;

    fn localize(&mut self, targets: &[(u64, BBox)]) -> Result<Vec<Option<Localization>>, B::Error> {
        let params = self.dcf.backend.params();
        let (n, scale) = (params.n, params.padding_scale);
        let requests: Vec<Request> = targets
            .iter()
            .map(|(id, bbox)| Request {
                id: *id,
                region: search_region(bbox, scale),
            })
            .collect();
        let raw = self.dcf.backend.localize(self.frame, &requests)?;
        Ok(requests
            .iter()
            .zip(raw)
            .map(|(request, raw)| {
                let raw = raw?;
                let step = (request.region[2] / n as f32, request.region[3] / n as f32);
                Some(Localization {
                    shift: (raw.displacement.0 * step.0, raw.displacement.1 * step.1),
                    confidence: raw.peak.clamp(0.0, 1.0),
                    response: ResponseMap::new(n, step, raw.map, raw.peak),
                })
            })
            .collect())
    }

    fn learn(&mut self, targets: &[(u64, BBox)]) -> Result<(), B::Error> {
        let scale = self.dcf.backend.params().padding_scale;
        let updates: Vec<Update> = targets
            .iter()
            .map(|(id, bbox)| Update {
                id: *id,
                region: search_region(bbox, scale),
            })
            .collect();
        self.dcf.backend.learn(self.frame, &updates)
    }

    fn forget(&mut self, ids: &[u64]) {
        self.dcf.backend.forget(ids);
    }
}
