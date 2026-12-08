//! The renditions' steps in one photo's flow (`frame_engine/branches/derivatives.py`): the job
//! goes to the launch pool after the round-2 model calls went out, so its resamples and encodes
//! overlap them; the finish collects the JPEGs in plan order. A failed encode fails the photo
//! under the fault rule (`gpu_memory` for memory), not a model call.

use std::sync::Arc;

use gpu_frame::{Chroma, JobHandle};

use super::clock::{DERIVATIVE_JPEG, DERIVATIVE_RENDER};
use super::derived_flow::DerivedWork;
use super::device::Device;
use super::rounds::Work;
use super::{Stop, engine, job_failed};
use crate::branches::derivatives::{self, Rendered, RenditionJob};
use crate::fault::GpuFault;
use crate::wire::plan::RenditionSpec;

/// The rendition job in flight.
pub(super) type RenditionsInFlight = JobHandle<Result<Rendered, GpuFault>>;

impl<D: Device> Work<'_, D> {
    /// Start the renditions `specs` of `frame` on the launch pool, and the placeholder's picture
    /// when the photo carries `derived`; `None` when there is nothing to make.
    pub fn start_renditions(
        &self,
        specs: &[RenditionSpec],
        frame: &Arc<D::Frame>,
    ) -> Result<Option<RenditionsInFlight>, Stop> {
        let wants_placeholder = self.derived.is_some();
        if specs.is_empty() && !wants_placeholder {
            return Ok(None);
        }
        let (w, h) = self.size;
        let chroma = self
            .derived
            .as_ref()
            .map_or_else(Chroma::default, DerivedWork::chroma);
        let renditions = derivatives::plan(w, h, specs, chroma).map_err(engine)?;
        let placeholder = if wants_placeholder {
            derivatives::plan_placeholder(w, h).map_err(engine)?
        } else {
            None
        };
        let job = RenditionJob {
            frame: Arc::clone(frame),
            renditions,
            placeholder,
            request: Arc::clone(&self.request),
        };
        self.device
            .renditions(job, &self.cancel)
            .map(Some)
            .map_err(|e| Stop::Fail(job_failed(DERIVATIVE_RENDER, &e)))
    }

    /// Finish (`derivatives`): the JPEGs, answered or, for a request with `derived`, written as
    /// its thumbnails with the placeholder's hash; and the job's seconds per stage.
    pub async fn finish_renditions(&mut self, job: RenditionsInFlight) -> Result<(), Stop> {
        self.clock.enter(DERIVATIVE_JPEG);
        let rendered = job
            .wait()
            .await
            .map_err(|e| Stop::Fail(job_failed(DERIVATIVE_JPEG, &e)))??;
        self.clock.merge(rendered.stages);
        if self.derived.is_some() {
            self.encode_placeholder(rendered.placeholder).await?;
            return self.write_renditions(rendered.jpegs).await;
        }
        self.answers.out.push(derivatives::output(rendered.jpegs));
        Ok(())
    }
}
