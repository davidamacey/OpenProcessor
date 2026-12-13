//! The `signals` branch in one photo's flow: one launch job that resamples the frame to the long
//! edge R5 measures at and answers its five sums (`branches/signals.rs`). It has no model call and
//! needs no other branch, so the job goes out after every other branch's work has started and its
//! seconds overlap their calls. A signal that cannot be made fails this branch only; memory and a
//! lost context fail the photo under the fault rule, as in every other job.

use std::sync::Arc;
use std::time::Instant;

use super::clock::{BLUR, SIGNALS};
use super::device::{Device, LaunchJob};
use super::rounds::Work;
use super::{Stop, job_failed, settle_job_time};
use crate::branches::signals;
use crate::fault::GpuFault;
use crate::wire::branch_status::{BranchState, IMAGE_FAILED};

/// The branch's name in `branch_status`.
const BRANCH: &str = "signals";

impl<D: Device> Work<'_, D> {
    /// Make the photo's `quality_sums`, or end the branch `image_failed` (the picture the sums
    /// are taken from could not be made).
    ///
    /// # Errors
    ///
    /// The job's own failure (`gpu_memory`, a lost context, a cancelled or panicked job), which
    /// fails the photo.
    pub async fn run_signals(&mut self, frame: &Arc<D::Frame>) -> Result<(), Stop> {
        let (w, h) = self.size;
        let picture = match signals::plan(w, h) {
            Ok(picture) => picture,
            Err(e) => {
                tracing::warn!("no quality signals for this photo: {e}");
                self.fail_signals();
                return Ok(());
            }
        };
        let job = LaunchJob {
            frame: Arc::clone(frame),
            writes: Vec::new(),
            warps: Vec::new(),
            blur: Vec::new(),
            blur_stage: BLUR,
            exposure: false,
            signals: Some(picture),
            request: Arc::clone(&self.request),
        };
        self.clock.enter(SIGNALS);
        let started = Instant::now();
        let handle = self
            .device
            .launch(job, &self.cancel)
            .map_err(|e| Stop::Fail(job_failed(SIGNALS, &e)))?;
        let result = handle
            .wait()
            .await
            .map_err(|e| Stop::Fail(job_failed(SIGNALS, &e)))?;
        match result {
            Ok(launched) => {
                settle_job_time(self.clock, started.elapsed().as_secs_f64(), launched.stages);
                match launched.signals {
                    Some(found) => self.answers.out.extend(signals::outputs(found)),
                    None => self.fail_signals(),
                }
                Ok(())
            }
            Err(GpuFault::Failed(detail)) => {
                tracing::warn!("no quality signals for this photo: {detail}");
                self.fail_signals();
                Ok(())
            }
            Err(fault) => Err(fault.into()),
        }
    }

    fn fail_signals(&mut self) {
        self.answers
            .stop(&mut self.calls, BRANCH, BranchState::Error(IMAGE_FAILED));
    }
}
