//! The `signals` branch in one photo's flow: one launch job that resamples the frame to the long
//! edge R5 measures at and answers its five sums (`branches/signals.rs`). It has no model call and
//! needs no other branch, so the job goes out as soon as the round-1 calls are sent and is
//! collected in the finish: it runs while the photo waits for its models. A signal that cannot be
//! made fails this branch only; memory and a lost context fail the photo under the fault rule, as
//! in every other job.

use std::sync::Arc;
use std::time::Instant;

use gpu_frame::JobHandle;

use super::clock::{BLUR, SIGNALS};
use super::device::{Device, LaunchJob, Launched};
use super::rounds::Work;
use super::{Stop, job_failed, settle_job_time};
use crate::branches::signals;
use crate::fault::GpuFault;
use crate::wire::branch_status::{BranchState, IMAGE_FAILED};

/// The branch's name in `branch_status`.
const BRANCH: &str = "signals";

/// The `signals` job in flight.
pub(super) type SignalsInFlight<I> = JobHandle<Result<Launched<I>, GpuFault>>;

impl<D: Device> Work<'_, D> {
    /// Start the job of the photo's `quality_sums` on the launch pool; `None` when the picture the
    /// sums are taken from cannot be planned, which ends the branch `image_failed`.
    ///
    /// # Errors
    ///
    /// The launch pool did not take the job, which fails the photo.
    pub fn start_signals(
        &mut self,
        frame: &Arc<D::Frame>,
    ) -> Result<Option<SignalsInFlight<D::Input>>, Stop> {
        let (w, h) = self.size;
        let picture = match signals::plan(w, h) {
            Ok(picture) => picture,
            Err(e) => {
                tracing::warn!("no quality signals for this photo: {e}");
                self.fail_signals();
                return Ok(None);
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
        self.device
            .launch(job, &self.cancel)
            .map(Some)
            .map_err(|e| Stop::Fail(job_failed(SIGNALS, &e)))
    }

    /// Finish (`signals`): the sums, or the branch ended `image_failed`. The stage's seconds are
    /// the job's own and any longer wait for it here; what the photo did beside the job is
    /// counted under its own stages.
    ///
    /// # Errors
    ///
    /// The job's own failure (`gpu_memory`, a lost context, a cancelled or panicked job), which
    /// fails the photo.
    pub async fn finish_signals(&mut self, job: SignalsInFlight<D::Input>) -> Result<(), Stop> {
        self.clock.enter(SIGNALS);
        let waiting = Instant::now();
        let result = job
            .wait()
            .await
            .map_err(|e| Stop::Fail(job_failed(SIGNALS, &e)))?;
        match result {
            Ok(launched) => {
                settle_job_time(self.clock, waiting.elapsed().as_secs_f64(), launched.stages);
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
