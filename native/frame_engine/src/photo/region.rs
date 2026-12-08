//! The round of the branch `region`: a detector run inside each box the request gives.
//!
//! Each given box (the stored boxes' rectangles of [`Cut`]) is cut from the frame the photo still
//! holds, letterboxed into a slice of its own and sent as one call; the calls go out together
//! through the late round's staging, so they stay within the photo's window. The answers settle
//! in the order of the given boxes into `region_boxes`, `region_scores`, `region_classes` and
//! `region_counts`. A call the model server rejects, or an answer that is not a detection
//! tensor, ends the branch `model_error`, naming the box; the photo goes on.

use std::sync::Arc;

use super::calls::Answer;
use super::clock::{DETECT, LETTERBOX};
use super::cut::Cut;
use super::device::Device;
use super::late::LateCall;
use super::rounds::Work;
use super::{Stop, engine};
use crate::branches::detect::OUTPUT;
use crate::branches::region;
use crate::wire::EnginePlan;
use crate::wire::branch_status::{BranchState, MODEL_ERROR};

/// The owner of the branch's calls and the name of its state.
const BRANCH: &str = "region";

impl<D: Device> Work<'_, D> {
    /// Cut, send and settle the detector's calls for every rectangle of `cut`; nothing when the
    /// plan does not run `region`.
    ///
    /// # Errors
    ///
    /// A slice that cannot be staged, a launch job's failure, or a model server that is gone
    /// (each fails the photo); a rectangle with no area is an engine fault.
    pub async fn run_region(
        &mut self,
        plan: &EnginePlan,
        cut: &Cut,
        frame: &Arc<D::Frame>,
    ) -> Result<(), Stop> {
        let (true, Some(spec)) = (plan.runs(BRANCH), &plan.region_detector) else {
            return Ok(());
        };
        let canvases = cut
            .rects
            .iter()
            .map(|rect| region::canvas(spec, *rect))
            .collect::<Result<Vec<_>, _>>()
            .map_err(engine)?;
        let calls = canvases
            .iter()
            .map(|c| LateCall {
                call: (
                    BRANCH,
                    DETECT,
                    spec.model.as_str(),
                    c.input.clone(),
                    &[OUTPUT],
                ),
                fill: Some(c.fill),
                resamples: vec![c.resample],
                stage: LETTERBOX,
            })
            .collect();
        let sent = self.late_round1(frame, calls).await?;
        let mut found = Vec::with_capacity(sent.len());
        for (k, ((_, id), canvas)) in sent.iter().zip(&canvases).enumerate() {
            let settled = match self.calls.result(self.clock, *id).await? {
                Answer::Outputs(out) => region::settle(&out, spec, canvas),
                Answer::Rejected(why) => Err(format!("model call failed: {why}")),
            };
            match settled {
                Ok(f) => found.push(f),
                Err(why) => {
                    tracing::warn!("region: box {k}: {why}");
                    self.answers
                        .stop(&mut self.calls, BRANCH, BranchState::Error(MODEL_ERROR));
                    return Ok(());
                }
            }
        }
        self.answers.out.extend(region::outputs(&found));
        self.answers
            .states
            .insert(BRANCH.to_owned(), BranchState::Ok);
        Ok(())
    }
}
