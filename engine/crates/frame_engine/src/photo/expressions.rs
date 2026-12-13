//! The `expressions` branch's steps in one photo's flow (plan 17 section 3.2): its round 2 (the
//! landmarker crops warped from the frame by launch jobs, staged within the photo's window, and the
//! landmarker calls), then its finish (each face's points made into the blendshape model's values on
//! the host, written into slices by upload jobs, the blendshape calls, the two tensors).
//!
//! In ingest mode the faces are the `faces` branch's and the round runs after its settle; in
//! `given` mode they are the plan's. A rejected landmarker or blendshape call fails `expressions`
//! (`model_error`); the photo goes on.

use std::iter::Peekable;
use std::sync::Arc;
use std::time::Instant;

use super::calls::{Answer, CallId};
use super::clock::{EXPRESSION_CROP, EXPRESSION_LANDMARKS, EXPRESSION_SCORES};
use super::device::{Device, LaunchJob, Upload, Warp, WarpKind};
use super::rounds::Work;
use super::{Stop, engine, job_failed};
use crate::branches::expressions::{self, Chunk, Face, LANDMARK_OUTPUTS, PRESENCE_MIN, Plan};
use crate::wire::branch_status::{BranchState, MODEL_ERROR};
use crate::wire::plan::ExpressionSpec;

/// What the round left in flight: the plan of the faces and one landmarker call per chunk.
pub(super) struct ExpressionRound2 {
    spec: ExpressionSpec,
    plan: Plan,
    calls: Vec<CallId>,
}

const OWNER: &str = "expressions";

impl<D: Device> Work<'_, D> {
    /// Round 2 (`expressions`): the crops of the faces judged, in chunks of the plan's batch, staged
    /// within the photo's window and written by launch jobs; the landmarker calls go out.
    pub async fn round2_expressions(
        &mut self,
        spec: &ExpressionSpec,
        faces: &[Face],
        frame: &Arc<D::Frame>,
    ) -> Result<ExpressionRound2, Stop> {
        let scale = (
            f64::from(self.photo.0) / f64::from(self.size.0.max(1)),
            f64::from(self.photo.1) / f64::from(self.size.1.max(1)),
        );
        let plan = expressions::plan(faces, spec, scale);
        let mut calls = Vec::with_capacity(plan.chunks.len());
        let mut chunks = plan.chunks.clone().into_iter().peekable();
        while chunks.peek().is_some() {
            let (batch, warps) = self.stage_crops(&mut chunks).await?;
            let job = LaunchJob {
                frame: Arc::clone(frame),
                writes: Vec::new(),
                warps,
                blur: Vec::new(),
                blur_stage: EXPRESSION_CROP,
                exposure: false,
                signals: None,
                request: Arc::clone(&self.request),
            };
            let launched = self.launch_waited(EXPRESSION_CROP, job).await?;
            for (chunk, slice) in batch.into_iter().zip(launched.warped) {
                let outputs = LANDMARK_OUTPUTS.to_vec();
                let id = self.calls.send(
                    OWNER,
                    EXPRESSION_LANDMARKS,
                    &spec.landmarker,
                    chunk.input,
                    slice,
                    outputs,
                );
                calls.push(id);
            }
        }
        Ok(ExpressionRound2 {
            spec: spec.clone(),
            plan,
            calls,
        })
    }

    /// The crop chunks that fit the photo's window now (at least one when any is left), and the
    /// warps of their slices.
    async fn stage_crops(
        &mut self,
        chunks: &mut Peekable<std::vec::IntoIter<Chunk>>,
    ) -> Result<(Vec<Chunk>, Vec<Warp<D::Input>>), Stop> {
        let mut batch = Vec::new();
        let mut warps = Vec::new();
        while let Some(next) = chunks.peek() {
            let (bytes, staged) = (next.input.bytes(), !batch.is_empty());
            let Some(slice) = self
                .calls
                .stage_next(self.clock, bytes, EXPRESSION_CROP, staged)
                .await?
            else {
                break;
            };
            if let Some(chunk) = chunks.next() {
                warps.push(Warp {
                    input: slice,
                    kind: WarpKind::Faces(chunk.warps.clone()),
                    stage: EXPRESSION_CROP,
                });
                batch.push(chunk);
            }
        }
        Ok((batch, warps))
    }

    /// Finish (`expressions`): the landmarker's answers, the values of every face it found, the
    /// blendshape calls in chunks of the plan's batch, then the two tensors.
    pub async fn finish_expressions(&mut self, round: ExpressionRound2) -> Result<(), Stop> {
        let ExpressionRound2 { spec, plan, calls } = round;
        if !self.answers.running(OWNER) {
            return Ok(());
        }
        let spec = &spec;
        let mut found: Vec<(usize, Vec<u8>)> = Vec::new();
        for (chunk, id) in plan.chunks.iter().zip(calls) {
            let Some(outputs) = self.answer(id, "landmarker").await? else {
                return Ok(());
            };
            let meshes = expressions::meshes(&outputs, chunk.faces.len()).map_err(engine)?;
            for (&face, mesh) in chunk.faces.iter().zip(&meshes) {
                if let (Some(crop), true) = (&plan.crops[face], mesh.presence > PRESENCE_MIN)
                    && let Some(values) = expressions::values(crop, mesh)
                {
                    found.push((face, values));
                }
            }
        }
        let mut scored: Vec<Option<[f32; 2]>> = vec![None; plan.crops.len()];
        for group in found.chunks(spec.batch.max(1) as usize) {
            let Some(rows) = self.score(spec, group).await? else {
                return Ok(());
            };
            for ((face, _), row) in group.iter().zip(rows) {
                scored[*face] = Some(row);
            }
        }
        self.answers.out.extend(expressions::outputs(&scored));
        Ok(())
    }

    /// One blendshape call over `group` (each face's index and values): a slice staged in the
    /// photo's window, the values written into it by an upload job (one wait), the call, its answer.
    /// `None` when the call was rejected (the branch stopped).
    async fn score(
        &mut self,
        spec: &ExpressionSpec,
        group: &[(usize, Vec<u8>)],
    ) -> Result<Option<Vec<[f32; 2]>>, Stop> {
        let input = expressions::values_input(group.len());
        let bytes: Vec<u8> = group.iter().flat_map(|(_, v)| v.iter().copied()).collect();
        let slice = self
            .calls
            .stage(self.clock, input.bytes(), EXPRESSION_SCORES)
            .await?;
        self.clock.enter(EXPRESSION_SCORES);
        let started = Instant::now();
        let upload = Upload { slice, bytes };
        let slice = self
            .device
            .upload(upload, &self.cancel)
            .map_err(|e| Stop::Fail(job_failed(EXPRESSION_SCORES, &e)))?
            .wait()
            .await
            .map_err(|e| Stop::Fail(job_failed(EXPRESSION_SCORES, &e)))??;
        self.clock
            .add(EXPRESSION_SCORES, started.elapsed().as_secs_f64());
        let outputs = expressions::SCORE_OUTPUTS.to_vec();
        let id = self.calls.send_values(
            OWNER,
            EXPRESSION_SCORES,
            &spec.blendshapes,
            input,
            slice,
            outputs,
        );
        let Some(answer) = self.answer(id, "blendshape model").await? else {
            return Ok(None);
        };
        expressions::scores(&answer, group.len())
            .map(Some)
            .map_err(engine)
    }

    /// A call's outputs, or `None` after a rejected call stopped the branch (`model_error`).
    async fn answer(
        &mut self,
        id: CallId,
        what: &str,
    ) -> Result<Option<Vec<gpu_frame::OutputTensor>>, Stop> {
        match self.calls.result(self.clock, id).await? {
            Answer::Outputs(out) => Ok(Some(out)),
            Answer::Rejected(why) => {
                tracing::warn!("expressions: {what} call failed: {why}");
                let state = BranchState::Error(MODEL_ERROR);
                self.answers.stop(&mut self.calls, OWNER, state);
                Ok(None)
            }
        }
    }
}
