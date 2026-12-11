//! The YOLO detectors (YOLO11, YOLO26, the plate detector) as a family of the in-process path
//! (card P2.4): wiring only, behind the existing [`gpu_runtime::ModelBuilder`] trait.
//!
//! [`YoloBuilder`] reads a converted model's manifest, checks its architecture is a detector
//! (`yolors::arch::Spec`) and lowers it at the manifest's input size, for the memory plan of the
//! session's arena. The wired session is [`yolors::exec::DeviceSession`]: the card runs the
//! network and its decode and NMS, and [`YoloForward`] gives the answer as the model server's
//! `output0`, `[rows, 300, 6]` rows of `[x1, y1, x2, y2, score, class]` in input pixels, zero padded,
//! which is what `branches::detect` reads.

use gpu_frame::CallSuppression;
use gpu_nn::net::Program;
use gpu_nn::net::cuda::{DeviceSource, shared_arena_bytes};
use gpu_nn::net::fp16::Precision;
use gpu_nn::shape::{Suppress, SuppressParams};
use gpu_runtime::{DeviceBackend, Fault};
use yolors::arch::{Spec, Task, lower};
use yolors::manifest::Manifest;
use yolors::{Answer, AnswerShape, SpecError};

use super::job::{InferJob, Outputs};
use super::wired::{
    Forward, SessionPlan, WiredBuilder, Wiring, dim, first_input_hw, first_inputs, fp32,
};

/// Rows the detector's `output0` carries per image (`dims: [300, 6]` of the tracked configs).
pub const OUTPUT_ROWS: usize = 300;
/// The name of the detector's output.
pub const OUTPUT: &str = "output0";

/// Why a detector is not served natively.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum YoloError {
    /// The manifest or its spec is not a network this build knows, or it cannot be lowered.
    #[error("yolo manifest: {0}")]
    Spec(#[from] SpecError),
    /// The network is not a box detector (the families of this model name serve boxes).
    #[error("{0:?} is not a box detector")]
    Task(Task),
}

/// The memory plan of one detector's session at the precision it serves: the one arena the session
/// allocates for every input shape it serves, which the governor's lease must equal.
pub struct YoloPlan {
    programs: Vec<((usize, usize), Program)>,
    precision: Precision,
}

impl YoloPlan {
    /// The input shapes the session serves, `(height, width)`, in the order they were given.
    #[must_use]
    pub fn shapes(&self) -> Vec<(usize, usize)> {
        self.programs.iter().map(|(hw, _)| *hw).collect()
    }
}

impl SessionPlan for YoloPlan {
    fn arena_bytes(&self, max_batch: u32) -> Result<u64, String> {
        let programs: Vec<&Program> = self.programs.iter().map(|(_, p)| p).collect();
        shared_arena_bytes(
            &programs,
            self.precision == Precision::Fp16,
            max_batch as usize,
        )
        .map_err(|e| e.to_string())
    }
}

/// Builds one YOLO detector.
pub type YoloBuilder<D> = WiredBuilder<D, YoloPlan>;

impl<D: DeviceBackend> YoloBuilder<D> {
    /// A builder of the detector `manifest` describes.
    ///
    /// # Errors
    ///
    /// [`YoloError::Spec`] when the manifest is not a YOLO network this build takes;
    /// [`YoloError::Task`] when it is not a box detector.
    pub fn new(manifest: &Manifest, wiring: Wiring<D>) -> Result<Self, YoloError> {
        Self::with_precision(manifest, wiring, Precision::Fp32)
    }

    /// [`Self::new`] for a detector the session serves at `precision`: its arena is planned for
    /// that precision.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn with_precision(
        manifest: &Manifest,
        wiring: Wiring<D>,
        precision: Precision,
    ) -> Result<Self, YoloError> {
        let spec = Spec::from_manifest(manifest)?;
        Self::with_spec_at(manifest, &spec, wiring, precision)
    }

    /// A builder of the detector `spec` (already checked against the family's template) at the
    /// manifest's input size.
    ///
    /// # Errors
    ///
    /// [`YoloError::Spec`] when the manifest has no input size or `spec` cannot be lowered;
    /// [`YoloError::Task`] when it is not a box detector.
    pub fn with_spec(
        manifest: &Manifest,
        spec: &Spec,
        wiring: Wiring<D>,
    ) -> Result<Self, YoloError> {
        Self::with_spec_at(manifest, spec, wiring, Precision::Fp32)
    }

    /// [`Self::with_spec`] for a detector the session serves at `precision`.
    ///
    /// # Errors
    ///
    /// As [`Self::with_spec`].
    pub fn with_spec_at(
        manifest: &Manifest,
        spec: &Spec,
        wiring: Wiring<D>,
        precision: Precision,
    ) -> Result<Self, YoloError> {
        let hw = manifest.input_hw()?;
        Self::with_shapes(spec, wiring, precision, &[hw])
    }

    /// A builder of the detector `spec` served at each of `shapes` (`(height, width)`, at least
    /// one) from one arena: the lease is the largest plan of the session's precision over every
    /// shape ([`gpu_nn::net::cuda::shared_arena_bytes`]).
    ///
    /// # Errors
    ///
    /// [`YoloError::Spec`] when a shape cannot be lowered or none was given; [`YoloError::Task`]
    /// when the network is not a box detector.
    pub fn with_shapes(
        spec: &Spec,
        wiring: Wiring<D>,
        precision: Precision,
        shapes: &[(usize, usize)],
    ) -> Result<Self, YoloError> {
        let first = *shapes.first().ok_or_else(|| {
            SpecError::Manifest("a detector is served at at least one shape".into())
        })?;
        let task = AnswerShape::of(spec, first).task;
        if task != Task::Detect {
            return Err(YoloError::Task(task));
        }
        let programs = shapes
            .iter()
            .map(|&hw| Ok((hw, lower(spec, hw)?.program)))
            .collect::<Result<Vec<_>, SpecError>>()?;
        Ok(Self::with_plan(
            YoloPlan {
                programs,
                precision,
            },
            wiring,
        ))
    }
}

/// A detector's session as the forward pass reads it: `batch` images of the shape `hw` (`(height,
/// width)`, one of the shapes the session was built for) from device ranges.
pub trait DetectRun: Send + 'static {
    /// The model's own suppression at `hw`; `None` when the session has no suppression of its own
    /// to set (an end-to-end head keeps its top rows).
    ///
    /// # Errors
    ///
    /// A shape the session was not built for, as the runtime's [`Fault`].
    fn suppression_defaults(&mut self, hw: (usize, usize))
    -> Result<Option<SuppressParams>, Fault>;

    /// Each image's answer; `suppression` is one row per image of the batch for a session that has
    /// suppression of its own, `None` for the model's own settings.
    ///
    /// # Errors
    ///
    /// The session's failure, as the runtime's [`Fault`].
    fn detect(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        parts: &[DeviceSource],
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault>;
}

impl DetectRun for Box<dyn DetectRun> {
    fn suppression_defaults(
        &mut self,
        hw: (usize, usize),
    ) -> Result<Option<SuppressParams>, Fault> {
        (**self).suppression_defaults(hw)
    }

    fn detect(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        parts: &[DeviceSource],
        suppression: Option<&[SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        (**self).detect(hw, batch, parts, suppression)
    }
}

/// How a batch's suppression is settled: the model's own, a row per image for the session's
/// suppression, or (a session with none to set) a floor and a row limit applied to its answers.
enum Setting {
    Own,
    Device(Vec<SuppressParams>),
    Narrow(Vec<CallSuppression>),
}

/// `ask` over the model's own `defaults`.
fn resolved(defaults: SuppressParams, ask: &CallSuppression) -> SuppressParams {
    SuppressParams {
        rule: Suppress {
            conf: ask.conf.unwrap_or(defaults.rule.conf),
            iou: ask.iou.unwrap_or(defaults.rule.iou),
            agnostic: ask.agnostic.unwrap_or(defaults.rule.agnostic),
        },
        max_det: ask.max_det.unwrap_or(defaults.max_det),
    }
}

/// `answer` with the rows at or below `conf` dropped and at most `max_det` kept (rows are best
/// first, and greedy suppression keeps the same boxes whatever floor is applied after it).
fn narrowed(mut answer: Answer, ask: &CallSuppression) -> Answer {
    if let Answer::Detections(d) = &mut answer {
        if let Some(conf) = ask.conf {
            d.rows.retain(|r| r.score > conf);
        }
        if let Some(max) = ask.max_det {
            d.rows.truncate(max as usize);
        }
    }
    answer
}

/// The forward pass of a detector: calls batched into one run, answered as `output0`.
pub struct YoloForward<R: DetectRun> {
    run: R,
}

impl<R: DetectRun> YoloForward<R> {
    /// The forward pass over `run`.
    pub fn new(run: R) -> Self {
        Self { run }
    }

    /// The setting of the batch `jobs` make: their asks, each over the model's own for its images.
    ///
    /// # Errors
    ///
    /// [`Fault::Refused`] naming the first call whose values the model cannot take, so the runtime
    /// answers that call alone and runs the others; the session's own failure otherwise.
    fn setting(
        &mut self,
        hw: (usize, usize),
        jobs: &[&InferJob],
        rows: &[usize],
    ) -> Result<Setting, Fault> {
        if jobs.iter().all(|j| j.suppression == CallSuppression::NONE) {
            return Ok(Setting::Own);
        }
        let defaults = self.run.suppression_defaults(hw)?;
        let mut device = Vec::new();
        let mut narrow = Vec::new();
        for (at, (job, &n)) in jobs.iter().zip(rows).enumerate() {
            let ask = job.suppression;
            let refuse = |message: String| Fault::Refused { job: at, message };
            if let Some(own) = defaults {
                let wanted = resolved(own, &ask);
                wanted
                    .check()
                    .map_err(|why| refuse(format!("suppression of this call: {why}")))?;
                device.extend(std::iter::repeat_n(wanted, n));
            } else {
                if let Some(field) = no_suppression_field(&ask) {
                    return Err(refuse(format!(
                        "this model has no suppression of its own to set: {field} is refused (conf and max_det apply)"
                    )));
                }
                narrow.extend(std::iter::repeat_n(ask, n));
            }
        }
        Ok(if defaults.is_some() {
            Setting::Device(device)
        } else {
            Setting::Narrow(narrow)
        })
    }
}

/// The field of `ask` a model with no suppression of its own cannot take, if it asks for one.
fn no_suppression_field(ask: &CallSuppression) -> Option<&'static str> {
    if ask.iou.is_some() {
        Some("iou")
    } else if ask.agnostic.is_some() {
        Some("agnostic")
    } else {
        None
    }
}

impl<R: DetectRun> Forward for YoloForward<R> {
    fn forward(&mut self, jobs: &[&InferJob]) -> Result<Vec<Outputs>, Fault> {
        let (parts, rows) = first_inputs(jobs)?;
        let hw = first_input_hw(jobs)?;
        let batch: usize = rows.iter().sum();
        let setting = self.setting(hw, jobs, &rows)?;
        let device = match &setting {
            Setting::Device(rows) => Some(rows.as_slice()),
            _ => None,
        };
        let mut answers = self.run.detect(hw, batch, &parts, device)?;
        if answers.len() != batch {
            return Err(Fault::Failed(format!(
                "a detector answered {} images of {batch}",
                answers.len()
            )));
        }
        if let Setting::Narrow(asks) = &setting {
            answers = answers
                .into_iter()
                .zip(asks)
                .map(|(a, ask)| narrowed(a, ask))
                .collect();
        }
        let mut at = 0;
        rows.iter()
            .map(|&n| {
                let values = pack(&answers[at..at + n])?;
                at += n;
                Ok(vec![fp32(
                    OUTPUT,
                    vec![dim(n), dim(OUTPUT_ROWS), 6],
                    &values,
                )])
            })
            .collect()
    }
}

/// The rows of `answers` as the server's `output0`: `[x1, y1, x2, y2, score, class]` per detection,
/// best first, then zeros up to [`OUTPUT_ROWS`] per image.
///
/// # Errors
///
/// [`Fault::Failed`] for an answer that is not a detector's or has more rows than the output holds.
pub fn pack(answers: &[Answer]) -> Result<Vec<f32>, Fault> {
    let mut out = vec![0.0; answers.len() * OUTPUT_ROWS * 6];
    for (image, answer) in answers.iter().enumerate() {
        let detections = answer
            .detections()
            .ok_or_else(|| Fault::Failed("a detector gave another task's answer".into()))?;
        if detections.rows.len() > OUTPUT_ROWS {
            return Err(Fault::Failed(format!(
                "{} detections for an output of {OUTPUT_ROWS} rows",
                detections.rows.len()
            )));
        }
        let base = image * OUTPUT_ROWS * 6;
        for (k, d) in detections.rows.iter().enumerate() {
            let row = &mut out[base + k * 6..base + (k + 1) * 6];
            row[..4].copy_from_slice(&d.bbox);
            row[4] = d.score;
            row[5] = d.class as f32;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use crate::models::job::InferJob;
    use yolors::arch::Template;
    use yolors::{Detection, Detections};

    use super::*;
    use crate::models::wired::test_support::wiring;

    /// The tiny detector whose convolutions all have a tensor-core form.
    fn fp16_capable() -> (Manifest, Spec) {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../yolors/tests/fixtures/tiny_detect_w8");
        let manifest = Manifest::read(&dir).expect("the fixture's model.json");
        let template = Template::builtin("yolo26", Task::Detect)
            .expect("the yolo26 template")
            .with_scale("t", [0.33, 0.25, 256.0]);
        let spec = Spec::from_manifest_with(&manifest, &template).expect("the fixture's spec");
        (manifest, spec)
    }

    #[test]
    fn the_lease_of_a_detector_is_the_largest_plan_of_the_precision_it_serves() {
        let (manifest, spec) = fp16_capable();
        let program = lower(&spec, manifest.input_hw().expect("a size"))
            .expect("lowers")
            .program;
        // the planners' own figures, not the session's shape function
        let largest = |precision| {
            (1..=4)
                .map(|b| {
                    yolors::plan::arena(&program, b, precision)
                        .expect("a plan")
                        .total_bytes
                })
                .max()
                .expect("a size")
        };
        let lease = |precision| {
            YoloBuilder::with_spec_at(&manifest, &spec, wiring(4), precision)
                .expect("a detector")
                .session_bytes()
                .expect("a plan")
        };
        assert_eq!(lease(Precision::Fp32), largest(Precision::Fp32));
        assert_eq!(lease(Precision::Fp16), largest(Precision::Fp16));
        assert!(lease(Precision::Fp16) < lease(Precision::Fp32));
    }

    #[test]
    fn the_lease_of_a_shape_set_is_the_largest_plan_over_every_shape_at_the_sessions_precision() {
        let (manifest, spec) = fp16_capable();
        let side = manifest.input_hw().expect("a size").0;
        let shapes = [(side, side), (side, side + 32), (side + 32, side)];
        let programs: Vec<Program> = shapes
            .iter()
            .map(|&hw| lower(&spec, hw).expect("lowers").program)
            .collect();
        for precision in [Precision::Fp32, Precision::Fp16] {
            // the planners' own figures, not the session's shape function
            let largest = programs
                .iter()
                .flat_map(|p| (1..=4).map(move |b| yolors::plan::arena(p, b, precision)))
                .map(|a| a.expect("a plan").total_bytes)
                .max()
                .expect("a size");
            let set = YoloBuilder::with_shapes(&spec, wiring(4), precision, &shapes)
                .expect("a set")
                .session_bytes()
                .expect("a plan");
            assert_eq!(set, largest, "{precision:?}");
            let square = YoloBuilder::with_shapes(&spec, wiring(4), precision, &shapes[..1])
                .expect("one shape")
                .session_bytes()
                .expect("a plan");
            assert!(square < set, "a rectangle needs more than the square here");
        }
        assert_eq!(
            YoloBuilder::with_shapes(&spec, wiring(4), Precision::Fp32, &shapes)
                .expect("a set")
                .plan()
                .shapes(),
            shapes
        );
        assert!(YoloBuilder::with_shapes(&spec, wiring(4), Precision::Fp32, &[]).is_err());
    }

    /// A session that records the shape each run was asked for.
    /// The shape and batch of each run.
    type Seen = std::sync::Arc<std::sync::Mutex<Vec<((usize, usize), usize)>>>;

    struct Recording(Seen);

    impl DetectRun for Recording {
        fn suppression_defaults(
            &mut self,
            _hw: (usize, usize),
        ) -> Result<Option<SuppressParams>, Fault> {
            Ok(None)
        }

        fn detect(
            &mut self,
            hw: (usize, usize),
            batch: usize,
            _parts: &[DeviceSource],
            _suppression: Option<&[SuppressParams]>,
        ) -> Result<Vec<Answer>, Fault> {
            self.0.lock().expect("lock").push((hw, batch));
            Ok(vec![answer(&[]); batch])
        }
    }

    fn call(id: u64, shape: &[i64]) -> InferJob {
        crate::models::wired::test_support::job_of(id, shape, 0x1000 * id)
    }

    #[test]
    fn a_call_runs_at_its_own_shape_whatever_other_calls_ran_before_it() {
        let seen = Seen::default();
        let mut forward = YoloForward::new(Recording(std::sync::Arc::clone(&seen)));
        let wide = call(1, &[2, 3, 384, 640]);
        let tall = call(2, &[1, 3, 640, 384]);
        let square = call(3, &[3, 3, 640, 640]);
        let wide_again = call(4, &[1, 3, 384, 640]);
        for job in [&wide, &tall, &square, &wide_again, &tall] {
            forward.forward(&[job]).expect("a call");
        }
        assert_eq!(
            *seen.lock().expect("lock"),
            [
                ((384, 640), 2),
                ((640, 384), 1),
                ((640, 640), 3),
                ((384, 640), 1),
                ((640, 384), 1)
            ]
        );
        // two calls of one shape share a run; two shapes in one batch are refused, not run at one
        seen.lock().expect("lock").clear();
        forward.forward(&[&wide, &wide_again]).expect("one shape");
        assert_eq!(*seen.lock().expect("lock"), [((384, 640), 3)]);
        let refused = forward.forward(&[&wide, &tall]);
        assert!(matches!(refused, Err(Fault::Failed(m)) if m.contains("two input shapes")));
        assert_eq!(seen.lock().expect("lock").len(), 1, "nothing ran");
    }

    fn answer(rows: &[([f32; 4], f32, u32)]) -> Answer {
        Answer::Detections(Detections {
            rows: rows
                .iter()
                .map(|&(bbox, score, class)| Detection { bbox, score, class })
                .collect(),
        })
    }

    #[test]
    fn detections_are_packed_as_the_servers_padded_rows() {
        let packed = pack(&[
            answer(&[
                ([1.0, 2.0, 3.0, 4.0], 0.9, 7),
                ([5.0, 6.0, 7.0, 8.0], 0.5, 2),
            ]),
            answer(&[]),
        ])
        .expect("packs");
        assert_eq!(packed.len(), 2 * OUTPUT_ROWS * 6);
        assert_eq!(
            &packed[..12],
            &[1.0, 2.0, 3.0, 4.0, 0.9, 7.0, 5.0, 6.0, 7.0, 8.0, 0.5, 2.0]
        );
        assert!(packed[12..].iter().all(|v| *v == 0.0), "zero padding");
        // and the branch's own filter (a row without a score is padding) reads them back
        let first = &packed[..OUTPUT_ROWS * 6];
        let back = yolors::Detections::from_rows(
            &first
                .chunks(6)
                .filter(|r| r[4] > 0.0)
                .flatten()
                .copied()
                .collect::<Vec<_>>(),
        );
        assert_eq!(back.rows.len(), 2);
        assert_eq!(back.rows[1].class, 2);
    }

    #[test]
    fn more_rows_than_the_output_holds_or_another_task_is_refused() {
        let many = answer(&vec![([0.0; 4], 1.0, 0); OUTPUT_ROWS + 1]);
        assert!(pack(&[many]).is_err());
        let other = Answer::Classes(yolors::Classification::from_padded(&[0.5, 0.5], 2));
        assert!(pack(&[other]).is_err());
    }

    /// What a session with suppression of its own was asked to run with, per run; or the rows an
    /// end-to-end head gives (best first) when it has none.
    struct Settable {
        own: Option<SuppressParams>,
        seen: std::sync::Arc<std::sync::Mutex<Vec<Option<Vec<SuppressParams>>>>>,
    }

    impl DetectRun for Settable {
        fn suppression_defaults(
            &mut self,
            _hw: (usize, usize),
        ) -> Result<Option<SuppressParams>, Fault> {
            Ok(self.own)
        }

        fn detect(
            &mut self,
            _hw: (usize, usize),
            batch: usize,
            _parts: &[DeviceSource],
            suppression: Option<&[SuppressParams]>,
        ) -> Result<Vec<Answer>, Fault> {
            self.seen
                .lock()
                .expect("lock")
                .push(suppression.map(<[SuppressParams]>::to_vec));
            let rows = [([0.0; 4], 0.9, 1), ([1.0; 4], 0.5, 1), ([2.0; 4], 0.2, 1)];
            Ok(vec![answer(&rows); batch])
        }
    }

    fn own() -> SuppressParams {
        SuppressParams {
            rule: Suppress {
                conf: 0.25,
                iou: 0.7,
                agnostic: false,
            },
            max_det: 300,
        }
    }

    fn asking(mut job: InferJob, ask: CallSuppression) -> InferJob {
        job.suppression = ask;
        job
    }

    fn settable(own: Option<SuppressParams>) -> (YoloForward<Settable>, Seen2) {
        let seen = Seen2::default();
        let run = Settable {
            own,
            seen: std::sync::Arc::clone(&seen),
        };
        (YoloForward::new(run), seen)
    }

    type Seen2 = std::sync::Arc<std::sync::Mutex<Vec<Option<Vec<SuppressParams>>>>>;

    #[test]
    fn a_call_that_asks_nothing_leaves_the_models_own_settings() {
        let (mut forward, seen) = settable(Some(own()));
        forward.forward(&[&call(1, &[2, 3, 64, 64])]).expect("runs");
        assert_eq!(*seen.lock().expect("lock"), [None]);
    }

    #[test]
    fn each_image_of_a_batch_gets_its_own_calls_values_over_the_models_own() {
        let (mut forward, seen) = settable(Some(own()));
        let strict = asking(
            call(1, &[2, 3, 64, 64]),
            CallSuppression {
                iou: Some(0.3),
                agnostic: Some(true),
                ..CallSuppression::NONE
            },
        );
        let plain = call(2, &[1, 3, 64, 64]);
        let capped = asking(
            call(3, &[1, 3, 64, 64]),
            CallSuppression {
                conf: Some(0.6),
                max_det: Some(5),
                ..CallSuppression::NONE
            },
        );
        forward.forward(&[&strict, &plain, &capped]).expect("runs");
        let rule = |conf, iou, agnostic| Suppress {
            conf,
            iou,
            agnostic,
        };
        let rows = seen.lock().expect("lock")[0].clone().expect("rows given");
        assert_eq!(
            rows,
            [
                SuppressParams {
                    rule: rule(0.25, 0.3, true),
                    max_det: 300
                },
                SuppressParams {
                    rule: rule(0.25, 0.3, true),
                    max_det: 300
                },
                own(),
                SuppressParams {
                    rule: rule(0.6, 0.7, false),
                    max_det: 5
                },
            ]
        );
    }

    #[test]
    fn a_value_out_of_bounds_is_refused_naming_it_and_runs_nothing() {
        let (mut forward, seen) = settable(Some(own()));
        let bad = asking(
            call(1, &[1, 3, 64, 64]),
            CallSuppression {
                iou: Some(1.5),
                ..CallSuppression::NONE
            },
        );
        let refused = forward.forward(&[&bad]);
        assert!(
            matches!(&refused, Err(Fault::Refused { job: 0, message }) if message.contains("iou 1.5")),
            "{refused:?}"
        );
        assert!(seen.lock().expect("lock").is_empty(), "nothing ran");
    }

    #[test]
    fn one_calls_bad_value_names_that_call_and_the_others_run_without_it() {
        let (mut forward, seen) = settable(Some(own()));
        let good = asking(
            call(1, &[1, 3, 64, 64]),
            CallSuppression {
                iou: Some(0.4),
                ..CallSuppression::NONE
            },
        );
        let bad = asking(
            call(2, &[2, 3, 64, 64]),
            CallSuppression {
                conf: Some(1.5),
                ..CallSuppression::NONE
            },
        );
        let plain = call(3, &[1, 3, 64, 64]);
        let refused = forward.forward(&[&good, &bad, &plain]);
        assert!(
            matches!(&refused, Err(Fault::Refused { job: 1, message }) if message.contains("conf 1.5")),
            "the second call is the one named: {refused:?}"
        );
        assert!(
            seen.lock().expect("lock").is_empty(),
            "nothing ran for the refused unit"
        );
        // the runtime runs the unit again without the refused call
        forward.forward(&[&good, &plain]).expect("the others run");
        let rows = seen.lock().expect("lock")[0].clone().expect("rows given");
        assert_eq!(rows.len(), 2, "one row per image of the two calls left");
    }

    fn scores(outputs: &[Outputs]) -> Vec<f32> {
        let out = &outputs[0][0];
        out.data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .skip(4)
            .step_by(6)
            .take(3)
            .collect()
    }

    #[test]
    fn an_end_to_end_head_takes_a_floor_and_a_row_limit_on_its_rows() {
        let (mut forward, _) = settable(None);
        let floor = asking(
            call(1, &[1, 3, 64, 64]),
            CallSuppression {
                conf: Some(0.2),
                ..CallSuppression::NONE
            },
        );
        // strictly above the floor: 0.2 is out
        assert_eq!(
            scores(&forward.forward(&[&floor]).expect("runs")),
            [0.9, 0.5, 0.0]
        );
        let limit = asking(
            call(2, &[1, 3, 64, 64]),
            CallSuppression {
                max_det: Some(1),
                ..CallSuppression::NONE
            },
        );
        assert_eq!(
            scores(&forward.forward(&[&limit]).expect("runs")),
            [0.9, 0.0, 0.0]
        );
    }

    #[test]
    fn an_end_to_end_head_refuses_iou_and_agnostic_naming_the_field() {
        let (mut forward, _) = settable(None);
        for (ask, field) in [
            (
                CallSuppression {
                    iou: Some(0.5),
                    ..CallSuppression::NONE
                },
                "iou",
            ),
            (
                CallSuppression {
                    agnostic: Some(true),
                    ..CallSuppression::NONE
                },
                "agnostic",
            ),
        ] {
            let refused = forward.forward(&[&asking(call(1, &[1, 3, 64, 64]), ask)]);
            assert!(
                matches!(&refused, Err(Fault::Refused { job: 0, message }) if message.contains(&format!("{field} is refused"))),
                "{field}: {refused:?}"
            );
        }
    }
}
