//! The card's sessions for the families (card P2.4): [`CudaSessions`] opens the device session of
//! each family crate on the engine's card, through the card's weight store (a tensor two models
//! share is resident once) and the one kernel runtime.
//!
//! Nothing here runs without a card; the device legs (a session per family against its host
//! reference) are the wave's (`tests/gpu`). A refused weight stays the governor's refusal
//! ([`LoadError::Weights`]) so the repository answers it as over budget, with the arithmetic.

use std::collections::HashSet;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use gpu_nn::kernels::linear::Math;
use gpu_nn::kernels::{NnRuntime, Options, open_runtime};
use gpu_nn::net::cuda::{ImageRows, PendingRun, PrecisionError, Started};
use gpu_nn::net::fp16::Precision;
use gpu_nn::net::tune::TuneTable;
use gpu_runtime::{CudaDevice, Fault, LoadContext, LoadError, ModelId};
use prometheus_client::metrics::counter::Counter;

use super::config::{MatmulChoice, PrecisionChoice, RowsPrecisions};
use yolors::{Answer, exec::Outcome};

use super::clip::TextRun;
use super::families::{Folder, Sessions};
use super::metrics::{ByModel, ModelMetrics};
use super::non_finite::{NonFinite, images_per_call};
use super::rows::{CompactRows, RowsRun};
use super::rows_precision::RowsNet;
use super::wired::{Launch, Pending};
use super::yolo::DetectRun;

mod counted;
use counted::Counted;

/// The most cells of one score column a compact face read gathers per image: a few faces' worth
/// of cells (a face covers a handful of anchors over its pyramid levels), 3 % of the 8,400 cells
/// of a 640 x 640 input. An image with more is read whole.
pub(crate) const COMPACT_CELL_CAP: usize = 256;

/// The device sessions of the engine's card.
///
/// The sessions that capture graphs (the box detectors, the face networks, the PE and MobileCLIP image
/// encoders, the plate reader, the OCR networks and the video models) each run on a kernel runtime of
/// their own, on the card's primary context: one stream per model, so a hand-off still pending on one
/// of them never stalls another, and a model's graphs are captured with no other thread using its
/// stream. The text towers, fed token ids and launched eagerly, are the one family that shares
/// `runtime`, the engine's first one (the card, and the context the weight store shares): a runtime
/// of their own would add a module table and a cuBLASLt workspace each, for no capture to protect.
pub struct CudaSessions {
    runtime: Arc<NnRuntime>,
    precision: Precision,
    faces: PrecisionChoice,
    pe: MatmulChoice,
    rows: RowsPrecisions,
    /// The networks whose precision was logged: once each, not once per bucket model.
    announced: Mutex<HashSet<RowsNet>>,
    tiles: TuneTable,
    metrics: ModelMetrics,
    /// Every runtime handed to a session; one whose session has gone is the next session's.
    session_runtimes: Mutex<Vec<Arc<NnRuntime>>>,
}

impl CudaSessions {
    /// Sessions on `runtime`'s card; the YOLO detectors run at `precision` (FP32 until the gate
    /// proves FP16), and every session counts its images that fail as not finite in FP16 in
    /// `metrics`.
    pub fn new(runtime: Arc<NnRuntime>, precision: Precision, metrics: ModelMetrics) -> Self {
        Self {
            runtime,
            precision,
            faces: PrecisionChoice::default(),
            pe: MatmulChoice::default(),
            rows: RowsPrecisions::default(),
            announced: Mutex::new(HashSet::new()),
            tiles: TuneTable::new(),
            metrics,
            session_runtimes: Mutex::new(Vec::new()),
        }
    }

    /// A kernel runtime for one session that captures graphs, with its own stream: one whose
    /// session was unloaded when there is one (dropping a runtime waits for every stream of the
    /// context, so an unload would stall behind another model's pending hand-off, and a reload would
    /// load the kernel modules again), else a new one. The runtimes live as long as the engine; their
    /// number is the most capture sessions ever loaded at once.
    ///
    /// # Errors
    ///
    /// [`LoadError::Failed`] when the card or an area of the runtime cannot be opened.
    pub fn session_runtime(&self) -> Result<Arc<NnRuntime>, LoadError> {
        let mut all = self
            .session_runtimes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(idle) = all.iter().find(|r| Arc::strong_count(r) == 1) {
            return Ok(Arc::clone(idle));
        }
        let card = self.runtime.gpu().context().ordinal();
        let runtime = open_runtime(card, Options::default())
            .map(Arc::new)
            .map_err(|e| LoadError::Failed(format!("the session's kernel runtime: {e}")))?;
        all.push(Arc::clone(&runtime));
        Ok(runtime)
    }

    /// The face networks run at `faces` (`auto` until named).
    #[must_use]
    pub fn with_faces_precision(mut self, faces: PrecisionChoice) -> Self {
        self.faces = faces;
        self
    }

    /// The PE image encoder's linear layers multiply at `pe` (`auto` until named).
    #[must_use]
    pub fn with_pe_precision(mut self, pe: MatmulChoice) -> Self {
        self.pe = pe;
        self
    }

    /// The image encoders, the plate reader and the OCR networks run at `rows` (`auto` until
    /// named): [`RowsPrecisions::on_rust`] is the rule.
    #[must_use]
    pub fn with_rows_precisions(mut self, rows: RowsPrecisions) -> Self {
        self.rows = rows;
        self
    }

    /// The precision `net` is built at on this card, logged the first time it is asked.
    ///
    /// # Errors
    ///
    /// [`LoadError::Failed`] for a named `fp16` on a card below compute capability 8.0.
    pub fn rows_precision(&self, net: RowsNet) -> Result<Precision, LoadError> {
        let capability = self.runtime.gpu().compute_capability();
        let card = (capability.major, capability.minor);
        let chosen = self.rows.on_rust(net, card).map_err(|why| {
            LoadError::Failed(format!(
                "card {}: {why}",
                self.runtime.gpu().context().ordinal()
            ))
        })?;
        let first = self
            .announced
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(net);
        if first {
            tracing::info!(
                "{} runs {:?} on the rust executor: {}",
                net.label(),
                chosen.precision,
                chosen.why
            );
        }
        Ok(chosen.precision)
    }

    /// The math of the PE image encoder's linear layers on this card: TF32 on compute capability
    /// 8.0 and newer unless FP32 was named. An older card keeps FP32 under `auto` and says so;
    /// naming TF32 there is refused, as FP16 is for the convolution families.
    fn pe_math(&self) -> Result<Math, LoadError> {
        let capability = self.runtime.gpu().compute_capability();
        let cc = (capability.major, capability.minor);
        let math = self.pe.resolve(cc, "the PE image encoder's linear layers");
        if math == Math::Tf32 && cc.0 < 8 {
            return Err(LoadError::Failed(format!(
                "OP_FRAME_ENGINE_PE_PRECISION=tf32 on compute capability {}.{}: TF32 tensor cores \
                 need 8.0 or newer (use auto or fp32)",
                cc.0, cc.1
            )));
        }
        Ok(math)
    }
}

/// A failed session build as the load's. A weight the store refused keeps its kind, at the call
/// sites, so the repository answers it as over budget with the governor's arithmetic.
fn failed(error: impl std::fmt::Display) -> LoadError {
    LoadError::Failed(error.to_string())
}

/// The images a family's failed run names as not finite in FP16.
trait Flagged: std::error::Error {
    /// The session's error inside the family's, when there is one.
    fn session(&self) -> Option<&PrecisionError>;
}

impl Flagged for yolors::exec::DeviceError {
    fn session(&self) -> Option<&PrecisionError> {
        match self {
            Self::Session(e) => Some(e),
            _ => None,
        }
    }
}

impl Flagged for faces_rs::exec::DeviceError {
    fn session(&self) -> Option<&PrecisionError> {
        match self {
            Self::Session(e) => Some(e),
            _ => None,
        }
    }
}

impl Flagged for vit_rs::exec::DeviceError {
    fn session(&self) -> Option<&PrecisionError> {
        match self {
            Self::Session(e) => Some(e),
            _ => None,
        }
    }
}

impl Flagged for ppocr_rs::exec::DeviceError {
    fn session(&self) -> Option<&PrecisionError> {
        match self {
            Self::Session(e) => Some(e),
            _ => None,
        }
    }
}

/// The fault of a family's failed run of a batch of calls of `images` each: the call holding an
/// image whose FP16 pass is not finite is refused with `fp16_non_finite` and counted
/// ([`NonFinite::fault`]); anything else is the run's fault.
fn fault_of<E: Flagged>(counted: &NonFinite, error: &E, images: &[usize]) -> Fault {
    counted.fault(
        error,
        error.session().and_then(PrecisionError::non_finite),
        images,
    )
}

/// The images of each call of a batch of `batch` read from `parts` (empty when they are not whole
/// images: a flagged image then fails the batch).
fn calls(parts: &[gpu_nn::net::cuda::DeviceSource], batch: usize) -> Vec<usize> {
    images_per_call(parts, batch).unwrap_or_default()
}

/// The counters of the input shapes a session lowers on their first call (the OCR networks'
/// `ppocr_rs::buckets::ShapeSlots`): each such call, and its seconds, the load and its run.
struct ShapeLoads {
    count: Counter,
    seconds: Counter<f64, AtomicU64>,
}

impl ShapeLoads {
    fn of(metrics: &ModelMetrics, model: &ModelId) -> Self {
        let by = ByModel {
            model: model.as_str().to_owned(),
        };
        Self {
            count: metrics.shape_loads.get_or_create(&by).clone(),
            seconds: metrics.shape_load_seconds.get_or_create(&by).clone(),
        }
    }

    fn record(&self, took: Duration) {
        self.count.inc();
        self.seconds.inc_by(took.as_secs_f64());
    }
}

/// The sessions of one model at each shape it serves, `(height, width)`, in one arena: a call runs
/// at the shape of its own input, and a shape the model was not built for is refused, never run at
/// a near one.
struct ShapeSet<S> {
    sessions: Vec<((usize, usize), S)>,
}

impl<S> ShapeSet<S> {
    fn at(&mut self, hw: (usize, usize)) -> Result<&mut S, Fault> {
        let built: Vec<(usize, usize)> = self.sessions.iter().map(|(k, _)| *k).collect();
        self.sessions
            .iter_mut()
            .find(|(k, _)| *k == hw)
            .map(|(_, s)| s)
            .ok_or_else(|| {
                Fault::Failed(format!(
                    "no session at the input shape {hw:?}; this model was built for {built:?}"
                ))
            })
    }
}

/// A YOLO device session at one precision per shape, counting the images that fail as not finite.
struct YoloDevice {
    set: ShapeSet<yolors::exec::DeviceSession>,
    precision: Precision,
    non_finite: NonFinite,
}

impl DetectRun for YoloDevice {
    fn suppression_defaults(
        &mut self,
        hw: (usize, usize),
    ) -> Result<Option<gpu_nn::shape::SuppressParams>, Fault> {
        Ok(self.set.at(hw)?.suppression_defaults())
    }

    fn detect(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        parts: &[gpu_nn::net::cuda::DeviceSource],
        suppression: Option<&[gpu_nn::shape::SuppressParams]>,
    ) -> Result<Vec<Answer>, Fault> {
        let precision = self.precision;
        let counted = &self.non_finite;
        let session = self.set.at(hw)?;
        if let Some(rows) = suppression {
            session
                .set_suppression(rows.to_vec())
                .map_err(|e| fault_of(counted, &e, &[]))?;
        }
        let Outcome { answers, .. } = session
            .run_from_device_at(precision, batch, parts)
            .map_err(|e| fault_of(counted, &e, &calls(parts, batch)))?;
        Ok(answers)
    }

    fn launch(
        &mut self,
        hw: (usize, usize),
        batch: usize,
        parts: &[gpu_nn::net::cuda::DeviceSource],
        suppression: Option<&[gpu_nn::shape::SuppressParams]>,
    ) -> Result<Launch<Vec<Answer>>, Fault> {
        let precision = self.precision;
        let counted = &self.non_finite;
        let session = self.set.at(hw)?;
        if let Some(rows) = suppression {
            session
                .set_suppression(rows.to_vec())
                .map_err(|e| fault_of(counted, &e, &[]))?;
        }
        let images = calls(parts, batch);
        match session
            .launch_from_device_at(precision, batch, parts)
            .map_err(|e| fault_of(counted, &e, &images))?
        {
            Started::Done(outcome) => Ok(Launch::Done(outcome.answers)),
            Started::Queued(run) => Ok(Launch::Queued(Pending::new(AtShape { hw, run, images }))),
        }
    }

    fn finish(&mut self, pending: Pending) -> Result<Vec<Answer>, Fault> {
        let AtShape { hw, run, images } = pending.take()?;
        let counted = &self.non_finite;
        let outcome = self
            .set
            .at(hw)?
            .finish(run)
            .map_err(|e| fault_of(counted, &e, &images))?;
        Ok(outcome.answers)
    }
}

/// A batch a session of a shape set launched: the shape whose session finishes it, and the images
/// of each of its calls.
struct AtShape {
    hw: (usize, usize),
    run: PendingRun,
    images: Vec<usize>,
}

/// A face network's device session at one precision per shape, counting the images that fail as
/// not finite.
struct FacesDevice {
    set: ShapeSet<faces_rs::exec::DeviceSession>,
    precision: Precision,
    non_finite: NonFinite,
}

/// The `(height, width)` of a face call's trailing input shape `[c, h, w]`; the blendshape model's
/// `[bytes]` (its `values`, `models/blendshape_v2/config.pbtxt`) is its program's rows and channels.
pub(crate) fn face_hw(trailing: &[i64]) -> Result<(usize, usize), Fault> {
    use faces_rs::blendshape::points::{INPUT_CHANNELS, INPUT_ROWS};
    match trailing {
        [_, h, w] => usize::try_from(*h).ok().zip(usize::try_from(*w).ok()),
        [bytes] if *bytes == crate::models::rows::INPUT_BYTES as i64 => {
            Some((INPUT_ROWS, INPUT_CHANNELS))
        }
        _ => None,
    }
    .ok_or_else(|| Fault::Failed(format!("input shape {trailing:?} is not [c, h, w]")))
}

impl RowsRun for FacesDevice {
    fn compact_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[gpu_nn::net::cuda::DeviceSource],
    ) -> Result<Option<(f32, Vec<ImageRows>)>, Fault> {
        let precision = self.precision;
        let counted = &self.non_finite;
        let session = self.set.at(face_hw(trailing)?)?;
        let Some(floor) = session.compact_floor() else {
            return Ok(None);
        };
        let out = session
            .run_compact_from_device_at(precision, batch, parts)
            .map_err(|e| fault_of(counted, &e, &calls(parts, batch)))?;
        Ok(Some((floor, out.images)))
    }

    fn rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[gpu_nn::net::cuda::DeviceSource],
    ) -> Result<Vec<f32>, Fault> {
        let hw = face_hw(trailing)?;
        let precision = self.precision;
        let counted = &self.non_finite;
        let out = self
            .set
            .at(hw)?
            .run_from_device_at(precision, batch, parts)
            .map_err(|e| fault_of(counted, &e, &calls(parts, batch)))?;
        Ok(out.rows)
    }

    fn launch_rows(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[gpu_nn::net::cuda::DeviceSource],
    ) -> Result<Launch<Vec<f32>>, Fault> {
        let hw = face_hw(trailing)?;
        let precision = self.precision;
        let counted = &self.non_finite;
        let images = calls(parts, batch);
        match self
            .set
            .at(hw)?
            .launch_from_device_at(precision, batch, parts)
            .map_err(|e| fault_of(counted, &e, &images))?
        {
            Started::Done(out) => Ok(Launch::Done(out.rows)),
            Started::Queued(run) => Ok(Launch::Queued(Pending::new(AtShape { hw, run, images }))),
        }
    }

    fn finish_rows(&mut self, pending: Pending) -> Result<Vec<f32>, Fault> {
        let AtShape { hw, run, images } = pending.take()?;
        let counted = &self.non_finite;
        let out = self
            .set
            .at(hw)?
            .finish(run)
            .map_err(|e| fault_of(counted, &e, &images))?;
        Ok(out.rows)
    }

    fn launch_compact(
        &mut self,
        trailing: &[i64],
        batch: usize,
        parts: &[gpu_nn::net::cuda::DeviceSource],
    ) -> Result<Option<Launch<CompactRows>>, Fault> {
        let hw = face_hw(trailing)?;
        let precision = self.precision;
        let counted = &self.non_finite;
        let session = self.set.at(hw)?;
        let Some(floor) = session.compact_floor() else {
            return Ok(None);
        };
        let images = calls(parts, batch);
        Ok(Some(
            match session
                .launch_compact_from_device_at(precision, batch, parts)
                .map_err(|e| fault_of(counted, &e, &images))?
            {
                Started::Done(out) => Launch::Done((floor, out.images)),
                Started::Queued(run) => Launch::Queued(Pending::new(AtShape { hw, run, images })),
            },
        ))
    }

    fn finish_compact(&mut self, pending: Pending) -> Result<CompactRows, Fault> {
        let AtShape { hw, run, images } = pending.take()?;
        let counted = &self.non_finite;
        let session = self.set.at(hw)?;
        let floor = session.compact_floor().ok_or_else(|| {
            Fault::Failed("a compact batch on a session with no compact read".into())
        })?;
        let out = session
            .finish_compact(run)
            .map_err(|e| fault_of(counted, &e, &images))?;
        Ok((floor, out.images))
    }
}

impl Sessions<CudaDevice> for CudaSessions {
    fn yolo_precision(&self) -> Precision {
        self.precision
    }

    /// The precision the face networks load at: FP16 on compute capability 8.0 and newer, where the
    /// tensor-core convolution exists, unless FP32 was named. An older card keeps FP32 under `auto`
    /// and says so; naming FP16 there is refused when the session loads.
    fn faces_precision(&self) -> Precision {
        let capability = self.runtime.gpu().compute_capability();
        self.faces
            .resolve((capability.major, capability.minor), "the face networks")
    }

    fn rows_precision(&self, net: RowsNet) -> Result<Precision, LoadError> {
        Self::rows_precision(self, net)
    }

    fn yolo(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        manifest: &yolors::manifest::Manifest,
        shapes: &[(usize, usize)],
    ) -> Result<Box<dyn DetectRun>, LoadError> {
        let spec = yolors::arch::Spec::from_manifest(manifest).map_err(failed)?;
        let runtime = self.session_runtime()?;
        let store_error = |e: yolors::exec::DeviceError| match e {
            yolors::exec::DeviceError::Session(PrecisionError::Store(w)) => LoadError::Weights(w),
            other => failed(other),
        };
        let size = (at.max_batch, self.precision);
        let arena = yolors::exec::DeviceSession::shared_arena(&runtime, &spec, shapes, size)
            .map_err(store_error)?;
        let sessions = shapes
            .iter()
            .map(|&hw| {
                let session = yolors::exec::DeviceSession::in_arena(
                    &runtime,
                    (ctx.weights, ctx.id),
                    yolors::exec::ModelFiles {
                        folder: &at.dir,
                        manifest,
                        spec: &spec,
                    },
                    (hw, at.max_batch),
                    (self.precision, &self.tiles),
                    &arena,
                )
                .map_err(store_error)?;
                Ok((hw, session))
            })
            .collect::<Result<Vec<_>, LoadError>>()?;
        Ok(Box::new(YoloDevice {
            set: ShapeSet { sessions },
            precision: self.precision,
            non_finite: NonFinite::of(&self.metrics, ctx.id),
        }))
    }

    fn pe(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        let spec = vit_rs::arch::PeSpec::from_manifest(manifest).map_err(failed)?;
        let precision = self.rows_precision(RowsNet::Pe)?;
        let runtime = self.session_runtime()?;
        let session = vit_rs::exec::DeviceSession::with_precision(
            &runtime,
            (ctx.weights, ctx.id),
            vit_rs::exec::ModelFiles {
                folder: &at.dir,
                manifest,
                spec: &spec,
            },
            at.max_batch,
            (precision, self.pe_math()?),
        )
        .map_err(vit_failed)?;
        Ok(Box::new(Counted {
            session,
            non_finite: NonFinite::of(&self.metrics, ctx.id),
            loads: None,
        }))
    }

    fn clip_image(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        let spec = vit_rs::mobileclip::MciSpec::from_manifest(manifest).map_err(failed)?;
        let precision = self.rows_precision(RowsNet::ClipImage)?;
        let runtime = self.session_runtime()?;
        let session = vit_rs::clip::DeviceSession::image_with_precision(
            &runtime,
            (ctx.weights, ctx.id),
            vit_rs::exec::ModelFiles {
                folder: &at.dir,
                manifest,
                spec: &spec,
            },
            (at.max_batch, precision),
        )
        .map_err(vit_failed)?;
        Ok(Box::new(Counted {
            session,
            non_finite: NonFinite::of(&self.metrics, ctx.id),
            loads: None,
        }))
    }

    fn clip_text(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn TextRun>, LoadError> {
        let spec = vit_rs::text::TextSpec::from_manifest(manifest).map_err(failed)?;
        let session = vit_rs::clip::DeviceSession::text(
            &self.runtime,
            (ctx.weights, ctx.id),
            (
                vit_rs::exec::ModelFiles {
                    folder: &at.dir,
                    manifest,
                    spec: &spec,
                },
                spec.context_length,
            ),
            at.max_batch,
        )
        .map_err(vit_failed)?;
        Ok(Box::new(session))
    }

    fn plate(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        let spec = vit_rs::cct::CctSpec::from_manifest(manifest).map_err(failed)?;
        let precision = self.rows_precision(RowsNet::Plate)?;
        let runtime = self.session_runtime()?;
        let session = vit_rs::cct::exec::DeviceSession::with_precision(
            &runtime,
            (ctx.weights, ctx.id),
            vit_rs::cct::exec::ModelFiles {
                folder: &at.dir,
                manifest,
                spec: &spec,
            },
            (at.max_batch, precision),
        )
        .map_err(vit_failed)?;
        Ok(Box::new(Counted {
            session,
            non_finite: NonFinite::of(&self.metrics, ctx.id),
            loads: None,
        }))
    }

    fn faces(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        manifest: &faces_rs::manifest::Manifest,
        shapes: &[(usize, usize)],
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        let lower = |hw: (usize, usize)| -> Result<(faces_rs::Lowered, faces_rs::weights::Checkpoint), LoadError> {
            let (lowered, plan) = lower_faces(manifest, hw)?;
            let ckpt = faces_rs::weights::read(&at.dir, manifest, &plan).map_err(failed)?;
            if manifest.architecture == "blendshape_v2" {
                faces_rs::blendshape::BlendshapeSpec::from_manifest(manifest)
                    .and_then(|spec| spec.check_constants(&ckpt))
                    .map_err(failed)?;
            }
            Ok((lowered, ckpt))
        };
        let precision = Sessions::<CudaDevice>::faces_precision(self);
        let runtime = self.session_runtime()?;
        let store_error = |e: faces_rs::exec::DeviceError| match e {
            faces_rs::exec::DeviceError::Session(PrecisionError::Store(w)) => LoadError::Weights(w),
            other => failed(other),
        };
        let lowered = shapes
            .iter()
            .map(|&hw| lower(hw))
            .collect::<Result<Vec<_>, LoadError>>()?;
        let arena = faces_rs::exec::DeviceSession::shared_arena(
            &runtime,
            &lowered.iter().map(|(l, _)| l).collect::<Vec<_>>(),
            (at.max_batch, precision),
        )
        .map_err(store_error)?;
        // the detector gathers the cells above its manifest's floor on the card; the recogniser,
        // and a detector whose manifest offers no floor, are read in full
        let compact = match (manifest.architecture.as_str(), manifest.decode_score_floor) {
            ("scrfd", Some(floor)) => Some(faces_rs::exec::CompactRows {
                anchors: faces_rs::scrfd::ScrfdSpec::from_manifest(manifest)
                    .map_err(failed)?
                    .head
                    .anchors,
                floor,
                cap: COMPACT_CELL_CAP,
            }),
            _ => None,
        };
        let sessions = shapes
            .iter()
            .zip(lowered)
            .map(|(&hw, (lowered, ckpt))| {
                let session = faces_rs::exec::DeviceSession::in_arena(
                    &runtime,
                    (ctx.weights, ctx.id),
                    (lowered, &ckpt),
                    at.max_batch,
                    (precision, &self.tiles),
                    &arena,
                )
                .map_err(store_error)?;
                let session = match compact {
                    Some(rows) => session.with_compact_rows(rows).map_err(store_error)?,
                    None => session,
                };
                Ok((hw, session))
            })
            .collect::<Result<Vec<_>, LoadError>>()?;
        Ok(Box::new(FacesDevice {
            set: ShapeSet { sessions },
            precision,
            non_finite: NonFinite::of(&self.metrics, ctx.id),
        }))
    }

    fn ocr(
        &self,
        ctx: &LoadContext<'_, CudaDevice>,
        at: &Folder,
        manifest: &ppocr_rs::manifest::Manifest,
        shapes: &[ppocr_rs::buckets::Shape],
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        use ppocr_rs::buckets::Shape;
        let owner = (ctx.weights, ctx.id);
        let runtime = self.session_runtime()?;
        let session = if manifest.architecture == "ppocr_det" {
            let spec = ppocr_rs::DetSpec::from_manifest(manifest).map_err(failed)?;
            let ckpt =
                ppocr_rs::weights::read(&at.dir, manifest, &ppocr_rs::tensors::det_tensors(&spec))
                    .map_err(failed)?;
            let hw: Vec<(usize, usize)> = shapes
                .iter()
                .filter_map(|s| match s {
                    Shape::Det { h, w } => Some((*h, *w)),
                    Shape::Rec { .. } => None,
                })
                .collect();
            let precision = self.rows_precision(RowsNet::OcrDet)?;
            ppocr_rs::exec::DeviceSession::det_with_precision(
                &runtime,
                owner,
                (&spec, &ckpt, &hw),
                at.max_batch,
                (precision, &self.tiles),
            )
        } else {
            let spec = ppocr_rs::RecSpec::from_manifest(manifest).map_err(failed)?;
            let ckpt =
                ppocr_rs::weights::read(&at.dir, manifest, &ppocr_rs::tensors::rec_tensors(&spec))
                    .map_err(failed)?;
            let widths: Vec<usize> = shapes
                .iter()
                .filter_map(|s| match s {
                    Shape::Rec { w } => Some(*w),
                    Shape::Det { .. } => None,
                })
                .collect();
            let precision = self.rows_precision(RowsNet::OcrRec)?;
            ppocr_rs::exec::DeviceSession::rec_with_precision(
                &runtime,
                owner,
                (&spec, &ckpt, &widths),
                at.max_batch,
                (precision, &self.tiles),
            )
        }
        .map_err(|e| match e {
            ppocr_rs::exec::DeviceError::Store(w) => LoadError::Weights(w),
            other => failed(other),
        })?;
        Ok(Box::new(Counted {
            session,
            non_finite: NonFinite::of(&self.metrics, ctx.id),
            loads: Some(ShapeLoads::of(&self.metrics, ctx.id)),
        }))
    }
}

/// The PE, CLIP and plate sessions share one error type.
fn vit_failed(error: vit_rs::exec::DeviceError) -> LoadError {
    match error {
        vit_rs::exec::DeviceError::Store(w) => LoadError::Weights(w),
        other => failed(other),
    }
}

/// The program of the face network `manifest` describes at `hw`, and the tensors of its file.
fn lower_faces(
    manifest: &faces_rs::manifest::Manifest,
    hw: (usize, usize),
) -> Result<(faces_rs::Lowered, Vec<faces_rs::weights::TensorPlan>), LoadError> {
    use faces_rs::{arcface, blendshape, facemesh, scrfd};
    Ok(match manifest.architecture.as_str() {
        "scrfd" => {
            let spec = scrfd::ScrfdSpec::from_manifest(manifest).map_err(failed)?;
            (scrfd::lower(&spec, hw).map_err(failed)?, spec.tensors())
        }
        "facemesh_v2" => {
            let spec = facemesh::FacemeshSpec::from_manifest(manifest).map_err(failed)?;
            (facemesh::lower(&spec).map_err(failed)?, spec.tensors())
        }
        "blendshape_v2" => {
            let spec = blendshape::BlendshapeSpec::from_manifest(manifest).map_err(failed)?;
            (blendshape::lower(&spec).map_err(failed)?, spec.tensors())
        }
        _ => {
            let spec = arcface::ArcfaceSpec::from_manifest(manifest).map_err(failed)?;
            (arcface::lower(&spec, hw).map_err(failed)?, spec.tensors())
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blendshape_call_is_served_at_the_programs_rows_and_channels() {
        // `models/blendshape_v2/config.pbtxt`: `values` [B, 4864], the bytes of 8 x 152 f32
        assert_eq!(face_hw(&[4864]).expect("the values"), (8, 152));
        assert_eq!(face_hw(&[3, 256, 256]).expect("a crop"), (256, 256));
        assert!(face_hw(&[4863]).is_err());
    }

    #[test]
    fn a_shape_lowered_on_its_first_call_is_counted_with_its_seconds() {
        let metrics = ModelMetrics::default();
        let loads = ShapeLoads::of(&metrics, &ModelId::new("ocr"));
        loads.record(std::time::Duration::from_millis(700));
        loads.record(std::time::Duration::from_millis(500));
        let by = ByModel {
            model: "ocr".to_owned(),
        };
        assert_eq!(metrics.shape_loads.get_or_create(&by).get(), 2);
        let seconds = metrics.shape_load_seconds.get_or_create(&by).get();
        assert!((seconds - 1.2).abs() < 1e-9, "{seconds}");
        let mut registry = prometheus_client::registry::Registry::default();
        metrics.register(&mut registry);
        let mut text = String::new();
        prometheus_client::encoding::text::encode(&mut text, &registry).expect("encodes");
        assert!(
            text.contains("op_frame_engine_model_shape_loads_total{model=\"ocr\"} 2"),
            "{text}"
        );
        assert!(
            text.contains("op_frame_engine_model_shape_load_seconds_total{model=\"ocr\"}"),
            "{text}"
        );
    }
}
