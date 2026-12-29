//! [`ExecutorSessions`]: the [`Sessions`] the families load on, each model on the executor its
//! settings resolve to (plan 09 section 3.1). The registry and the branches never learn which
//! executor ran; the gauge `op_frame_engine_model_executor` and the log say it.

use std::sync::Arc;

use gpu_nn::net::fp16::Precision;
use gpu_runtime::{DeviceBackend, EvictingGovernor, LoadContext, LoadError, ModelId};
use yolors::AnswerShape;

use super::{
    Executor, ExecutorChoice, ExecutorChoices, PlacedTails, Placement, Reason, Resolution,
    TrtPlacement, resolve, verdict,
};
use crate::models::accuracy::{self, Served};
use crate::models::clip::TextRun;
use crate::models::config::{PrecisionChoice, RowsPrecisions};
use crate::models::faces;
use crate::models::families::{Family, Folder, Sessions};
use crate::models::metrics::ModelMetrics;
use crate::models::rows::RowsRun;
use crate::models::rows_precision::{AutoCase, AutoRule, RowsNet};
use crate::models::trt::detect::DetectorTails;
use crate::models::trt::embed::{
    Rows, RowsPlacement, RowsShapes, RowsTails, Serving, TrtRowsPlacement, rows_lease,
};
use crate::models::trt::engine_json::{ShapeRange, fixed_profiles};
use crate::models::trt::faces::FaceTails;
use crate::models::trt::range::RangePlan;
use crate::models::trt::{Found, TrtHost, TrtSide, find_engine, precision_name};
use crate::models::yolo::{DetectRun, has_tensorrt_form};

/// The sessions of both executors and the settings that choose between them.
pub struct ExecutorSessions<D: DeviceBackend> {
    rust: Arc<dyn Sessions<D>>,
    trt: Arc<dyn TrtSide<D>>,
    choices: ExecutorChoices,
    rows_precision: RowsPrecisions,
    /// What `auto` decides the text networks by; its evidence is also the accuracy gauge's.
    auto: AutoRule<'static>,
    card: Option<(u32, u32)>,
    metrics: ModelMetrics,
}

impl<D: DeviceBackend> ExecutorSessions<D> {
    /// The `rust` executor's `rust` sessions beside the TensorRT side `trt`, chosen between by
    /// `choices`; every load's executor is recorded in `metrics`.
    pub fn new(
        rust: Arc<dyn Sessions<D>>,
        trt: Arc<dyn TrtSide<D>>,
        choices: ExecutorChoices,
        metrics: ModelMetrics,
    ) -> Self {
        Self {
            rust,
            trt,
            choices,
            rows_precision: RowsPrecisions::default(),
            auto: AutoRule::committed(),
            card: None,
            metrics,
        }
    }

    /// The precision of the image encoders and the OCR networks on the TensorRT executor (`auto`
    /// until named).
    #[must_use]
    pub fn with_rows_precisions(mut self, rows_precision: RowsPrecisions) -> Self {
        self.rows_precision = rows_precision;
        self
    }

    #[cfg(test)]
    fn with_auto_rule(mut self, auto: AutoRule<'static>) -> Self {
        self.auto = auto;
        self
    }

    /// The compute capability of the card the sessions run on, as the CUDA driver reports it: the card
    /// class of the accuracy evidence and the `rust` executor's precision rule do not wait for the
    /// TensorRT library to open.
    #[must_use]
    pub fn with_card(mut self, capability: (u32, u32)) -> Self {
        self.card = Some(capability);
        self
    }

    /// The card's compute capability: the driver's when told, else the TensorRT host's.
    fn capability(&self) -> Option<(u32, u32)> {
        self.card
            .or_else(|| self.trt.host().ok().map(capability_of))
    }

    /// Says which executor `model` loads on: the gauge once the load is done, and the log when
    /// `auto` fell back to `rust`.
    fn record(&self, model: &str, resolution: &Resolution, served: Option<&Served>) {
        if let Some(detail) = &resolution.detail {
            tracing::warn!(
                %model,
                executor = resolution.executor.name(),
                reason = resolution.reason.name(),
                "no TensorRT engine can run, the rust executor serves the model: {detail}"
            );
        } else {
            tracing::info!(
                %model,
                executor = resolution.executor.name(),
                reason = resolution.reason.name(),
                "executor"
            );
        }
        self.metrics
            .executor_chosen(model, resolution.executor.name(), resolution.reason.name());
        if let Some(served) = served {
            self.record_accuracy(model, served);
        }
    }

    /// The measured accuracy of what `model` was placed on, for the gauge and the log: a warning when
    /// the placed precision keeps less than 99 % of FP32's score, "not measured" with no entry.
    fn record_accuracy(&self, model: &str, served: &Served) {
        let readings = self.auto.evidence.readings(served);
        for r in &readings {
            if r.warning {
                tracing::warn!(
                    %model,
                    executor = r.executor,
                    precision = r.precision,
                    metric = r.metric,
                    ratio = r.ratio,
                    card = %r.card,
                    dataset = %r.dataset,
                    "accuracy warning: the placed precision keeps less than 99% of FP32's score"
                );
            } else if r.metric == accuracy::NOT_MEASURED {
                tracing::info!(%model, executor = r.executor, precision = r.precision, "accuracy at this precision is not measured");
            }
        }
        self.metrics.accuracy.chosen(model, &readings);
    }

    /// What `model`, whose folder is `at`, runs on: its weights, the executor, the precision it is
    /// built at (`None` when not known) and the card class (known while the TensorRT library opened).
    fn served(&self, at: &Folder, executor: Executor, precision: Option<Precision>) -> Served {
        Served {
            weights_sha256: accuracy::weights_sha256_in(&at.dir),
            executor: executor.name(),
            precision: precision.map(precision_name),
            card_class: self.capability().map(accuracy::card_class_of),
        }
    }

    /// The precision the `rust` executor builds one-network family `net`, whose folder is `at`, at on this card.
    fn rust_rows_precision(&self, net: Option<RowsNet>, at: &Folder) -> Option<Precision> {
        let card = self.capability()?;
        let weights = accuracy::weights_sha256_in(&at.dir);
        self.rows_precision
            .on_rust(net?, card, weights.as_deref(), self.auto)
            .ok()
            .map(|r| r.precision)
    }

    /// Why `auto` keeps `net`, whose folder is `at`, on its FP32 engine on the card of `host`, `None` when it may
    /// run FP16 (the rule of [`RowsNet::auto_fp32_reason`], on the TensorRT executor).
    fn tensorrt_fp32_reason(
        &self,
        net: RowsNet,
        at: &Folder,
        host: &TrtHost,
    ) -> Option<&'static str> {
        let class = accuracy::card_class_of(capability_of(host));
        let weights = accuracy::weights_sha256_in(&at.dir);
        let case = AutoCase {
            executor: Executor::TensorRt,
            card_class: &class,
            weights_sha256: weights.as_deref(),
        };
        net.auto_fp32_reason(case, self.auto)
    }

    /// A text tower has no TensorRT form (plan 09 section 3.4: the build requests no engine of it,
    /// and it stays FP32 under every setting), so it runs on the `rust` executor whatever the
    /// setting of its family, `tensorrt` included. That is not a fallback and not a refusal: the
    /// log says so once per load and the gauge carries the reason `text_tower`.
    fn text_tower(&self, id: &ModelId) {
        let resolution = if self.choices.of(Family::Clip) == ExecutorChoice::Rust {
            Resolution::rust_chosen()
        } else {
            tracing::info!(
                model = %id.as_str(),
                "a text tower has no TensorRT engine: the rust executor serves it under every executor setting"
            );
            Resolution {
                executor: Executor::Rust,
                reason: Reason::TextTower,
                detail: None,
            }
        };
        self.metrics.executor_chosen(
            id.as_str(),
            resolution.executor.name(),
            resolution.reason.name(),
        );
    }
}

impl<D: DeviceBackend> ExecutorSessions<D> {
    /// The placement of `name` (folder `at`), a network of `family` with no TensorRT form: the `rust` executor
    /// at `precision` under every setting. The build requests no engine of it ([`crate::models::trt::needed`]),
    /// so no setting sends it to TensorRT or refuses it; the log says so once per load and the gauge carries
    /// `reason` (the detector tail reads box, pose and oriented-box heads only, so a classifier and a
    /// segmentation head have no TensorRT form; the landmark models have no tail).
    fn rust_only(
        &self,
        (family, name): (Family, &str),
        (at, precision): (&Folder, Precision),
        reason: Reason,
    ) -> Placement {
        let resolution = if self.choices.of(family) == ExecutorChoice::Rust {
            Resolution::rust_chosen()
        } else {
            tracing::info!(
                model = %name,
                reason = reason.name(),
                "the model has no TensorRT engine: the rust executor serves it under every executor setting"
            );
            Resolution {
                executor: Executor::Rust,
                reason,
                detail: None,
            }
        };
        Placement {
            served: Some(self.served(at, Executor::Rust, Some(precision))),
            resolution,
            ..Placement::rust()
        }
    }

    /// Where model `name` of `family` loads: the engine it needs is looked for (`shapes` at
    /// `precision`), the setting resolved against it (plan 09 section 4.4) and, for TensorRT, the
    /// family's `tails` and the lease of the session planned from the engine's record before
    /// anything is allocated.
    fn place(
        &self,
        (family, name): (Family, &str),
        (at, shapes, precision): (&Folder, &[(usize, usize)], Precision),
        governor: &Arc<EvictingGovernor>,
        tails: impl FnOnce() -> Result<PlacedTails, String>,
    ) -> Result<Placement, LoadError> {
        let choice = self.choices.of(family);
        if choice == ExecutorChoice::Rust {
            return Ok(Placement {
                served: Some(self.served(at, Executor::Rust, Some(precision))),
                ..Placement::rust()
            });
        }
        let found = find_engine(
            self.trt.host(),
            name,
            at,
            precision,
            &fixed_profiles(shapes),
        );
        let resolution =
            resolve(family, name, choice, verdict(family), &found.state).map_err(failed)?;
        let served = Some(self.served(at, resolution.executor, Some(precision)));
        if resolution.executor == Executor::Rust {
            return Ok(Placement {
                resolution,
                trt: None,
                served,
            });
        }
        let Some(engine) = found.current else {
            return Err(failed(format!("{name}: a current engine was not kept")));
        };
        let tails = tails().map_err(failed)?;
        let guard = precision == Precision::Fp16;
        let lease = tails
            .lease(&engine.record, at.max_batch, guard)
            .map_err(|e| failed(format!("{name}: {}: {e}", engine.dir.display())))?;
        Ok(Placement {
            served,
            resolution,
            trt: Some(Arc::new(TrtPlacement {
                engine,
                tails,
                lease,
                guard,
                governor: Arc::clone(governor),
            })),
        })
    }
}

impl<D: DeviceBackend> ExecutorSessions<D> {
    /// The precision a one-network family is placed at and its engine: the FP16 engine when the
    /// choice resolves to FP16 on this card, the FP32 engine otherwise. Under `auto`, an FP16
    /// engine that cannot run (missing or stale) is replaced by the FP32 engine when that one is
    /// current, with the reason in the log; an explicit `fp16` keeps its refusal.
    fn find_rows_engine(
        &self,
        family: Family,
        name: &str,
        at: &Folder,
        profiles: &[ShapeRange],
        (want, kind): (PrecisionChoice, Rows),
    ) -> (Precision, Found) {
        let what = format!("the {} networks", family.name());
        let precision = match self.trt.host() {
            Ok(host) => match rows_net(family, kind)
                .filter(|_| want == PrecisionChoice::Auto)
                .and_then(|net| self.tensorrt_fp32_reason(net, at, host))
            {
                Some(why) => {
                    tracing::info!(%name, "the engine serves it in FP32: {why}");
                    Precision::Fp32
                }
                None => want.resolve(capability_of(host), &what),
            },
            Err(_) if want == PrecisionChoice::Fp16 => Precision::Fp16,
            Err(_) => Precision::Fp32,
        };
        let found = find_engine(self.trt.host(), name, at, precision, profiles);
        if precision == Precision::Fp16 && want == PrecisionChoice::Auto && found.current.is_none()
        {
            let fp32 = find_engine(self.trt.host(), name, at, Precision::Fp32, profiles);
            if fp32.current.is_some() {
                tracing::warn!(
                    %name,
                    "no FP16 engine can run ({:?}): the FP32 engine serves the model",
                    found.state
                );
                return (Precision::Fp32, fp32);
            }
        }
        (precision, found)
    }
}

/// The compute capability of the card an engine host names (`"8.6"`); `(0, 0)` for text that is
/// not one, which no FP16 rule accepts.
fn capability_of(host: &TrtHost) -> (u32, u32) {
    let mut parts = host.compute_capability.split('.');
    let mut next = || parts.next().and_then(|p| p.parse().ok()).unwrap_or(0);
    (next(), next())
}

/// The network of a one-network family whose rows are `kind`, as the `rust` executor's precision rule
/// names it.
fn rows_net(family: Family, kind: Rows) -> Option<RowsNet> {
    match (family, kind) {
        (Family::Pe, _) => Some(RowsNet::Pe),
        (Family::Clip, _) => Some(RowsNet::ClipImage),
        (Family::Plate, _) => Some(RowsNet::Plate),
        (Family::Ocr, Rows::Map) => Some(RowsNet::OcrDet),
        (Family::Ocr, Rows::Probabilities) => Some(RowsNet::OcrRec),
        _ => None,
    }
}

/// A refused placement as the load's failure.
fn failed(error: impl std::fmt::Display) -> LoadError {
    LoadError::Failed(error.to_string())
}

impl<D: DeviceBackend> Sessions<D> for ExecutorSessions<D> {
    fn yolo_precision(&self) -> Precision {
        self.rust.yolo_precision()
    }

    fn faces_precision(&self) -> Precision {
        self.rust.faces_precision()
    }

    fn rows_precision(&self, net: RowsNet) -> Result<Precision, LoadError> {
        self.rust.rows_precision(net)
    }

    fn place_yolo(
        &self,
        name: &str,
        at: &Folder,
        spec: &yolors::arch::Spec,
        shapes: &[(usize, usize)],
        governor: &Arc<EvictingGovernor>,
    ) -> Result<Placement, LoadError> {
        if shapes
            .first()
            .is_some_and(|&hw| !has_tensorrt_form(AnswerShape::of(spec, hw).task))
        {
            return Ok(self.rust_only(
                (Family::Yolo, name),
                (at, self.rust.yolo_precision()),
                Reason::TaskHead,
            ));
        }
        let tails = || DetectorTails::of(spec, shapes).map(|t| PlacedTails::Detector(Arc::new(t)));
        self.place(
            (Family::Yolo, name),
            (at, shapes, self.rust.yolo_precision()),
            governor,
            tails,
        )
    }

    fn place_faces(
        &self,
        name: &str,
        at: &Folder,
        manifest: &faces_rs::manifest::Manifest,
        shapes: &[(usize, usize)],
        governor: &Arc<EvictingGovernor>,
    ) -> Result<Placement, LoadError> {
        if !faces::has_tensorrt_form(&manifest.architecture) {
            return Ok(self.rust_only(
                (Family::Faces, name),
                (at, self.rust.faces_precision()),
                Reason::LandmarkModel,
            ));
        }
        let tails = || FaceTails::of(manifest, shapes).map(|t| PlacedTails::Faces(Arc::new(t)));
        self.place(
            (Family::Faces, name),
            (at, shapes, self.rust.faces_precision()),
            governor,
            tails,
        )
    }

    fn yolo_on(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &yolors::manifest::Manifest,
        shapes: &[(usize, usize)],
        placement: &Placement,
    ) -> Result<Box<dyn DetectRun>, LoadError> {
        let run = match &placement.trt {
            Some(p) => self.trt.yolo(ctx, at, p)?,
            None => self.rust.yolo(ctx, at, manifest, shapes)?,
        };
        self.record(
            ctx.id.as_str(),
            &placement.resolution,
            placement.served.as_ref(),
        );
        Ok(run)
    }

    fn yolo(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &yolors::manifest::Manifest,
        shapes: &[(usize, usize)],
    ) -> Result<Box<dyn DetectRun>, LoadError> {
        self.yolo_on(ctx, at, manifest, shapes, &Placement::rust())
    }

    fn place_rows(
        &self,
        family: Family,
        name: &str,
        at: &Folder,
        serving: &Serving,
        governor: &Arc<EvictingGovernor>,
    ) -> Result<RowsPlacement, LoadError> {
        let kind = serving.kind;
        let choice = self.choices.of(family);
        let want = self.rows_precision.of(family).unwrap_or_default();
        let net = rows_net(family, kind);
        if choice == ExecutorChoice::Rust {
            let precision = self.rust_rows_precision(net, at);
            return Ok(RowsPlacement {
                served: Some(self.served(at, Executor::Rust, precision)),
                ..RowsPlacement::rust()
            });
        }
        let (precision, found) =
            self.find_rows_engine(family, name, at, &serving.profiles, (want, kind));
        let resolution =
            resolve(family, name, choice, verdict(family), &found.state).map_err(failed)?;
        let Some(engine) = found
            .current
            .filter(|_| resolution.executor == Executor::TensorRt)
        else {
            let precision = self.rust_rows_precision(net, at);
            return Ok(RowsPlacement {
                served: Some(self.served(at, Executor::Rust, precision)),
                resolution,
                trt: None,
            });
        };
        let served = Some(self.served(at, Executor::TensorRt, Some(precision)));
        let guard = precision == Precision::Fp16;
        let at_engine = |e: String| failed(format!("{name}: {}: {e}", engine.dir.display()));
        // a true range is one engine served per shape on first use; a fixed engine's shapes are
        // all made at load
        let ranged = serving.profiles.iter().any(|p| p.only().is_none());
        let (tails, lease) = if ranged {
            let plan = RangePlan::of(&engine.record, serving, at.max_batch).map_err(at_engine)?;
            let lease = plan.lease(guard).map_err(at_engine)?;
            (RowsShapes::Range(Arc::new(plan)), lease)
        } else {
            let tails = RowsTails::of(&engine.record, &serving.warm, kind).map_err(at_engine)?;
            let lease =
                rows_lease(&engine.record, &tails, at.max_batch, guard).map_err(at_engine)?;
            (RowsShapes::Fixed(Arc::new(tails)), lease)
        };
        Ok(RowsPlacement {
            served,
            resolution,
            trt: Some(Arc::new(TrtRowsPlacement {
                engine,
                tails,
                lease,
                guard,
                governor: Arc::clone(governor),
            })),
        })
    }

    fn trt_rows(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        placement: &TrtRowsPlacement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.trt.rows(ctx, at, placement)
    }

    fn record_rows(&self, id: &ModelId, placement: &RowsPlacement) {
        self.record(
            id.as_str(),
            &placement.resolution,
            placement.served.as_ref(),
        );
    }

    fn pe(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.rust.pe(ctx, at, manifest)
    }

    fn clip_image(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.rust.clip_image(ctx, at, manifest)
    }

    fn clip_text(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn TextRun>, LoadError> {
        self.text_tower(ctx.id);
        self.rust.clip_text(ctx, at, manifest)
    }

    fn plate(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &vit_rs::manifest::Manifest,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.rust.plate(ctx, at, manifest)
    }

    fn faces_on(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &faces_rs::manifest::Manifest,
        shapes: &[(usize, usize)],
        placement: &Placement,
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        let run = match &placement.trt {
            Some(p) => self.trt.faces(ctx, at, p)?,
            None => self.rust.faces(ctx, at, manifest, shapes)?,
        };
        self.record(
            ctx.id.as_str(),
            &placement.resolution,
            placement.served.as_ref(),
        );
        Ok(run)
    }

    fn faces(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &faces_rs::manifest::Manifest,
        shapes: &[(usize, usize)],
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.faces_on(ctx, at, manifest, shapes, &Placement::rust())
    }

    fn ocr(
        &self,
        ctx: &LoadContext<'_, D>,
        at: &Folder,
        manifest: &ppocr_rs::manifest::Manifest,
        shapes: &[ppocr_rs::buckets::Shape],
    ) -> Result<Box<dyn RowsRun>, LoadError> {
        self.rust.ocr(ctx, at, manifest, shapes)
    }
}

#[cfg(test)]
mod tests;
