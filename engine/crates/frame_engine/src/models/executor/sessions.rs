//! [`ExecutorSessions`]: the [`Sessions`] the families load on, each model on the executor its
//! settings resolve to (plan 09 section 3.1). The registry and the branches never learn which
//! executor ran; the gauge `op_frame_engine_model_executor` and the log say it.

use std::sync::Arc;

use gpu_nn::net::fp16::Precision;
use gpu_runtime::{DeviceBackend, EvictingGovernor, LoadContext, LoadError, ModelId};

use super::{
    EngineState, Executor, ExecutorChoice, ExecutorChoices, PlacedTails, Placement, Resolution,
    TrtPlacement, resolve, verdict,
};
use crate::models::clip::TextRun;
use crate::models::families::{Family, Folder, Sessions};
use crate::models::metrics::ModelMetrics;
use crate::models::rows::RowsRun;
use crate::models::trt::detect::DetectorTails;
use crate::models::trt::embed::{Rows, RowsPlacement, RowsTails, TrtRowsPlacement, rows_lease};
use crate::models::trt::engine_dir::Expected;
use crate::models::trt::faces::FaceTails;
use crate::models::trt::{TrtSide, find_engine};
use crate::models::yolo::DetectRun;

/// The sessions of both executors and the settings that choose between them.
pub struct ExecutorSessions<D: DeviceBackend> {
    rust: Arc<dyn Sessions<D>>,
    trt: Arc<dyn TrtSide<D>>,
    choices: ExecutorChoices,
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
            metrics,
        }
    }

    /// Says which executor `model` loads on: the gauge once the load is done, and the log when
    /// `auto` fell back to `rust`.
    fn record(&self, model: &str, resolution: &Resolution) {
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
    }

    /// A family the TensorRT executor serves no engine of in this build: `rust`, or the refusal
    /// of a family set to `tensorrt`.
    fn rust_only(&self, id: &ModelId, family: Family) -> Result<(), LoadError> {
        let state = EngineState::Missing(format!(
            "the TensorRT executor serves no {} engine in this build",
            family.name()
        ));
        let resolution = resolve(
            family,
            id.as_str(),
            self.choices.of(family),
            verdict(family),
            &state,
        )
        .map_err(|e| LoadError::Failed(e.to_string()))?;
        self.record(id.as_str(), &resolution);
        Ok(())
    }
}

impl<D: DeviceBackend> ExecutorSessions<D> {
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
            return Ok(Placement::rust());
        }
        let found = find_engine(self.trt.host(), name, at, precision, shapes);
        let resolution =
            resolve(family, name, choice, verdict(family), &found.state).map_err(failed)?;
        if resolution.executor == Executor::Rust {
            return Ok(Placement {
                resolution,
                trt: None,
            });
        }
        let (Some(engine), Some(expected)) = (found.current, found.expected) else {
            return Err(failed(format!("{name}: a current engine was not kept")));
        };
        let tails = tails().map_err(failed)?;
        let guard = precision == Precision::Fp16;
        let lease = tails
            .lease(&engine.record, at.max_batch, guard)
            .map_err(|e| failed(format!("{name}: {}: {e}", engine.dir.display())))?;
        let rerun = guard.then(|| Expected {
            precision: "fp32".to_owned(),
            ..expected
        });
        Ok(Placement {
            resolution,
            trt: Some(Arc::new(TrtPlacement {
                engine,
                tails,
                lease,
                rerun,
                governor: Arc::clone(governor),
            })),
        })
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

    fn place_yolo(
        &self,
        name: &str,
        at: &Folder,
        spec: &yolors::arch::Spec,
        shapes: &[(usize, usize)],
        governor: &Arc<EvictingGovernor>,
    ) -> Result<Placement, LoadError> {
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
        self.record(ctx.id.as_str(), &placement.resolution);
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
        (kind, shapes): (Rows, &[(usize, usize)]),
        governor: &Arc<EvictingGovernor>,
    ) -> Result<RowsPlacement, LoadError> {
        let choice = self.choices.of(family);
        if choice == ExecutorChoice::Rust {
            return Ok(RowsPlacement::rust());
        }
        // these networks run FP32 (TF32 allowed): no FP16 guard, no rerun engine
        let found = find_engine(self.trt.host(), name, at, Precision::Fp32, shapes);
        let resolution =
            resolve(family, name, choice, verdict(family), &found.state).map_err(failed)?;
        let Some(engine) = found
            .current
            .filter(|_| resolution.executor == Executor::TensorRt)
        else {
            return Ok(RowsPlacement {
                resolution,
                trt: None,
            });
        };
        let at_engine = |e: String| failed(format!("{name}: {}: {e}", engine.dir.display()));
        let tails = RowsTails::of(&engine.record, shapes, kind).map_err(at_engine)?;
        let lease = rows_lease(&engine.record, &tails, at.max_batch).map_err(at_engine)?;
        Ok(RowsPlacement {
            resolution,
            trt: Some(Arc::new(TrtRowsPlacement {
                engine,
                tails: Arc::new(tails),
                lease,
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
        self.record(id.as_str(), &placement.resolution);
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
        self.rust_only(ctx.id, Family::Clip)?;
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
        self.record(ctx.id.as_str(), &placement.resolution);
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
