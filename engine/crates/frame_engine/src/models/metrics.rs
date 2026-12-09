//! The series of the in-process models (plan section 6.5; Triton's names are not imitated), and
//! the two hooks that feed them: [`Metered`] wraps a family's builder so every batch it runs is
//! counted and timed whatever the family, and [`ModelEvents`] counts loads and unloads from the
//! registry's own events. The card gauges are set by [`super::InProcess::sample`].

use std::sync::atomic::AtomicU64;
use std::time::Instant;

use gpu_runtime::{
    DeviceBackend, Fault, LoadContext, LoadError, Model, ModelBuilder, ModelId, PlanError,
    RuntimeEvents, ScratchSlot,
};
use gpu_sched::Batch;
use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::registry::Registry;

use super::job::{InferJob, Outputs, ShapeKey};

type Seconds = Counter<f64, AtomicU64>;

/// Label set of a series split by model.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByModel {
    /// The model's repository name.
    pub model: String,
}

impl ByModel {
    fn of(model: &str) -> Self {
        Self {
            model: model.to_owned(),
        }
    }
}

/// Every series of the in-process models. Cheap to clone: clones share the counts.
#[derive(Clone, Default)]
pub struct ModelMetrics {
    /// Calls answered (`op_frame_engine_model_inference_count`).
    pub inference_count: Family<ByModel, Counter>,
    /// Batches run (`op_frame_engine_model_exec_count`).
    pub exec_count: Family<ByModel, Counter>,
    /// Seconds calls waited in the batcher (`op_frame_engine_model_queue_seconds`).
    pub queue_seconds: Family<ByModel, Seconds>,
    /// Seconds batches ran (`op_frame_engine_model_compute_seconds`).
    pub compute_seconds: Family<ByModel, Seconds>,
    /// Device bytes of weights leased to the model; the scratch arena is shared and has its own
    /// lease (`op_frame_engine_model_device_bytes`).
    pub device_bytes: Family<ByModel, Gauge>,
    /// Seconds spent building models (`op_frame_engine_model_load_seconds`).
    pub load_seconds: Family<ByModel, Seconds>,
    /// Models made ready (`op_frame_engine_model_loads`).
    pub loads: Family<ByModel, Counter>,
    /// Models unloaded (`op_frame_engine_model_unloads`).
    pub unloads: Family<ByModel, Counter>,
    /// FP16 batches that overflowed and were rerun in FP32 (`op_frame_engine_model_fp16_fallbacks`).
    pub fp16_fallbacks: Family<ByModel, Counter>,
    /// Scratch slots in use (`op_frame_engine_scratch_slots_busy`).
    pub scratch_slots_busy: Gauge,
    /// Bytes of weights resident, shared tensors once (`op_frame_engine_weight_store_bytes`).
    pub weight_store_bytes: Gauge,
}

impl ModelMetrics {
    /// Register every series with `registry`; the exposition adds `_total` to counters.
    pub(crate) fn register(&self, registry: &mut Registry) {
        let counters = [
            (
                "model_inference_count",
                "Calls an in-process model answered, by model",
                &self.inference_count,
            ),
            (
                "model_exec_count",
                "Batches an in-process model ran, by model",
                &self.exec_count,
            ),
            (
                "model_loads",
                "In-process models made ready, by model",
                &self.loads,
            ),
            (
                "model_fp16_fallbacks",
                "FP16 batches that overflowed and were rerun in FP32, by model",
                &self.fp16_fallbacks,
            ),
            (
                "model_unloads",
                "In-process models unloaded, by model",
                &self.unloads,
            ),
        ];
        for (name, help, family) in counters {
            registry.register(format!("op_frame_engine_{name}"), help, family.clone());
        }
        let seconds = [
            (
                "model_queue_seconds",
                "Seconds calls waited in an in-process model's batcher, by model",
                &self.queue_seconds,
            ),
            (
                "model_compute_seconds",
                "Seconds an in-process model ran batches, by model",
                &self.compute_seconds,
            ),
            (
                "model_load_seconds",
                "Seconds spent building an in-process model, by model",
                &self.load_seconds,
            ),
        ];
        for (name, help, family) in seconds {
            registry.register(format!("op_frame_engine_{name}"), help, family.clone());
        }
        registry.register(
            "op_frame_engine_model_device_bytes",
            "Device bytes of weights leased to an in-process model, by model",
            self.device_bytes.clone(),
        );
        registry.register(
            "op_frame_engine_scratch_slots_busy",
            "Scratch slots of the in-process models in use",
            self.scratch_slots_busy.clone(),
        );
        registry.register(
            "op_frame_engine_weight_store_bytes",
            "Bytes of weights resident on the card, a tensor shared by models counted once",
            self.weight_store_bytes.clone(),
        );
    }
}

/// The registry's lifecycle events as counts.
pub struct ModelEvents(pub ModelMetrics);

impl RuntimeEvents for ModelEvents {
    fn vram_overrun(&self, model: &ModelId) {
        tracing::warn!(%model, "a model's allocator used more than 10% over what it declared");
    }

    fn model_loaded(&self, model: &ModelId, loaded: bool) {
        let family = if loaded {
            &self.0.loads
        } else {
            &self.0.unloads
        };
        family.get_or_create(&ByModel::of(model.as_str())).inc();
    }
}

/// A family's builder, counted and timed: the model it builds records every batch it runs.
pub struct Metered<B> {
    inner: B,
    model: String,
    metrics: ModelMetrics,
}

impl<B> Metered<B> {
    /// `inner`, recording under the name `model`.
    pub fn new(inner: B, model: &str, metrics: ModelMetrics) -> Self {
        Self {
            inner,
            model: model.to_owned(),
            metrics,
        }
    }
}

impl<D, B> ModelBuilder<D> for Metered<B>
where
    D: DeviceBackend,
    B: ModelBuilder<D>,
    B::Model: Model<D, Job = InferJob, Key = ShapeKey>,
{
    type Model = MeteredModel<B::Model>;

    fn scratch_bytes(&self, batch_size: u32) -> Result<u64, PlanError> {
        self.inner.scratch_bytes(batch_size)
    }

    fn build(&self, ctx: &LoadContext<'_, D>) -> Result<Self::Model, LoadError> {
        let started = Instant::now();
        let inner = self.inner.build(ctx)?;
        self.metrics
            .load_seconds
            .get_or_create(&ByModel::of(&self.model))
            .inc_by(started.elapsed().as_secs_f64());
        Ok(MeteredModel {
            inner,
            model: ByModel::of(&self.model),
            metrics: self.metrics.clone(),
        })
    }
}

/// A model that records the batches it runs.
pub struct MeteredModel<M> {
    inner: M,
    model: ByModel,
    metrics: ModelMetrics,
}

impl<D, M> Model<D> for MeteredModel<M>
where
    D: DeviceBackend,
    M: Model<D, Job = InferJob, Key = ShapeKey>,
{
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(
        &mut self,
        scratch: &mut ScratchSlot<D>,
        batch: &Batch<InferJob, ShapeKey>,
    ) -> Result<Vec<Outputs>, Fault> {
        let started = Instant::now();
        let ran = self.inner.run(scratch, batch);
        let m = &self.metrics;
        m.compute_seconds
            .get_or_create(&self.model)
            .inc_by(started.elapsed().as_secs_f64());
        m.exec_count.get_or_create(&self.model).inc();
        if ran.is_ok() {
            m.inference_count
                .get_or_create(&self.model)
                .inc_by(batch.items.len() as u64);
            m.queue_seconds
                .get_or_create(&self.model)
                .inc_by(batch.items.iter().map(|i| i.queued.as_secs_f64()).sum());
        }
        ran
    }

    fn warm_up(&mut self, scratch: &mut ScratchSlot<D>, batch_size: u32) -> Result<(), Fault> {
        self.inner.warm_up(scratch, batch_size)
    }
}
