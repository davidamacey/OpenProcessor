//! The series of the in-process models (plan section 6.5), and
//! the two hooks that feed them: [`Metered`] wraps a family's builder so every batch it runs is
//! counted and timed whatever the family, and [`ModelEvents`] counts loads and unloads from the
//! registry's own events. The card gauges are set by [`super::InProcess::sample`].

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gpu_runtime::{
    DeviceBackend, Fault, Launched, LoadContext, LoadError, Model, ModelBuilder, ModelId,
    RuntimeEvents,
};
use gpu_sched::Batch;
use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::{Histogram, exponential_buckets};
use prometheus_client::registry::Registry;

use super::accuracy_metrics::AccuracyMetrics;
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

/// The counters of the input shapes a model makes ready on their first call (the OCR networks): each
/// such call, and its seconds, the load and its run.
pub struct ShapeLoads {
    count: Counter,
    seconds: Seconds,
}

impl ShapeLoads {
    /// The counters of `model` in `metrics`.
    #[must_use]
    pub fn of(metrics: &ModelMetrics, model: &ModelId) -> Self {
        let by = ByModel::of(model.as_str());
        Self {
            count: metrics.shape_loads.get_or_create(&by).clone(),
            seconds: metrics.shape_load_seconds.get_or_create(&by).clone(),
        }
    }

    /// One such call, which took `took`.
    pub fn record(&self, took: Duration) {
        self.count.inc();
        self.seconds.inc_by(took.as_secs_f64());
    }
}

/// Label set of the executor gauge: the model, the executor that runs it and why (plan 09
/// section 4.4).
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByExecutor {
    /// The model's repository name.
    pub model: String,
    /// `rust` or `tensorrt`.
    pub executor: String,
    /// `chosen`, `verdict_rust`, `engine_missing`, `engine_stale`, `text_tower`, `task_head` or
    /// `landmark_model`.
    pub reason: String,
}

/// The executor of each model: chosen while it loads, shown once it is loaded.
#[derive(Debug, Default)]
struct Executors {
    loading: HashMap<String, ByExecutor>,
    shown: HashMap<String, ByExecutor>,
}

/// Upper bounds of the rows-per-batch histogram: the batch sizes the models are built for.
const BATCH_ROWS_BUCKETS: [f64; 12] = [
    1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0,
];

fn batch_rows_histogram() -> Histogram {
    Histogram::new(BATCH_ROWS_BUCKETS)
}

/// From 0.1 ms to 0.8 s: a video's call is meant to wait well under a millisecond, a photo's up to
/// the model's delay.
fn queue_wait_histogram() -> Histogram {
    Histogram::new(exponential_buckets(0.000_1, 2.0, 14))
}

/// Every series of the in-process models. Cheap to clone: clones share the counts.
#[derive(Clone)]
pub struct ModelMetrics {
    /// Calls answered (`op_frame_engine_model_inference_count`).
    pub inference_count: Family<ByModel, Counter>,
    /// Batches run (`op_frame_engine_model_exec_count`).
    pub exec_count: Family<ByModel, Counter>,
    /// Rows of each batch run
    /// (`op_frame_engine_model_batch_rows`). Its count is the batches run and its sum the rows, so
    /// sum over count is the mean rows per batch; a call of several images is several rows.
    pub batch_rows: Family<ByModel, Histogram, fn() -> Histogram>,
    /// How long each call waited in the batcher, from its submission to the start of its batch
    /// (`op_frame_engine_model_queue_wait_seconds`).
    pub queue_wait: Family<ByModel, Histogram, fn() -> Histogram>,
    /// Seconds calls waited in the batcher (`op_frame_engine_model_queue_seconds`).
    pub queue_seconds: Family<ByModel, Seconds>,
    /// Seconds batches ran (`op_frame_engine_model_compute_seconds`).
    pub compute_seconds: Family<ByModel, Seconds>,
    /// Device bytes leased to the model: its weights and its session's arena
    /// (`op_frame_engine_model_device_bytes`).
    pub device_bytes: Family<ByModel, Gauge>,
    /// Seconds spent building models (`op_frame_engine_model_load_seconds`).
    pub load_seconds: Family<ByModel, Seconds>,
    /// Models made ready (`op_frame_engine_model_loads`).
    pub loads: Family<ByModel, Counter>,
    /// Models unloaded (`op_frame_engine_model_unloads`).
    pub unloads: Family<ByModel, Counter>,
    /// Images whose FP16 pass reached a value that is not finite: each failed its call with
    /// `fp16_non_finite` (`op_frame_engine_model_fp16_non_finite`).
    pub fp16_non_finite: Family<ByModel, Counter>,
    /// Input shapes a model made ready on their first call, the OCR networks' lazy shapes: lowered
    /// on the `rust` executor, a new `(shape, batch)` of a range engine on TensorRT
    /// (`op_frame_engine_model_shape_loads`).
    pub shape_loads: Family<ByModel, Counter>,
    /// Seconds of those first calls, the load and its run (`op_frame_engine_model_shape_load_seconds`).
    pub shape_load_seconds: Family<ByModel, Seconds>,
    /// Bytes of weights resident, shared tensors once (`op_frame_engine_weight_store_bytes`).
    pub weight_store_bytes: Gauge,
    /// 1 for each loaded model, labelled with its executor and why
    /// (`op_frame_engine_model_executor`).
    pub executor: Family<ByExecutor, Gauge>,
    /// The measured accuracy of what each loaded model was placed on.
    pub accuracy: AccuracyMetrics,
    /// Not a series (never registered): when each model was last used ([`Self::used`]), in
    /// milliseconds since the epoch.
    last_used_ms: Family<ByModel, Gauge>,
    executors: Arc<Mutex<Executors>>,
}

impl Default for ModelMetrics {
    fn default() -> Self {
        Self {
            inference_count: Family::default(),
            exec_count: Family::default(),
            batch_rows: Family::new_with_constructor(batch_rows_histogram),
            queue_wait: Family::new_with_constructor(queue_wait_histogram),
            queue_seconds: Family::default(),
            compute_seconds: Family::default(),
            device_bytes: Family::default(),
            load_seconds: Family::default(),
            loads: Family::default(),
            unloads: Family::default(),
            fp16_non_finite: Family::default(),
            shape_loads: Family::default(),
            shape_load_seconds: Family::default(),
            weight_store_bytes: Gauge::default(),
            executor: Family::default(),
            accuracy: AccuracyMetrics::default(),
            last_used_ms: Family::default(),
            executors: Arc::default(),
        }
    }
}

impl ModelMetrics {
    /// `model` is loading on `executor` for `reason`: the gauge shows it once the load is done.
    pub fn executor_chosen(&self, model: &str, executor: &str, reason: &str) {
        let labels = ByExecutor {
            model: model.to_owned(),
            executor: executor.to_owned(),
            reason: reason.to_owned(),
        };
        self.executors
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .loading
            .insert(model.to_owned(), labels);
    }

    /// The executor of a loaded model, `rust` or `tensorrt`; `None` for one that is not loaded.
    pub(crate) fn executor_of(&self, model: &str) -> Option<String> {
        self.executors
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .shown
            .get(model)
            .map(|labels| labels.executor.clone())
    }

    /// `model` answered a call, or finished loading, at `at`.
    pub(crate) fn used(&self, model: &str, at: SystemTime) {
        let ms = at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis());
        self.last_used_ms
            .get_or_create(&ByModel::of(model))
            .set(i64::try_from(ms).unwrap_or(i64::MAX));
    }

    /// When `model` was last used ([`Self::used`]), in milliseconds since the epoch; 0 for a model
    /// never loaded.
    #[must_use]
    pub(crate) fn last_used_ms(&self, model: &str) -> u64 {
        self.last_used_ms
            .get(&ByModel::of(model))
            .map_or(0, |ms| u64::try_from(ms.get()).unwrap_or(0))
    }

    /// `model` was made ready (`loaded`) or unloaded: its executor's series is shown or removed.
    fn executor_loaded(&self, model: &str, loaded: bool) {
        self.accuracy.loaded(model, loaded);
        let mut executors = self
            .executors
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(old) = executors.shown.remove(model) {
            self.executor.remove(&old);
        }
        if let Some(labels) = executors.loading.remove(model).filter(|_| loaded) {
            self.executor.get_or_create(&labels).set(1);
            executors.shown.insert(model.to_owned(), labels);
        }
    }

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
                "model_fp16_non_finite",
                "Images whose FP16 pass reached a value that is not finite and failed with fp16_non_finite, by model",
                &self.fp16_non_finite,
            ),
            (
                "model_unloads",
                "In-process models unloaded, by model",
                &self.unloads,
            ),
            (
                "model_shape_loads",
                "Input shapes an in-process model made ready on their first call, by model",
                &self.shape_loads,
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
            (
                "model_shape_load_seconds",
                "Seconds of the first calls that made a new input shape ready, by model",
                &self.shape_load_seconds,
            ),
        ];
        for (name, help, family) in seconds {
            registry.register(format!("op_frame_engine_{name}"), help, family.clone());
        }
        registry.register(
            "op_frame_engine_model_batch_rows",
            "Rows of each batch an in-process model ran; the count is the batches and the sum the rows, by model",
            self.batch_rows.clone(),
        );
        registry.register(
            "op_frame_engine_model_queue_wait_seconds",
            "Seconds each call waited in an in-process model's batcher before its batch started, by model",
            self.queue_wait.clone(),
        );
        registry.register(
            "op_frame_engine_model_device_bytes",
            "Device bytes of weights leased to an in-process model, by model",
            self.device_bytes.clone(),
        );
        registry.register(
            "op_frame_engine_model_executor",
            "1 for each loaded in-process model, by model, the executor that runs it (rust or tensorrt) and why",
            self.executor.clone(),
        );
        self.accuracy.register(registry);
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
        self.0.executor_loaded(model.as_str(), loaded);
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

impl<M> MeteredModel<M> {
    /// Records one batch that ran from `started` until now; an `answered` one counts its calls.
    fn record(&self, batch: &Batch<InferJob, ShapeKey>, started: Instant, answered: bool) {
        let m = &self.metrics;
        m.compute_seconds
            .get_or_create(&self.model)
            .inc_by(started.elapsed().as_secs_f64());
        m.exec_count.get_or_create(&self.model).inc();
        m.batch_rows
            .get_or_create(&self.model)
            .observe(f64::from(batch.rows()));
        let waits = m.queue_wait.get_or_create(&self.model);
        for item in &batch.items {
            waits.observe(item.queued.as_secs_f64());
        }
        if answered {
            m.inference_count
                .get_or_create(&self.model)
                .inc_by(batch.items.len() as u64);
            m.queue_seconds
                .get_or_create(&self.model)
                .inc_by(batch.items.iter().map(|i| i.queued.as_secs_f64()).sum());
            m.used(&self.model.model, SystemTime::now());
        }
    }
}

impl<D, M> Model<D> for MeteredModel<M>
where
    D: DeviceBackend,
    M: Model<D, Job = InferJob, Key = ShapeKey>,
{
    type Job = InferJob;
    type Key = ShapeKey;

    fn run(&mut self, batch: &Batch<InferJob, ShapeKey>) -> Result<Vec<Outputs>, Fault> {
        let started = Instant::now();
        let ran = self.inner.run(batch);
        self.record(batch, started, ran.is_ok());
        ran
    }

    /// The inner model's launch, recorded when the batch is answered: a queued batch counts the
    /// seconds from its launch to its answer, so two batches in flight both count the time they
    /// overlapped.
    fn launch(
        &mut self,
        batch: &Batch<InferJob, ShapeKey>,
    ) -> Result<Launched<Self, InferJob, ShapeKey>, Fault> {
        let started = Instant::now();
        match self.inner.launch(batch) {
            Ok(Launched::Queued(finish)) => Ok(Launched::Queued(Box::new(
                move |model: &mut Self, batch: &Batch<InferJob, ShapeKey>| {
                    let ran = finish(&mut model.inner, batch);
                    model.record(batch, started, ran.is_ok());
                    ran
                },
            ))),
            Ok(Launched::Done(outputs)) => {
                self.record(batch, started, true);
                Ok(Launched::Done(outputs))
            }
            Err(fault) => {
                self.record(batch, started, false);
                Err(fault)
            }
        }
    }

    fn warm_up(&mut self, batch_size: u32) -> Result<(), Fault> {
        self.inner.warm_up(batch_size)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use gpu_runtime::fake::FakeDevice;
    use gpu_sched::{BatchItem, Class};

    use super::*;
    use crate::models::job::{InferJob, ShapeKey};
    use crate::models::wired::test_support::job_of;

    /// A model over a fake stream that queues every batch and answers it at the finish; `log`
    /// says what ran.
    struct Queuing(Arc<Mutex<Vec<&'static str>>>);

    impl Model<FakeDevice> for Queuing {
        type Job = InferJob;
        type Key = ShapeKey;

        fn run(&mut self, batch: &Batch<InferJob, ShapeKey>) -> Result<Vec<Outputs>, Fault> {
            self.0.lock().unwrap().push("run");
            Ok(vec![Vec::new(); batch.items.len()])
        }

        fn launch(
            &mut self,
            _batch: &Batch<InferJob, ShapeKey>,
        ) -> Result<Launched<Self, InferJob, ShapeKey>, Fault> {
            self.0.lock().unwrap().push("launch");
            Ok(Launched::Queued(Box::new(
                |model: &mut Self, batch: &Batch<InferJob, ShapeKey>| {
                    model.0.lock().unwrap().push("finish");
                    Ok(vec![Vec::new(); batch.items.len()])
                },
            )))
        }
    }

    fn batch(calls: u64) -> Batch<InferJob, ShapeKey> {
        Batch {
            key: ShapeKey::of(&[]),
            items: (1..=calls)
                .map(|id| BatchItem {
                    item: job_of(id, &[1, 3, 2, 2], 0x1000 * id),
                    rows: 1,
                    class: Class::Bulk,
                    queued: std::time::Duration::ZERO,
                })
                .collect(),
        }
    }

    #[test]
    fn a_metered_model_launches_through_its_inner_model_and_counts_the_batch_at_its_answer() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut model = MeteredModel {
            inner: Queuing(Arc::clone(&log)),
            model: ByModel::of("m"),
            metrics: ModelMetrics::default(),
        };
        let batch = batch(2);
        let Launched::Queued(finish) = model.launch(&batch).expect("launched") else {
            panic!("the inner model queues the batch; the meter must not run it to its end");
        };
        let by = ByModel::of("m");
        let counted = |m: &MeteredModel<Queuing>| {
            (
                m.metrics.exec_count.get_or_create(&by).get(),
                m.metrics.inference_count.get_or_create(&by).get(),
            )
        };
        assert_eq!(*log.lock().unwrap(), ["launch"]);
        assert_eq!(counted(&model), (0, 0), "nothing is answered yet");
        let answers = finish(&mut model, &batch).expect("answered");
        assert_eq!(answers.len(), 2);
        assert_eq!(*log.lock().unwrap(), ["launch", "finish"]);
        assert_eq!(
            counted(&model),
            (1, 2),
            "one batch of two calls, counted once"
        );
    }

    #[test]
    fn a_shape_lowered_on_its_first_call_is_counted_with_its_seconds() {
        let metrics = ModelMetrics::default();
        let loads = ShapeLoads::of(&metrics, &ModelId::new("ocr"));
        loads.record(Duration::from_millis(700));
        loads.record(Duration::from_millis(500));
        let by = ByModel::of("ocr");
        assert_eq!(metrics.shape_loads.get_or_create(&by).get(), 2);
        let seconds = metrics.shape_load_seconds.get_or_create(&by).get();
        assert!((seconds - 1.2).abs() < 1e-9, "{seconds}");
        let mut registry = Registry::default();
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
