//! The engine's Prometheus series: the names, kinds and labels of `frame_engine/stage_metrics.py`
//! (the generated contract lists them: `metrics` and `stages`), plus the process series of
//! Python's `ProcessCollector`, read from `/proc/self`. Served on `OP_FRAME_ENGINE_METRICS_PORT`,
//! which also answers `GET /engines/needed?model=<name>` ([`needed::NeedsSource`]).
//!
//! The text is OpenMetrics (`prometheus-client` 0.26 writes no other): a counter family `x`
//! appears as `x_total`, as in the Python engine's, but without its `_created` series.

use std::convert::Infallible;
use std::future::Future;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, LazyLock, OnceLock};

use bytes::Bytes;
use http_body_util::Full;
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use prometheus_client::collector::Collector;
use prometheus_client::encoding::text::encode;
use prometheus_client::encoding::{DescriptorEncoder, EncodeLabelSet, EncodeMetric};
use prometheus_client::metrics::counter::{ConstCounter, Counter};
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::{ConstGauge, Gauge};
use prometheus_client::registry::Registry;
use tokio::net::TcpListener;

use crate::models::ModelMetrics;
use crate::models::trt::needed;
use crate::video::metrics::VideoMetrics;

/// The content type of [`Metrics::render`] (OpenMetrics 1.0).
pub const CONTENT_TYPE: &str = "application/openmetrics-text; version=1.0.0; charset=utf-8";

/// Label set of a series split by pipeline stage.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByStage {
    /// Stage name, one of the contract's `stages`.
    pub stage: String,
}

/// Label set of a series split by the plan a photo ran.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByPlan {
    /// The plan's branches in the contract's order joined with `+` (`detect+embed_frame`), or
    /// `none` for a plan with no branch. The vocabulary of branches is closed, so the values are
    /// bounded (prometheus.io, "Instrumentation": labels of bounded cardinality).
    pub plan: String,
}

/// Label set of a series split by outcome.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByOutcome {
    /// Outcome of the wait or conversion, for example `admitted` or `timeout`.
    pub outcome: String,
}

/// Label set of a series split by cause.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByCause {
    /// What caused the event, for example the overload cause.
    pub cause: String,
}

/// Label set of a series split by the container of a photo.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByContainer {
    /// The container the photo was in: `jpeg`, `heif`, `png`, `jxl`, `jp2`, `psd`, `svg` or `image`.
    pub container: String,
}

/// Label set of a series split by the container of a refused photo and why it was refused.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByRefusal {
    /// The container the photo was in (as [`ByContainer`]; `image` also holds a file no decoder named).
    pub container: String,
    /// `unsupported`, `corrupt`, `too_large` or `other`: one closed list for every container.
    pub reason: String,
}

/// The host route's refusals. The route is called from the decode lanes and the admission step, which hold no
/// handle to the metrics, so the counter is process-wide (one engine per process, one registry) and
/// [`Metrics::new`] registers this same family.
static HOST_REFUSALS: LazyLock<Family<ByRefusal, Counter>> = LazyLock::new(Family::default);

/// The counter of photos the host route refused, by container and reason.
#[must_use]
pub fn host_refusals() -> &'static Family<ByRefusal, Counter> {
    &HOST_REFUSALS
}

/// Label set of a series split by the kind of a memory lease.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByKind {
    /// `weights` or `workspace`.
    pub kind: String,
}

/// Label set of a series split by CUDA error code.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByCode {
    /// The `cudaError` code of the sticky error.
    pub code: String,
}

/// Label set of a failed model-server call.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByModelCall {
    /// Name of the model that was called.
    pub model: String,
    /// gRPC status code of the failure.
    pub code: String,
    /// `deadline` when no answer arrived in time, `rejected` when the server answered an error.
    pub reason: String,
}

/// Label set of an answered image.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ByImage {
    /// `ok` or the reason the image failed.
    pub status: String,
    /// How the image was decoded, from the contract's `decode_routes`.
    pub decode_route: String,
}

type Seconds = Counter<f64, AtomicU64>;

/// Every series of one engine process. The fields are public: the front writes the ones it owns
/// (`overloads`, `deadlines`), the pipeline the rest.
pub struct Metrics {
    registry: Registry,
    /// Wall seconds spent per stage, summed over images (`op_frame_engine_stage_seconds`).
    pub stage_seconds: Family<ByStage, Seconds>,
    /// Images that ran each stage (`op_frame_engine_stage_observations`).
    pub stage_observations: Family<ByStage, Counter>,
    /// Photos answered `ok`, by the plan they ran (`op_frame_engine_plan_photos`).
    pub plan_photos: Family<ByPlan, Counter>,
    /// Wall seconds from arrival to the answer of those photos (`op_frame_engine_plan_seconds`).
    pub plan_seconds: Family<ByPlan, Seconds>,
    /// Where a scrape reads the requests admitted and not yet answered (`op_frame_engine_in_flight`).
    in_flight: Arc<OnceLock<InFlightCount>>,
    /// Bytes of the input region handed out.
    pub slab_in_use: Gauge,
    /// Most bytes of the region handed out so far.
    pub slab_peak: Gauge,
    /// Requests that waited for room in the region.
    pub slab_waits: Gauge,
    /// Bytes of the decoded-frame budget held by requests.
    pub budget_in_use: Gauge,
    /// Requests that waited for the frame budget, by outcome (`admitted` or `timeout`).
    pub budget_waits: Family<ByOutcome, Counter>,
    /// Bytes of the host decode budget held by host-route decodes.
    pub host_decode_in_use: Gauge,
    /// Photos decoded reduced because they were larger than the frame cap, by container.
    pub reduced_decodes: Family<ByContainer, Counter>,
    /// Photos the host route refused in admission or decode, by container and reason.
    pub host_refusals: Family<ByRefusal, Counter>,
    /// Failed model-server calls, by model, gRPC status and reason.
    pub model_call_errors: Family<ByModelCall, Counter>,
    /// Requests answered `DEADLINE_EXCEEDED`, by the stage they were last in.
    pub deadlines: Family<ByStage, Counter>,
    /// Images answered, by status and decode route.
    pub outcomes: Family<ByImage, Counter>,
    /// CUDA contexts lost to a sticky error, by error code.
    pub context_lost: Family<ByCode, Counter>,
    /// Requests answered with the overload status, by cause.
    pub overloads: Family<ByCause, Counter>,
    /// Decoded frames by what their colour profile asked: `srgb`, `converted` or `ignored`.
    pub colour: Family<ByOutcome, Counter>,
    /// Device bytes held by the cached profile-to-sRGB tables.
    pub colour_table_bytes: Gauge,
    /// Device bytes nvJPEG's lane buffers hold now (counted, outside the frame cap).
    pub nvjpeg_in_use: Gauge,
    /// The most device bytes nvJPEG's lane buffers held since start.
    pub nvjpeg_peak: Gauge,
    /// Device bytes the frame pool holds from the driver, in use or cached.
    pub pool_reserved: Gauge,
    /// The most device bytes the frame pool held at once.
    pub pool_reserved_peak: Gauge,
    /// Bytes on the memory ledger by lease kind (`weights`, `workspace`).
    pub ledger_bytes: Family<ByKind, Gauge>,
    /// Times the idle frame pool was trimmed.
    pub pool_trims: Counter,
    /// The in-process models' series (v0.8.0 plan 6.5); empty while no model runs in process.
    pub models: ModelMetrics,
    /// The video service's series (`op_frame_engine_video_*`), fed when a video run ends.
    pub video: VideoMetrics,
}

/// Registers a family; the encoder ends each help text with a full stop, so the text given
/// does not.
fn register(
    registry: &mut Registry,
    name: &str,
    help: &str,
    metric: impl prometheus_client::registry::Metric,
) {
    registry.register(name, help.trim_end_matches('.'), metric);
}

/// The series of the work inside the engine: stages, in flight, the region and the frame budget.
fn register_work_series(registry: &mut Registry, m: &Metrics) {
    register(
        registry,
        "op_frame_engine_stage_seconds",
        "Wall seconds the worker thread spent in a frame engine stage; a model call in \
             flight counts only while the worker waits for its answer (crop_jpeg: host-thread \
             encode seconds summed over the crops).",
        m.stage_seconds.clone(),
    );
    register(
        registry,
        "op_frame_engine_stage_observations",
        "Images that ran a frame engine stage.",
        m.stage_observations.clone(),
    );
    register(
        registry,
        "op_frame_engine_plan_photos",
        "Photos answered ok, by the plan they ran: the plan's branches in the contract's order \
             joined with +.",
        m.plan_photos.clone(),
    );
    register(
        registry,
        "op_frame_engine_plan_seconds",
        "Wall seconds from a photo's arrival to its ok answer, by the plan it ran (the \
             seconds of the photos counted in op_frame_engine_plan_photos).",
        m.plan_seconds.clone(),
    );
    register(
        registry,
        "op_frame_engine_slab_in_use_bytes",
        "Bytes of the region handed out.",
        m.slab_in_use.clone(),
    );
    register(
        registry,
        "op_frame_engine_slab_peak_bytes",
        "Most bytes of the region handed out.",
        m.slab_peak.clone(),
    );
    register(
        registry,
        "op_frame_engine_slab_waits",
        "Requests that waited for room in the region.",
        m.slab_waits.clone(),
    );
    register(
        registry,
        "op_frame_engine_budget_in_use_bytes",
        "Bytes of the decoded-frame budget held by requests.",
        m.budget_in_use.clone(),
    );
    register(
        registry,
        "op_frame_engine_host_decode_bytes_in_use",
        "Bytes of the host decode budget held by host-route decodes.",
        m.host_decode_in_use.clone(),
    );
    register(
        registry,
        "op_frame_engine_reduced_decodes",
        "Photos decoded reduced because they were larger than the frame cap, by container.",
        m.reduced_decodes.clone(),
    );
    register(
        registry,
        "op_frame_engine_host_refusals",
        "Photos the host route refused in admission or decode, by container and reason (unsupported, corrupt, too_large or other).",
        m.host_refusals.clone(),
    );
    register(
        registry,
        "op_frame_engine_budget_waits",
        "Requests that waited for device memory, by outcome (admitted or timeout).",
        m.budget_waits.clone(),
    );
}

/// The series of the requests and their failures: model calls, deadlines, outcomes, overloads, colour.
fn register_request_series(registry: &mut Registry, m: &Metrics) {
    register(
        registry,
        "op_frame_engine_model_call_errors",
        "Failed model-server calls, by model, gRPC status and reason (deadline: no answer \
             in time; unavailable: the channel or server went away; client: the client library \
             failed the call; rejected: the server answered an error).",
        m.model_call_errors.clone(),
    );
    register(
        registry,
        "op_frame_engine_request_deadlines",
        "Requests answered DEADLINE_EXCEEDED at the request deadline, by the stage they \
             were last in.",
        m.deadlines.clone(),
    );
    register(
        registry,
        "op_frame_engine_images",
        "Images answered, by status (ok or the reason) and decode route.",
        m.outcomes.clone(),
    );
    register(
        registry,
        "op_frame_engine_context_lost",
        "CUDA contexts lost to a sticky CUDA error, by cudaError code; the process then \
             exits for a restart (a dying process may not be scraped: changes() over \
             process_start_time_seconds counts the restarts).",
        m.context_lost.clone(),
    );
    register(
        registry,
        "op_frame_engine_overloads",
        "Requests answered with the overload status, by cause.",
        m.overloads.clone(),
    );
    register(
        registry,
        "op_frame_engine_colour",
        "Decoded frames by what the embedded colour profile asked: srgb (untagged or sRGB, \
             untouched), converted (to sRGB on the GPU) or ignored (not an RGB profile).",
        m.colour.clone(),
    );
    register(
        registry,
        "op_frame_engine_colour_table_bytes",
        "Device bytes held by the cached profile-to-sRGB tables.",
        m.colour_table_bytes.clone(),
    );
    register(
        registry,
        "op_frame_engine_nvjpeg_in_use_bytes",
        "Device bytes held by the decode lanes' nvJPEG buffers (grow-only, outside the frame cap).",
        m.nvjpeg_in_use.clone(),
    );
    register(
        registry,
        "op_frame_engine_nvjpeg_peak_bytes",
        "Most device bytes the decode lanes' nvJPEG buffers held.",
        m.nvjpeg_peak.clone(),
    );
    register(
        registry,
        "op_frame_engine_frame_pool_reserved_bytes",
        "Device bytes the frame pool holds from the driver now, in use or cached.",
        m.pool_reserved.clone(),
    );
    register(
        registry,
        "op_frame_engine_frame_pool_reserved_peak_bytes",
        "Most device bytes the frame pool held at once.",
        m.pool_reserved_peak.clone(),
    );
    register(
        registry,
        "op_frame_engine_frame_pool_trims",
        "Times the idle frame pool was trimmed, giving its cached memory back to the driver.",
        m.pool_trims.clone(),
    );
    register(
        registry,
        "op_frame_engine_ledger_bytes",
        "Bytes on the device memory ledger, by lease kind (weights or workspace).",
        m.ledger_bytes.clone(),
    );
}

impl Metrics {
    /// A registry with every series registered at zero, plus the process series.
    pub fn new() -> Arc<Self> {
        let mut registry = Registry::default();
        let m = Self {
            stage_seconds: Family::default(),
            stage_observations: Family::default(),
            plan_photos: Family::default(),
            plan_seconds: Family::default(),
            in_flight: Arc::default(),
            slab_in_use: Gauge::default(),
            slab_peak: Gauge::default(),
            slab_waits: Gauge::default(),
            budget_in_use: Gauge::default(),
            budget_waits: Family::default(),
            host_decode_in_use: Gauge::default(),
            reduced_decodes: Family::default(),
            host_refusals: host_refusals().clone(),
            model_call_errors: Family::default(),
            deadlines: Family::default(),
            outcomes: Family::default(),
            context_lost: Family::default(),
            overloads: Family::default(),
            colour: Family::default(),
            colour_table_bytes: Gauge::default(),
            nvjpeg_in_use: Gauge::default(),
            nvjpeg_peak: Gauge::default(),
            pool_reserved: Gauge::default(),
            pool_reserved_peak: Gauge::default(),
            ledger_bytes: Family::default(),
            pool_trims: Counter::default(),
            models: ModelMetrics::default(),
            video: VideoMetrics::default(),
            registry: Registry::default(),
        };
        register_work_series(&mut registry, &m);
        register_request_series(&mut registry, &m);
        m.models.register(&mut registry);
        m.video.register(&mut registry);
        registry.register_collector(Box::new(LiveInFlight(Arc::clone(&m.in_flight))));
        registry.register_collector(Box::new(ProcessSeries));
        Arc::new(Self { registry, ..m })
    }

    /// Gives the scrape the count of the requests in flight (`op_frame_engine_in_flight`). Set once, by the front
    /// that owns the cap; a later call changes nothing. Until then the series reads 0.
    pub fn set_in_flight_source(&self, count: impl Fn() -> u32 + Send + Sync + 'static) {
        let _ = self.in_flight.set(Box::new(count));
    }

    /// The exposition text of every series.
    ///
    /// # Panics
    ///
    /// Never in practice: the encoder only writes to a `String`, which cannot fail.
    pub fn render(&self) -> String {
        let mut text = String::new();
        encode(&mut text, &self.registry).expect("writing to a String does not fail");
        text
    }

    /// Adds one image's seconds per stage (`StageClock.publish`): each stage's seconds and one
    /// observation.
    pub fn publish_stages<'a>(&self, seconds: impl IntoIterator<Item = (&'a str, f64)>) {
        for (stage, secs) in seconds {
            let label = ByStage {
                stage: stage.to_owned(),
            };
            self.stage_seconds.get_or_create(&label).inc_by(secs);
            self.stage_observations.get_or_create(&label).inc();
        }
    }

    /// Counts one photo answered `ok` for the plan `branches` (in the contract's order) and adds
    /// its `seconds` from arrival to answer.
    pub fn publish_plan(&self, branches: &[String], seconds: f64) {
        let label = ByPlan {
            plan: plan_key(branches),
        };
        self.plan_photos.get_or_create(&label).inc();
        self.plan_seconds.get_or_create(&label).inc_by(seconds);
    }

    /// Counts a request answered `DEADLINE_EXCEEDED` in `stage`.
    pub fn count_deadline(&self, stage: &str) {
        self.deadlines
            .get_or_create(&ByStage {
                stage: stage.to_owned(),
            })
            .inc();
    }

    /// Counts a request answered with the overload status for `cause`.
    pub fn count_overload(&self, cause: &str) {
        self.overloads
            .get_or_create(&ByCause {
                cause: cause.to_owned(),
            })
            .inc();
    }
}

/// The label value of a plan: its branches joined with `+`, `none` for no branch.
pub fn plan_key(branches: &[String]) -> String {
    if branches.is_empty() {
        "none".to_owned()
    } else {
        branches.join("+")
    }
}

type InFlightCount = Box<dyn Fn() -> u32 + Send + Sync>;

/// The requests admitted and not yet answered, read at each scrape from the cap itself: a value set when a
/// request enters and leaves would keep a stale count whenever a request's future is dropped between the two.
struct LiveInFlight(Arc<OnceLock<InFlightCount>>);

impl std::fmt::Debug for LiveInFlight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LiveInFlight")
    }
}

impl Collector for LiveInFlight {
    fn encode(&self, mut encoder: DescriptorEncoder) -> Result<(), std::fmt::Error> {
        let gauge = ConstGauge::new(i64::from(self.0.get().map_or(0, |count| count())));
        gauge.encode(encoder.encode_descriptor(
            "op_frame_engine_in_flight",
            "Requests admitted and not yet answered.",
            None,
            gauge.metric_type(),
        )?)
    }
}

/// The `process_*` series of Python's `ProcessCollector`, read from `/proc/self` at each scrape
/// (proc(5): `stat` for the CPU time, start time and memory, `fd` and `limits` for the
/// descriptors). A series whose source cannot be read is left out, as there.
#[derive(Debug)]
struct ProcessSeries;

impl Collector for ProcessSeries {
    fn encode(&self, mut encoder: DescriptorEncoder) -> Result<(), std::fmt::Error> {
        let Ok(me) = procfs::process::Process::myself() else {
            return Ok(());
        };
        if let Ok(stat) = me.stat() {
            let ticks = procfs::ticks_per_second() as f64;
            let page = procfs::page_size();
            let started = procfs::boot_time_secs().map_or(0.0, |boot| boot as f64)
                + stat.starttime as f64 / ticks;
            let gauges = [
                (
                    "process_virtual_memory_bytes",
                    "Virtual memory size in bytes.",
                    stat.vsize as f64,
                ),
                (
                    "process_resident_memory_bytes",
                    "Resident memory size in bytes.",
                    (stat.rss * page) as f64,
                ),
                (
                    "process_start_time_seconds",
                    "Start time of the process since unix epoch in seconds.",
                    started,
                ),
            ];
            for (name, help, value) in gauges {
                let gauge = ConstGauge::new(value);
                gauge.encode(encoder.encode_descriptor(
                    name,
                    help,
                    None,
                    gauge.metric_type(),
                )?)?;
            }
            let cpu = ConstCounter::new((stat.utime + stat.stime) as f64 / ticks);
            cpu.encode(encoder.encode_descriptor(
                "process_cpu_seconds",
                "Total user and system CPU time spent in seconds.",
                None,
                cpu.metric_type(),
            )?)?;
        }
        if let Ok(open) = me.fd_count() {
            let gauge = ConstGauge::new(open as f64);
            gauge.encode(encoder.encode_descriptor(
                "process_open_fds",
                "Number of open file descriptors.",
                None,
                gauge.metric_type(),
            )?)?;
        }
        if let Ok(limits) = me.limits()
            && let procfs::process::LimitValue::Value(max) = limits.max_open_files.soft_limit
        {
            let gauge = ConstGauge::new(max as f64);
            gauge.encode(encoder.encode_descriptor(
                "process_max_fds",
                "Maximum number of open file descriptors.",
                None,
                gauge.metric_type(),
            )?)?;
        }
        Ok(())
    }
}

/// The answer to `request`: the engines `needs` says a model needs at [`needed::NEEDED_PATH`]
/// (read from disk off the network threads), the exposition at every other path (as the Python
/// engine's `start_http_server` does).
async fn answer(
    request: &Request<hyper::body::Incoming>,
    metrics: &Metrics,
    needs: Option<&Arc<needed::NeedsSource>>,
) -> Response<Full<Bytes>> {
    let reply = |status: u16, kind: &str, body: Bytes| {
        Response::builder()
            .status(status)
            .header("content-type", kind)
            .body(Full::new(body))
            .expect("a response with a valid status and one header")
    };
    if request.uri().path() != needed::NEEDED_PATH {
        return reply(200, CONTENT_TYPE, Bytes::from(metrics.render()));
    }
    let Some(needs) = needs else {
        return reply(
            404,
            TEXT,
            Bytes::from_static(b"this engine serves no model repository"),
        );
    };
    let needs = Arc::clone(needs);
    let query = request.uri().query().map(str::to_owned);
    let answered = tokio::task::spawn_blocking(move || needs.answer(query.as_deref())).await;
    match answered {
        Ok(a) => reply(a.status, TEXT, Bytes::from(a.body)),
        Err(e) => reply(500, TEXT, Bytes::from(e.to_string())),
    }
}

/// The content type of the answers that are not the exposition.
const TEXT: &str = "text/plain; charset=utf-8";

/// Serves the exposition on `listener` to every GET, whatever the path, and the engines a model
/// needs at [`needed::NEEDED_PATH`] (from `needs`; 404 without a repository), until `stop`
/// completes.
///
/// # Panics
///
/// Never in practice: building a response with a valid status and one header cannot fail.
pub async fn serve(
    listener: TcpListener,
    metrics: Arc<Metrics>,
    needs: Option<Arc<needed::NeedsSource>>,
    stop: impl Future<Output = ()>,
) {
    tokio::pin!(stop);
    loop {
        let stream = tokio::select! {
            () = &mut stop => return,
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => stream,
                Err(_) => continue,
            },
        };
        let metrics = Arc::clone(&metrics);
        let needs = needs.clone();
        tokio::spawn(async move {
            let service = service_fn(move |request: Request<hyper::body::Incoming>| {
                let metrics = Arc::clone(&metrics);
                let needs = needs.clone();
                async move { Ok::<_, Infallible>(answer(&request, &metrics, needs.as_ref()).await) }
            });
            // a scraper that hangs up mid-answer is its own business
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(stream), service)
                .await;
        });
    }
}

/// `(sample name, labels)` of every line of an exposition, for tests: `name{a="b"} value` is
/// `("name", "a=\"b\"")`.
#[cfg(test)]
fn samples(text: &str) -> Vec<(String, String, String)> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let (series, value) = l.rsplit_once(' ').expect("a value");
            match series.split_once('{') {
                Some((name, rest)) => (
                    name.to_owned(),
                    rest.trim_end_matches('}').to_owned(),
                    value.to_owned(),
                ),
                None => (series.to_owned(), String::new(), value.to_owned()),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::contract;

    #[test]
    fn counters_and_gauges_appear_under_the_python_names() {
        let m = Metrics::new();
        m.publish_stages([("detect", 0.25), ("decode", 1.5)]);
        m.publish_stages([("detect", 0.25)]);
        m.set_in_flight_source(|| 3);
        m.count_deadline("embed_pe_frame");
        m.count_overload("in_flight");
        let text = m.render();
        let s = samples(&text);
        let value = |name: &str, labels: &str| {
            s.iter()
                .find(|(n, l, _)| n == name && l == labels)
                .map(|(_, _, v)| v.clone())
        };
        assert_eq!(
            value("op_frame_engine_stage_seconds_total", "stage=\"detect\"").as_deref(),
            Some("0.5")
        );
        assert_eq!(
            value(
                "op_frame_engine_stage_observations_total",
                "stage=\"detect\""
            )
            .as_deref(),
            Some("2")
        );
        assert_eq!(
            value(
                "op_frame_engine_stage_observations_total",
                "stage=\"decode\""
            )
            .as_deref(),
            Some("1")
        );
        assert_eq!(value("op_frame_engine_in_flight", "").as_deref(), Some("3"));
        assert_eq!(
            value(
                "op_frame_engine_request_deadlines_total",
                "stage=\"embed_pe_frame\""
            )
            .as_deref(),
            Some("1")
        );
        assert_eq!(
            value("op_frame_engine_overloads_total", "cause=\"in_flight\"").as_deref(),
            Some("1")
        );
        assert!(text.ends_with("# EOF\n"));
    }

    #[test]
    fn every_family_of_the_contract_is_exposed_with_its_kind() {
        let text = used().render();
        for family in &contract().metrics {
            let kind = &family.kind;
            assert!(
                text.contains(&format!("# TYPE {} {kind}\n", family.name)),
                "{} ({kind}) is missing:\n{text}",
                family.name
            );
        }
    }

    #[test]
    fn the_pool_and_ledger_gauges_are_exposed() {
        let m = Metrics::new();
        m.pool_reserved.set(11);
        m.pool_reserved_peak.set(13);
        m.pool_trims.inc();
        for (kind, v) in [("weights", 17), ("workspace", 19)] {
            m.ledger_bytes
                .get_or_create(&ByKind { kind: kind.into() })
                .set(v);
        }
        let text = m.render();
        for line in [
            "op_frame_engine_frame_pool_reserved_bytes 11\n",
            "op_frame_engine_frame_pool_reserved_peak_bytes 13\n",
            "op_frame_engine_frame_pool_trims_total 1\n",
            "op_frame_engine_ledger_bytes{kind=\"weights\"} 17\n",
            "op_frame_engine_ledger_bytes{kind=\"workspace\"} 19\n",
        ] {
            assert!(text.contains(line), "{line}: {text}");
        }
    }

    #[test]
    fn the_nvjpeg_lane_bytes_are_exposed_beside_the_contracts_families() {
        let m = Metrics::new();
        m.nvjpeg_in_use.set(5);
        m.nvjpeg_peak.set(7);
        let text = m.render();
        assert!(
            text.contains("op_frame_engine_nvjpeg_in_use_bytes 5\n"),
            "{text}"
        );
        assert!(
            text.contains("op_frame_engine_nvjpeg_peak_bytes 7\n"),
            "{text}"
        );
    }

    /// A registry with one sample in every labelled family (a family with no child has no line).
    fn used() -> Arc<Metrics> {
        let m = Metrics::new();
        m.publish_plan(&["detect".to_owned()], 0.5);
        m.budget_waits
            .get_or_create(&ByOutcome {
                outcome: "admitted".into(),
            })
            .inc();
        m.model_call_errors
            .get_or_create(&ByModelCall {
                model: "det".into(),
                code: "UNAVAILABLE".into(),
                reason: "deadline".into(),
            })
            .inc();
        m.outcomes
            .get_or_create(&ByImage {
                status: "ok".into(),
                decode_route: "gpu".into(),
            })
            .inc();
        m.context_lost
            .get_or_create(&ByCode { code: "700".into() })
            .inc();
        m.colour
            .get_or_create(&ByOutcome {
                outcome: "srgb".into(),
            })
            .inc();
        m.publish_stages([("queue", 0.0)]);
        m.count_deadline("queue");
        m.count_overload("slab");
        m
    }

    #[test]
    fn the_labels_of_each_family_are_the_contracts() {
        let m = used();
        let s = samples(&m.render());
        for family in &contract().metrics {
            let suffix = if family.kind == "counter" {
                "_total"
            } else {
                ""
            };
            let name = format!("{}{suffix}", family.name);
            let seen: Vec<&(String, String, String)> =
                s.iter().filter(|(n, _, _)| *n == name).collect();
            if family.labels.is_empty() {
                continue;
            }
            assert!(!seen.is_empty(), "{name} has no sample");
            for (_, labels, _) in seen {
                let keys: Vec<&str> = labels
                    .split(',')
                    .map(|kv| kv.split('=').next().unwrap_or(""))
                    .collect();
                assert_eq!(keys, family.labels, "{name}");
            }
        }
    }

    #[test]
    fn the_process_series_are_read_from_proc() {
        // CPU time is counted in clock ticks: burn a few so the counter is above zero
        let start = std::time::Instant::now();
        let mut x = 0u64;
        while start.elapsed() < std::time::Duration::from_millis(60) {
            x = std::hint::black_box(x.wrapping_add(1));
        }
        let text = Metrics::new().render();
        let s = samples(&text);
        let number = |name: &str| -> f64 {
            s.iter().find(|(n, _, _)| n == name).map_or_else(
                || panic!("{name}:\n{text}"),
                |(_, _, v)| v.parse().expect("a number"),
            )
        };
        assert!(number("process_resident_memory_bytes") > 1_000_000.0);
        assert!(number("process_virtual_memory_bytes") >= number("process_resident_memory_bytes"));
        assert!(number("process_open_fds") >= 3.0);
        assert!(number("process_max_fds") >= number("process_open_fds"));
        assert!(number("process_cpu_seconds_total") > 0.0);
        let started = number("process_start_time_seconds");
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_secs_f64();
        assert!(
            started > 1.0e9 && started <= now,
            "start {started} now {now}"
        );
    }

    #[test]
    fn a_photo_counts_once_under_its_plans_key_and_adds_its_seconds() {
        let m = Metrics::new();
        let plan: Vec<String> = ["detect", "embed_frame", "faces", "face_embed"]
            .map(String::from)
            .to_vec();
        m.publish_plan(&plan, 0.5);
        m.publish_plan(&plan, 0.25);
        m.publish_plan(&[], 1.0);
        let text = m.render();
        let key = "plan=\"detect+embed_frame+faces+face_embed\"";
        assert!(
            text.contains(&format!("op_frame_engine_plan_photos_total{{{key}}} 2")),
            "{text}"
        );
        assert!(
            text.contains(&format!("op_frame_engine_plan_seconds_total{{{key}}} 0.75")),
            "{text}"
        );
        assert!(text.contains("op_frame_engine_plan_photos_total{plan=\"none\"} 1"));
    }

    #[test]
    fn every_stage_of_the_contract_can_be_published() {
        let m = Metrics::new();
        m.publish_stages(contract().stages.iter().map(|stage| (stage.as_str(), 0.5)));
        let text = m.render();
        assert_eq!(contract().stages.len(), 31);
        for stage in &contract().stages {
            assert!(
                text.contains(&format!(
                    "op_frame_engine_stage_seconds_total{{stage=\"{stage}\"}} 0.5"
                )),
                "{stage}"
            );
        }
    }

    #[tokio::test]
    async fn the_endpoint_answers_a_scrape_with_the_exposition() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let m = Metrics::new();
        m.set_in_flight_source(|| 7);
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(serve(listener, m, None, async {
            let _ = stopped.await;
        }));
        let mut client = tokio::net::TcpStream::connect(addr).await.expect("connect");
        client
            .write_all(b"GET /metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            .await
            .expect("send");
        let mut reply = String::new();
        client.read_to_string(&mut reply).await.expect("read");
        assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
        assert!(
            reply
                .to_lowercase()
                .contains("content-type: application/openmetrics-text"),
            "{reply}"
        );
        assert!(reply.contains("op_frame_engine_in_flight 7"), "{reply}");
        stop.send(()).expect("stop");
        server.await.expect("the server ends when told to");
    }

    async fn get(addr: std::net::SocketAddr, target: &str) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut client = tokio::net::TcpStream::connect(addr).await.expect("connect");
        client
            .write_all(
                format!("GET {target} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").as_bytes(),
            )
            .await
            .expect("send");
        let mut reply = String::new();
        client.read_to_string(&mut reply).await.expect("read");
        reply
    }

    #[tokio::test]
    async fn the_engines_path_answers_from_the_repository_and_without_one_is_not_found() {
        let repo = tempfile::tempdir().expect("a repository");
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let needs = Arc::new(needed::NeedsSource {
            root: repo.path().to_owned(),
            settings: crate::models::config::NativeSettings::default(),
        });
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(serve(listener, Metrics::new(), Some(needs), async {
            let _ = stopped.await;
        }));
        let missing = get(addr, "/engines/needed?model=nothing_here").await;
        assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");
        assert!(missing.contains("nothing_here: no such model"), "{missing}");
        let bad = get(addr, "/engines/needed?model=../etc").await;
        assert!(bad.starts_with("HTTP/1.1 400"), "{bad}");
        // every other path is still the exposition
        let scrape = get(addr, "/metrics").await;
        assert!(
            scrape.starts_with("HTTP/1.1 200") && scrape.contains("# EOF"),
            "{scrape}"
        );
        stop.send(()).expect("stop");
        server.await.expect("the server ends when told to");

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(serve(listener, Metrics::new(), None, async {
            let _ = stopped.await;
        }));
        let none = get(addr, "/engines/needed?model=a").await;
        assert!(none.starts_with("HTTP/1.1 404"), "{none}");
        stop.send(()).expect("stop");
        server.await.expect("the server ends when told to");
    }
}
