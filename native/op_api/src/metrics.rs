//! The front's Prometheus series, from one registry served on [`crate::health::FRONT_METRICS_PATH`].
//!
//! `http_request_duration_seconds{method, route, status}` has the name, labels and buckets of
//! `src/core/metrics.py`. A request is observed by the process that answers it: the front observes
//! the routes it owns, and the requests it forwards are observed by the Python API (scraped on its
//! own port), so a dashboard that sums both counts each request once.
//!
//! The text is OpenMetrics (`prometheus-client` 0.26 writes no other); a counter `x` appears as
//! `x_total`.

use std::fmt;
use std::time::Duration;

use http::{Method, StatusCode};
use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::encoding::text::encode;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::histogram::Histogram;
use prometheus_client::registry::Registry;

/// The content type of [`Metrics::render`] (OpenMetrics 1.0).
pub const CONTENT_TYPE: &str = "application/openmetrics-text; version=1.0.0; charset=utf-8";

/// The latency buckets of `src/core/metrics.py`, in seconds.
const BUCKETS: [f64; 12] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
];

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct HttpLabels {
    method: String,
    route: String,
    status: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct ByReason {
    reason: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct CallLabels {
    call: String,
    outcome: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct ByOutcome {
    outcome: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct StoreFileLabels {
    kind: String,
    outcome: String,
}

/// How one internal photo-path call ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallOutcome {
    /// Answered 200 and every item succeeded.
    Ok,
    /// Answered 200 and at least one item is an error value.
    ItemErrors,
    /// Refused as a whole (422).
    Rejected,
    /// Could not be taken now (503 with `Retry-After`): no item was answered.
    Unavailable,
}

impl CallOutcome {
    fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::ItemErrors => "item_errors",
            Self::Rejected => "rejected",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Why a forwarded request got no answer from the Python API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardFailure {
    /// The connection could not be made, or timed out being made.
    Connect,
    /// The connection was made and then broke or sent something that is not HTTP.
    Upstream,
    /// The client's own request body failed (it gave up on an upload): not the Python API's fault.
    ClientAborted,
}

impl ForwardFailure {
    fn label(self) -> &'static str {
        match self {
            Self::Connect => "connect",
            Self::Upstream => "upstream",
            Self::ClientAborted => "client_aborted",
        }
    }
}

/// Every series of one front process.
pub struct Metrics {
    registry: Registry,
    http_duration: Family<HttpLabels, Histogram>,
    forward_failures: Family<ByReason, Counter>,
    shed: Counter,
    photo_path_calls: Family<CallLabels, Counter>,
    uploads: Family<ByOutcome, Counter>,
    upload_uploaded_call: Histogram,
    store_files_sent: Family<StoreFileLabels, Counter>,
}

impl Metrics {
    /// A registry holding the front's series, all at zero.
    #[must_use]
    pub fn new() -> Self {
        let mut registry = Registry::default();
        let http_duration =
            Family::<HttpLabels, Histogram>::new_with_constructor(|| Histogram::new(BUCKETS));
        registry.register(
            "http_request_duration_seconds",
            "HTTP request latency by method, route template, and status code",
            http_duration.clone(),
        );
        let forward_failures = Family::<ByReason, Counter>::default();
        registry.register(
            "op_api_forward_failures",
            "Requests the front could not get answered by the Python API, by reason",
            forward_failures.clone(),
        );
        let shed = Counter::default();
        registry.register(
            "op_api_requests_shed",
            "Requests answered 503 at once because the concurrency limit was reached",
            shed.clone(),
        );
        let photo_path_calls = Family::<CallLabels, Counter>::default();
        registry.register(
            "photo_path_calls",
            "Internal photo-path calls, by call and how they ended",
            photo_path_calls.clone(),
        );
        let uploads = Family::<ByOutcome, Counter>::default();
        registry.register(
            "uploads",
            "Upload requests, by how they ended",
            uploads.clone(),
        );
        let upload_uploaded_call = Histogram::new(BUCKETS);
        registry.register(
            "upload_uploaded_call_seconds",
            "Time of the call to the Python API that follows an upload",
            upload_uploaded_call.clone(),
        );
        let store_files_sent = Family::<StoreFileLabels, Counter>::default();
        registry.register(
            "store_files_sent",
            "Stored files the front sent for the Python API, by kind and how the send ended",
            store_files_sent.clone(),
        );
        Self {
            registry,
            http_duration,
            forward_failures,
            shed,
            photo_path_calls,
            uploads,
            upload_uploaded_call,
            store_files_sent,
        }
    }

    /// Record a request the front answered: its method, the route template, its status and how
    /// long it took.
    pub fn observe_http(
        &self,
        method: &Method,
        route: &str,
        status: StatusCode,
        elapsed: Duration,
    ) {
        self.http_duration
            .get_or_create(&HttpLabels {
                method: method.as_str().to_owned(),
                route: route.to_owned(),
                status: status.as_str().to_owned(),
            })
            .observe(elapsed.as_secs_f64());
    }

    /// Record a forwarded request that got no answer, by why.
    pub fn forward_failed(&self, failure: ForwardFailure) {
        self.forward_failures
            .get_or_create(&ByReason {
                reason: failure.label().to_owned(),
            })
            .inc();
    }

    /// Record a request shed at the concurrency limit.
    pub fn shed(&self) {
        self.shed.inc();
    }

    /// Count one internal photo-path call, once, by name and how it ended.
    pub fn photo_path_call(&self, call: &str, outcome: CallOutcome) {
        self.photo_path_calls
            .get_or_create(&CallLabels {
                call: call.to_owned(),
                outcome: outcome.label().to_owned(),
            })
            .inc();
    }

    /// Count one upload request by how it ended (a fixed word, never client text).
    pub fn upload_finished(&self, outcome: &'static str) {
        self.uploads
            .get_or_create(&ByOutcome {
                outcome: outcome.to_owned(),
            })
            .inc();
    }

    /// Record how long the call to the Python API after an upload took.
    pub fn observe_uploaded_call(&self, elapsed: Duration) {
        self.upload_uploaded_call.observe(elapsed.as_secs_f64());
    }

    /// Count one stored file the front sent for the Python API: its kind (`original` or a
    /// derived kind; `unknown` for a key the front refused to read) and how the send ended. Fixed
    /// words only, never client text.
    pub fn store_file_sent(&self, kind: &'static str, outcome: &'static str) {
        self.store_files_sent
            .get_or_create(&StoreFileLabels {
                kind: kind.to_owned(),
                outcome: outcome.to_owned(),
            })
            .inc();
    }

    /// The exposition text of every series.
    ///
    /// # Errors
    ///
    /// The encoder's formatting error, which does not happen for these series.
    pub fn render(&self) -> Result<String, fmt::Error> {
        let mut text = String::new();
        encode(&mut text, &self.registry)?;
        Ok(text)
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_observed_request_appears_with_the_python_series_name_and_labels() {
        let metrics = Metrics::new();
        metrics.observe_http(
            &Method::GET,
            "/live",
            StatusCode::OK,
            Duration::from_millis(7),
        );
        let text = metrics.render().unwrap();
        assert!(
            text.contains(
                "http_request_duration_seconds_count{method=\"GET\",route=\"/live\",status=\"200\"} 1"
            ),
            "{text}"
        );
        assert!(
            text.contains("http_request_duration_seconds_bucket{le=\"0.01\",method=\"GET\",route=\"/live\",status=\"200\"} 1"),
            "{text}"
        );
        assert!(text.contains("le=\"30.0\""), "{text}");
        assert!(
            text.contains("# TYPE http_request_duration_seconds histogram"),
            "{text}"
        );
    }

    #[test]
    fn the_counters_start_at_zero_series_free_and_count_what_happens() {
        let metrics = Metrics::new();
        metrics.shed();
        metrics.shed();
        metrics.forward_failed(ForwardFailure::Connect);
        let text = metrics.render().unwrap();
        assert!(text.contains("op_api_requests_shed_total 2"), "{text}");
        assert!(
            text.contains("op_api_forward_failures_total{reason=\"connect\"} 1"),
            "{text}"
        );
        assert!(!text.contains("reason=\"upstream\""), "{text}");
    }

    #[test]
    fn the_store_file_series_counts_by_kind_and_outcome() {
        let metrics = Metrics::new();
        metrics.store_file_sent("thumbs", "ok");
        metrics.store_file_sent("thumbs", "ok");
        metrics.store_file_sent("original", "not_found");
        let text = metrics.render().unwrap();
        for line in [
            "store_files_sent_total{kind=\"thumbs\",outcome=\"ok\"} 2",
            "store_files_sent_total{kind=\"original\",outcome=\"not_found\"} 1",
        ] {
            assert!(text.contains(line), "{line}: {text}");
        }
    }

    #[test]
    fn the_photo_path_and_upload_series_count_by_their_labels() {
        let metrics = Metrics::new();
        metrics.photo_path_call("fingerprint", CallOutcome::Ok);
        metrics.photo_path_call("fingerprint", CallOutcome::ItemErrors);
        metrics.photo_path_call("forget_originals", CallOutcome::Unavailable);
        metrics.upload_finished("ok");
        metrics.observe_uploaded_call(Duration::from_millis(30));
        let text = metrics.render().unwrap();
        for line in [
            "photo_path_calls_total{call=\"fingerprint\",outcome=\"ok\"} 1",
            "photo_path_calls_total{call=\"fingerprint\",outcome=\"item_errors\"} 1",
            "photo_path_calls_total{call=\"forget_originals\",outcome=\"unavailable\"} 1",
            "uploads_total{outcome=\"ok\"} 1",
            "upload_uploaded_call_seconds_count 1",
        ] {
            assert!(text.contains(line), "{line}: {text}");
        }
    }
}
