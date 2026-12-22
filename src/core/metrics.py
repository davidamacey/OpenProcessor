"""
Prometheus metrics for the Visual AI API.

Exposes HTTP-level instrumentation via the ``/metrics`` endpoint. Metric
objects live here (not in routers) so middleware and any future worker
code can import them without circular imports.

Multi-worker note: with several uvicorn workers each process keeps its
own registry, so a scrape only sees one worker unless
``PROMETHEUS_MULTIPROC_DIR`` is set — in that mode prometheus_client
aggregates across processes via files in that directory (it must exist
and be writable before workers start).
"""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from src.config.env import env_optional_str


# Request latency by route template. Buckets skew low because most
# endpoints answer in tens of milliseconds; the tail buckets catch
# batch/ingest calls.
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    'http_request_duration_seconds',
    'HTTP request latency by method, route template, and status code.',
    labelnames=('method', 'route', 'status'),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)


# Which picture a camera RAW was decoded from (plan 08 section 4.7): ``source="preview"`` with reason ``served``
# (the JPEG inside it), or ``source="full"`` with the reason the RAW itself went to the engine
# (``preview_small``, ``no_embedded_jpeg``, ``not_a_jpeg``, ``preview_aspect``, ``preview_unreadable``,
# ``cut_too_large``). Closed label sets: a handful of values each.
OP_RAW_DECODE_SOURCE_TOTAL = Counter(
    'op_raw_decode_source_total',
    'Camera RAW decodes by the picture they came from: the JPEG inside the RAW (source preview, reason served) '
    'or the RAW itself decoded in full (source full, reason: preview_small, no_embedded_jpeg, not_a_jpeg, '
    'preview_aspect, preview_unreadable, cut_too_large).',
    labelnames=('source', 'reason'),
)


# Free fraction (0-1) of each volume the API watches; the alert on a filling disk reads it.
# Every process measures the same filesystem, so any one's latest value is the value.
DISK_FREE_RATIO = Gauge(
    'op_disk_free_ratio',
    'Free fraction of a volume (data).',
    labelnames=('volume',),
    multiprocess_mode='livemostrecent',
)


# The finish time of each backup target's newest restore point (Unix seconds); the monitoring profile alerts on a
# value that stops moving. Set by the beat tick (``services/backup/schedule.py``) in whichever child runs it.
BACKUP_LAST_SUCCESS = Gauge(
    'op_backup_last_success_timestamp',
    'Unix time the newest restore point of a backup target finished.',
    labelnames=('target',),
    multiprocess_mode='livemostrecent',
)


# Models taken off the card so that another could load (``services/models/idle_unload.make_room``).
OP_MODEL_EVICTIONS_TOTAL = Counter(
    'op_model_evictions_total',
    'Models unloaded to make room for a load the card refused.',
    labelnames=('model',),
)


def render_metrics() -> tuple[bytes, str]:
    """Render the metrics exposition payload.

    Returns ``(body, content_type)``. Uses the multiprocess collector
    when ``PROMETHEUS_MULTIPROC_DIR`` is configured, otherwise the
    default per-process registry.
    """
    if env_optional_str('PROMETHEUS_MULTIPROC_DIR'):
        from prometheus_client import multiprocess

        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return generate_latest(registry), CONTENT_TYPE_LATEST
    return generate_latest(), CONTENT_TYPE_LATEST
