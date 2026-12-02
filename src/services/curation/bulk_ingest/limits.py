"""Bulk-ingest defaults and bounds, served to clients by ``GET /ingest/bulk/config``.

The defaults come from the measured request-bound regime of the ingest path
(``docs/PERFORMANCE.md``, probe 1: 8 images per batch with 16 in flight was the
best row, throughput flat from 8 in flight on), so a run keeps the GPU fed
without holding more decoded images than the process admission gate allows.
"""

from __future__ import annotations

from src.config.env import env_str
from src.domain.accepted_formats import extensions_of_kind, photo_extensions
from src.domain.raw_formats import RAW_SUFFIXES


DEFAULT_LOOPBACK_URL = 'http://api:8000'
# The Python app's own metrics endpoint (the front refuses /metrics on the public port).
DEFAULT_METRICS_URL = 'http://api-py:4613/metrics'

DEFAULT_BATCH_SIZE = 16
DEFAULT_CONCURRENCY = 16
MAX_BATCH_SIZE = 64
MAX_CONCURRENCY = 32
# Files one claim takes from the queue (``FOR UPDATE SKIP LOCKED``).
CLAIM_BATCH = 500
# Every list below is made from the table of accepted types (``examples/formats/accepted.tsv``).
DEFAULT_EXTENSIONS: tuple[str, ...] = photo_extensions()
# What a library's media pass lists (``scan_library_media``): never a photo, so the photo queue and
# the S3 listing, which read ``DEFAULT_EXTENSIONS`` and a source's own list, never see them.
VIDEO_EXTENSIONS: tuple[str, ...] = extensions_of_kind('video')
TRACK_EXTENSIONS: tuple[str, ...] = extensions_of_kind('track')
RAW_EXTENSIONS: tuple[str, ...] = RAW_SUFFIXES
MEMBER_EXTENSIONS: tuple[str, ...] = (*extensions_of_kind('member'), *RAW_EXTENSIONS)
LIBRARY_MEDIA_EXTENSIONS: tuple[str, ...] = (
    *VIDEO_EXTENSIONS,
    *TRACK_EXTENSIONS,
    *MEMBER_EXTENSIONS,
)
# A run whose detector or datastore is down fails every batch; stop after this many
# in a row instead of recording the whole source as failed.
MAX_CONSECUTIVE_FAILED_BATCHES = 5
PROGRESS_WRITE_INTERVAL_S = 1.0
# The run waits for files that failed transiently in slices this long, so a cancel is seen at once
# and a due-but-locked row cannot make it spin.
RETRY_WAIT_SLICE_S = 1.0
METRICS_SAMPLE_INTERVAL_S = 5.0
MAX_SENDER_CONNECTIONS = 64
# One batch of the largest size on a loaded host; the route answers when the whole batch is stored.
BATCH_REQUEST_TIMEOUT_S = 600.0
RATE_WINDOW_S = 30.0


def loopback_url() -> str:
    """Where a run sends its batches: the product's API, the front (``OP_API_LOOPBACK_URL``; the
    ``api`` service name on the compose network)."""
    return env_str('OP_API_LOOPBACK_URL') or DEFAULT_LOOPBACK_URL


def metrics_url() -> str:
    """Where a run reads the pipeline stage timers: the Python app's own ``/metrics`` inside the
    stack (``OP_API_METRICS_URL``), never the front's public port."""
    return env_str('OP_API_METRICS_URL') or DEFAULT_METRICS_URL
