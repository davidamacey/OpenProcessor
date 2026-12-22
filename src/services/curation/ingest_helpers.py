"""Ingest helpers: the per-request concurrency bound.

Split out of :mod:`src.services.curation.ingest` so the service module holds the
orchestration only.
"""

from __future__ import annotations

from src.config.env import env_int


# Photos of a batch in flight in each per-photo step of the finish phase. The frame engine's own dynamic batching
# coalesces the actual GPU work; this cap just keeps the request
# pipeline from swamping the frame engine's queue. Override with
# OP_MAX_INGEST_CONCURRENCY (no rebuild required).
MAX_INGEST_CONCURRENCY = env_int('OP_MAX_INGEST_CONCURRENCY', 16)
