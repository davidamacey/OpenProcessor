"""One ``/metrics`` HTTP server per Celery worker container.

The pool children write their metrics into ``PROMETHEUS_MULTIPROC_DIR`` and the worker's main
process serves the merged view, as the client's multiprocess guide describes
(https://prometheus.github.io/client_python/multiprocess/). ``worker_ready`` fires in the main
process once the pool is up. A bound port that is taken or an unset directory is logged and the
worker keeps running unscraped: metrics never stop a job.
"""

from __future__ import annotations

import logging
from functools import cache
from typing import Any

from celery.signals import worker_ready
from prometheus_client import CollectorRegistry, multiprocess, start_http_server

from src.config.env import env_optional_str, env_str


logger = logging.getLogger(__name__)

DEFAULT_PORT = '9808'


@cache
def _serve(port: int) -> None:
    """Start the metrics server of this process once per port; a failed start is not remembered, so the
    next call tries again (``functools.cache`` does not store an exception)."""
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    start_http_server(port, registry=registry)


def start_server() -> int | None:
    """Serve the merged multiprocess registry; returns the bound port or ``None``."""
    raw = env_str('OP_WORKER_METRICS_PORT', DEFAULT_PORT).strip()
    if raw in ('', '0', 'off'):
        return None
    if not env_optional_str('PROMETHEUS_MULTIPROC_DIR'):
        logger.warning('worker_metrics_disabled reason=no PROMETHEUS_MULTIPROC_DIR')
        return None
    try:
        port = int(raw)
        _serve(port)
    except (ValueError, OSError) as exc:
        logger.warning('worker_metrics_not_started port=%s error=%s', raw, exc)
        return None
    return port


def _on_worker_ready(**_: Any) -> None:
    start_server()


def install() -> None:
    worker_ready.connect(_on_worker_ready, weak=False)
