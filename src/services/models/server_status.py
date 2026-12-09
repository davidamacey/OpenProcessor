"""What each model server reports about its models, for ``GET /curation/projects/{project}/models/status``.

A model is held by one server (:func:`src.clients.model_server.server_for`): the frame engine when its
family is native, Triton otherwise. The status route reads each model's row from the server that holds
it, so a native model shows its engine state and counters and a Triton model shows Triton's, behind one
response schema (``src/schemas/curation/models_status.py``).

* Triton: the repository index (``POST /v2/repository/index``) and the ``nv_inference_*`` counters of
  its Prometheus endpoint.
* The engine: the repository index and ``ModelStatistics`` of the KServe v2 model repository and
  statistics extensions (https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_statistics.md),
  one call each, through :class:`src.clients.engine_control.EngineControl`. The statistics are the
  engine's ``op_frame_engine_model_*`` series (``engine/crates/frame_engine/src/repository/statistics.rs``):
  ``inference_count``, ``execution_count`` and the ``compute_infer`` duration. The engine counts no failed
  inferences, so ``inference_failed`` is 0 for its models.

A server that cannot answer is ``reachable=False`` and its models read ``unavailable``; the other server
is unaffected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Final

import httpx

from src.clients.engine_control import EngineControl, EngineControlError
from src.clients.model_server import ModelFamilyError, ModelServer, native_families, server_for
from src.config.frame_engine import frame_engine_url
from src.core.logging import get_logger


logger = get_logger(__name__)

PROBE_TIMEOUT_S: Final = 5.0

_TRITON_METRIC_KEYS: Final[dict[str, str]] = {
    'nv_inference_count': 'inference_count',
    'nv_inference_exec_count': 'exec_count',
    'nv_inference_request_duration_us': 'request_duration_us',
    'nv_inference_compute_infer_duration_us': 'compute_infer_us',
    'nv_inference_request_failure': 'inference_failed',
}

# Matches `nv_inference_count{model="foo",version="1"} 123.0` and similar.
_TRITON_METRIC_LINE_RE = re.compile(
    r'^(?P<key>nv_inference_\w+)\{(?P<labels>[^}]*)\}\s+(?P<value>\S+)$'
)


@dataclass(frozen=True)
class ServerProbe:
    """One server's answer: the index row and counters of each model it lists."""

    endpoint: str
    reachable: bool
    states: dict[str, dict[str, Any]] = field(default_factory=dict)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class ServerProbes:
    """Both servers' probes; :meth:`for_model` picks the one that holds a model."""

    triton: ServerProbe
    engine: ServerProbe | None

    def for_model(self, name: str) -> ServerProbe:
        if self.engine is None:
            return self.triton
        try:
            server = server_for(name)
        except ModelFamilyError:
            # a model whose model.json cannot be read is the engine's, reported not ready
            server = ModelServer.ENGINE
        return self.engine if server is ModelServer.ENGINE else self.triton


def parse_triton_metrics(text: str) -> dict[str, dict[str, float]]:
    """Parse Triton's Prometheus /metrics text into per-model counter sums."""
    out: dict[str, dict[str, float]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        m = _TRITON_METRIC_LINE_RE.match(line)
        if not m:
            continue
        out_key = _TRITON_METRIC_KEYS.get(m.group('key'))
        if out_key is None:
            continue
        labels = dict(re.findall(r'(\w+)="([^"]*)"', m.group('labels')))
        model = labels.get('model')
        if not model:
            continue
        try:
            out.setdefault(model, {})[out_key] = float(m.group('value'))
        except ValueError:
            continue
    return out


def engine_metrics(statistics: dict[str, Any]) -> dict[str, dict[str, float]]:
    """The per-model counters of a statistics extension answer, under the keys Triton's metrics use.

    ``compute_infer_us`` is the summed compute time in microseconds (the statistics carry nanoseconds,
    int64 as strings in the JSON form). A model's versions are summed.
    """
    out: dict[str, dict[str, float]] = {}
    for stats in statistics.get('model_stats') or ():
        name = str(stats.get('name') or '')
        if not name:
            continue
        infer = stats.get('inference_stats') or {}
        row = out.setdefault(
            name,
            {
                'inference_count': 0.0,
                'exec_count': 0.0,
                'compute_infer_us': 0.0,
                'inference_failed': 0.0,
            },
        )
        row['inference_count'] += _number(stats.get('inference_count'))
        row['exec_count'] += _number(stats.get('execution_count'))
        row['compute_infer_us'] += _number((infer.get('compute_infer') or {}).get('ns')) / 1000.0
        row['inference_failed'] += _number((infer.get('fail') or {}).get('count'))
    return out


def _number(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


async def probe_triton(http_url: str, metrics_url: str) -> ServerProbe:
    """Triton's repository index by model name and its per-model counters."""
    states: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, float]] = {}
    reachable = False
    async with httpx.AsyncClient(timeout=PROBE_TIMEOUT_S) as client:
        try:
            r = await client.post(f'{http_url}/v2/repository/index')
            if r.status_code == 200:
                reachable = True
                for entry in r.json():
                    states[entry['name']] = entry
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning('models_status_repo_index_failed', error=str(exc))
        try:
            r = await client.get(metrics_url)
            if r.status_code == 200:
                metrics = parse_triton_metrics(r.text)
        except httpx.HTTPError as exc:
            logger.warning('models_status_metrics_failed', error=str(exc))
    return ServerProbe(http_url, reachable, states, metrics)


async def probe_engine() -> ServerProbe:
    """The engine's repository index and statistics of every model it holds (one call each)."""
    control = EngineControl()
    endpoint = frame_engine_url()
    try:
        rows = await control.index()
        statistics = await control.statistics('')
    except EngineControlError as exc:
        logger.warning('models_status_engine_failed', error=str(exc))
        return ServerProbe(endpoint, False)
    return ServerProbe(
        endpoint, True, {row['name']: row for row in rows}, engine_metrics(statistics)
    )


async def probe_servers(triton_http_url: str, triton_metrics_url: str) -> ServerProbes:
    """Probe Triton, and the engine when a family is native (nothing is asked of it otherwise)."""
    triton = await probe_triton(triton_http_url, triton_metrics_url)
    engine = await probe_engine() if native_families() else None
    return ServerProbes(triton, engine)
