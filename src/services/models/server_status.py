"""What the frame engine reports about its models, for ``GET /curation/projects/{project}/models/status``.

Each model's row and counters come from the engine's repository index and ``ModelStatistics`` of the
KServe v2 model repository and statistics extensions
(https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_statistics.md),
one call each, through :class:`src.clients.engine_control.EngineControl`. The statistics are the
engine's ``op_frame_engine_model_*`` series (``engine/crates/frame_engine/src/repository/statistics.rs``):
``inference_count``, ``execution_count`` and the ``compute_infer`` duration. The engine counts no failed
inferences, so ``inference_failed`` is 0.

An engine that cannot answer is ``reachable=False`` and its models read ``unavailable``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.clients.engine_control import EngineControl, EngineControlError
from src.config.frame_engine import frame_engine_url
from src.core.logging import get_logger
from src.services.models.precision_accuracy import read_accuracy


logger = get_logger(__name__)


@dataclass(frozen=True)
class ServerProbe:
    """The engine's answer: the index row and counters of each model it lists."""

    endpoint: str
    reachable: bool
    states: dict[str, dict[str, Any]] = field(default_factory=dict)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    #: Each loaded model's accuracy row (``precision_accuracy.py``); ``None`` when the engine's metrics could not be read.
    accuracy: dict[str, dict[str, Any]] | None = None


def engine_metrics(statistics: dict[str, Any]) -> dict[str, dict[str, float]]:
    """The per-model counters of a statistics extension answer, under the keys the status page reads.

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
        endpoint,
        True,
        {row['name']: row for row in rows},
        engine_metrics(statistics),
        await read_accuracy(),
    )
