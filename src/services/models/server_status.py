"""What the frame engine reports about its models, for ``GET /curation/projects/{project}/models/status`` and
``GET /models/catalog``.

Each model's row and counters come from the engine's repository index and ``ModelStatistics`` of the
KServe v2 model repository and statistics extensions
(https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_statistics.md),
one call each, through :class:`src.clients.engine_control.EngineControl`. The statistics are the
engine's ``op_frame_engine_model_*`` series (``engine/crates/frame_engine/src/repository/statistics.rs``):
``inference_count``, ``execution_count`` and the ``compute_infer`` duration. The engine counts no failed
inferences, so ``inference_failed`` is 0.

The device memory the engine leases (``op_frame_engine_ledger_bytes`` by kind,
``op_frame_engine_model_device_bytes`` by model) is read from its metrics port with ``prometheus_client.parser``, and
with it the card the engine opened (``op_frame_engine_card_memory_bytes``). The engine names its own card because a card
number means nothing outside the container that counted it: NVML numbers the cards a process sees, compose gives each
container its own set, and NVIDIA says to look a card up by UUID or PCI id
(https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html, ``nvmlDeviceGetHandleByIndex``).

An engine that cannot answer is ``reachable=False`` and its models read ``unavailable``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

import httpx
from prometheus_client.parser import text_string_to_metric_families

from src.clients.engine_control import EngineControl, EngineControlError
from src.config.frame_engine import frame_engine_url
from src.core.logging import get_logger
from src.services.models.precision_accuracy import TIMEOUT_S, metrics_url, read_accuracy


logger = get_logger(__name__)

_MODEL_BYTES: Final = 'op_frame_engine_model_device_bytes'
_LEDGER_BYTES: Final = 'op_frame_engine_ledger_bytes'
_CARD_BYTES: Final = 'op_frame_engine_card_memory_bytes'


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


@dataclass(frozen=True)
class EngineCard:
    """The card the engine opened, as NVML describes it."""

    gpu_uuid: str
    name: str
    compute_capability: str
    memory_total_mib: int


@dataclass(frozen=True)
class EngineMemory:
    """Device bytes the engine leases now (all of it, and the weights of each loaded model) and its card."""

    leased_bytes: int
    model_bytes: dict[str, int]
    card: EngineCard | None = None
    """``None`` until the engine has opened its card."""


def parse_engine_memory(metrics_text: str) -> EngineMemory:
    leased = 0
    models: dict[str, int] = {}
    card: EngineCard | None = None
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name == _LEDGER_BYTES:
                leased += int(sample.value)
            elif sample.name == _MODEL_BYTES and sample.value > 0:
                models[sample.labels['model']] = int(sample.value)
            elif sample.name == _CARD_BYTES:
                card = EngineCard(
                    gpu_uuid=sample.labels['uuid'],
                    name=sample.labels['name'],
                    compute_capability=sample.labels['compute_capability'],
                    memory_total_mib=int(sample.value) // (1024 * 1024),
                )
    return EngineMemory(leased, models, card)


async def read_engine_memory() -> EngineMemory | None:
    """``None`` when the engine's metrics cannot be read; a caller then says the figures are not known."""
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            response = await client.get(metrics_url())
        response.raise_for_status()
        return parse_engine_memory(response.text)
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning('engine_memory_unreadable', error=str(exc))
        return None
