"""What the frame engine says a model's served precision costs in accuracy, for ``GET .../models/status``.

The engine looks up the measurements of what each model was actually placed on
(``engine/crates/frame_engine/src/models/accuracy.rs``, evidence ``contracts/json/precision_accuracy.json``) and
serves them on its metrics port as ``op_frame_engine_model_accuracy_{ratio,delta_points,warning,info}``. The
engine decides the warning (below 99 % of the same executor's FP32 score, MLPerf Inference's rule); this module
only reads the series, with ``prometheus_client.parser``
(https://prometheus.github.io/client_python/parser/), and words them. A placement with no measurement is the
series with ``metric="none"`` and reads "not measured", which is neither a pass nor a warning.
"""

from __future__ import annotations

from typing import Any, Final

import httpx
from prometheus_client.parser import text_string_to_metric_families

from src.config.env import env_int
from src.config.frame_engine import frame_engine_url
from src.core.logging import get_logger


logger = get_logger(__name__)

TIMEOUT_S: Final = 3.0
NOT_MEASURED: Final = 'none'
_PREFIX: Final = 'op_frame_engine_model_accuracy_'
#: What each metric of the engine's bounded set is called on the page.
METRIC_WORDS: Final[dict[str, str]] = {
    'det_line_hmean': 'line hmean',
    'det_word_hmean': 'word hmean',
    'rec_word_accuracy': 'word accuracy',
    'rec_cer': 'character error rate',
    'e2e_line_hmean': 'end-to-end line hmean',
    'e2e_word_accuracy': 'end-to-end word accuracy',
}


def metrics_url() -> str:
    """The engine's metrics endpoint: the host of its gRPC address and ``OP_FRAME_ENGINE_METRICS_PORT``."""
    host = frame_engine_url().rsplit(':', 1)[0]
    port = env_int('OP_FRAME_ENGINE_METRICS_PORT', 8002, minimum=1, maximum=65535)
    return f'http://{host}:{port}/metrics'


def _row(series: dict[str, Any]) -> dict[str, Any]:
    precision = str(series['precision']).upper()
    if series['metric'] == NOT_MEASURED:
        return {
            'measured': False,
            'warning': False,
            'executor': series['executor'],
            'precision': series['precision'],
            'text': f'Accuracy at {precision} not measured on this card',
        }
    metric = METRIC_WORDS.get(series['metric'], series['metric'])
    delta = series['delta_points']
    text = (
        f'Accuracy warning: {precision} {delta:+.1f} pts {metric} vs FP32 on {series["dataset"]}'
        if series['warning']
        else f'{precision} keeps {series["ratio"] * 100:.1f}% of FP32 {metric} on {series["dataset"]}'
    )
    return {
        'measured': True,
        'warning': series['warning'],
        'executor': series['executor'],
        'precision': series['precision'],
        'metric': series['metric'],
        'dataset': series['dataset'],
        'ratio': series['ratio'],
        'delta_points': delta,
        'measured_on': series['measured_on'],
        'text': text,
    }


def parse_accuracy(metrics_text: str) -> dict[str, dict[str, Any]]:
    """Each loaded model's accuracy row from a metrics exposition: its worst measured metric (a warning wins, then the
    lowest ratio), or "not measured" when the engine says it has no measurement."""
    series: dict[tuple[str, ...], dict[str, Any]] = {}
    for family in text_string_to_metric_families(metrics_text):
        if not family.name.startswith(_PREFIX.removesuffix('_')):
            continue
        field = family.name.removeprefix(_PREFIX)
        for sample in family.samples:
            labels = sample.labels
            key = (labels['model'], labels['executor'], labels['precision'], labels['metric'])
            row = series.setdefault(
                key, dict(zip(('model', 'executor', 'precision', 'metric'), key, strict=True))
            )
            if field == 'info':
                row['dataset'] = labels['dataset']
                row['measured_on'] = labels['measured_on']
            else:
                row[field] = sample.value
    best: dict[str, dict[str, Any]] = {}
    for row in series.values():
        row['warning'] = bool(row.get('warning'))
        row.setdefault('dataset', '')
        row.setdefault('measured_on', '')
        row.setdefault('ratio', -1.0)
        row.setdefault('delta_points', 0.0)
        held = best.get(row['model'])
        if held is None or _worse(row, held):
            best[row['model']] = row
    return {model: _row(row) for model, row in best.items()}


def _worse(row: dict[str, Any], held: dict[str, Any]) -> bool:
    """Whether ``row`` is the one to show instead of ``held``: a measurement beats none, a warning beats a pass,
    then the lower ratio."""
    measured = bool(row['metric'] != NOT_MEASURED)
    held_measured = held['metric'] != NOT_MEASURED
    if measured != held_measured:
        return measured
    return bool((row['warning'], -row['ratio']) > (held['warning'], -held['ratio']))


async def read_accuracy(
    client: httpx.AsyncClient | None = None,
) -> dict[str, dict[str, Any]] | None:
    """The accuracy rows of the engine's loaded models, or ``None`` when its metrics cannot be read (the page then
    shows no accuracy line at all rather than a false "not measured")."""
    owned = client is None
    http = client or httpx.AsyncClient(timeout=TIMEOUT_S)
    try:
        response = await http.get(metrics_url())
        response.raise_for_status()
        return parse_accuracy(response.text)
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.warning('models_status_accuracy_unreadable', error=str(exc))
        return None
    finally:
        if owned:
            await http.aclose()
