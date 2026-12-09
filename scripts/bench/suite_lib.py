"""Pure logic for the baseline suite: run statistics, engine model-statistics deltas,
GPU attribution.

No network, no subprocess, no filesystem: every number the suite reports goes
through a function here that a unit test pins down.
"""

from __future__ import annotations

import re
import statistics
from typing import Any


SCHEMA = 2


def summarize(values: list[float]) -> dict[str, float | int]:
    """n, median, mean, min, max and spread (max - min as percent of the median)."""
    if not values:
        return {'n': 0}
    median = statistics.median(values)
    return {
        'n': len(values),
        'median': median,
        'mean': statistics.fmean(values),
        'min': min(values),
        'max': max(values),
        'spread_pct': (max(values) - min(values)) / median * 100.0 if median else 0.0,
    }


def summarize_runs(runs: list[dict[str, float]]) -> dict[str, dict[str, float | int]]:
    """Per-key :func:`summarize` over a list of flat ``{metric: number}`` dicts."""
    keys = sorted({k for run in runs for k in run})
    return {k: summarize([run[k] for run in runs if k in run]) for k in keys}


ENGINE_SERIES = re.compile(
    r'op_frame_engine_model_(queue_seconds|compute_seconds|inference_count|exec_count)_total'
    r'\{[^}]*?model=([^,}]+)'
)


def parse_engine_stats(series: dict[str, float]) -> dict[str, dict[str, float]]:
    """The engine's ``op_frame_engine_model_*`` counters -> ``{model: counters}``.

    ``series`` is a scrape of the engine's metrics port (``parse_prometheus``): calls answered,
    batches run, seconds calls waited in the batcher and seconds the model ran batches.
    """
    out: dict[str, dict[str, float]] = {}
    for key, value in series.items():
        if m := ENGINE_SERIES.match(key):
            out.setdefault(m.group(2), {})[m.group(1)] = value
    return out


def engine_stats_delta(
    before: dict[str, dict[str, float]], after: dict[str, dict[str, float]]
) -> dict[str, dict[str, Any]]:
    """Per-model change over a run; models that did no work are dropped.

    ``queue_ms_per_request`` is the time a call waited for the batcher; ``exec_infer_ms`` is
    the model's run time per batch.
    """
    out: dict[str, dict[str, Any]] = {}
    for model, a in after.items():
        b = before.get(model, {})
        inferences = a.get('inference_count', 0.0) - b.get('inference_count', 0.0)
        if inferences <= 0:
            continue
        executions = a.get('exec_count', 0.0) - b.get('exec_count', 0.0)
        queue_s = a.get('queue_seconds', 0.0) - b.get('queue_seconds', 0.0)
        compute_s = a.get('compute_seconds', 0.0) - b.get('compute_seconds', 0.0)
        out[model] = {
            'inferences': inferences,
            'executions': executions,
            'mean_batch': inferences / executions if executions else 0.0,
            'queue_ms_per_request': queue_s * 1000.0 / inferences,
            'exec_infer_ms': compute_s * 1000.0 / executions if executions else 0.0,
        }
    return out


def foreign_gpu_summary(samples: list[dict[int, float]], own_pids: set[int]) -> dict[str, float]:
    """Utilization attributed to processes outside the stack, from pmon samples.

    Each sample maps pid -> sm percent (``-`` already dropped). Returns mean and
    peak of the foreign sum and of the own sum, and the share of samples in which
    any foreign process showed more than 0 percent.
    """
    if not samples:
        return {}
    foreign = [sum(v for pid, v in s.items() if pid not in own_pids) for s in samples]
    own = [sum(v for pid, v in s.items() if pid in own_pids) for s in samples]
    return {
        'samples': len(samples),
        'foreign_sm_mean_pct': statistics.fmean(foreign),
        'foreign_sm_peak_pct': max(foreign),
        'foreign_active_share': sum(1 for f in foreign if f > 0) / len(foreign),
        'own_sm_mean_pct': statistics.fmean(own),
        'own_sm_peak_pct': max(own),
    }


def parse_pmon(text: str, gpu: str = '0') -> dict[int, float]:
    """``nvidia-smi pmon -s u -c 1`` -> ``{pid: sm %}`` for compute processes on ``gpu``."""
    out: dict[int, float] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0].startswith('#') or len(parts) < 5:
            continue
        if parts[0] != gpu or parts[2] != 'C' or parts[3] == '-':
            continue
        out[int(parts[1])] = float(parts[3])
    return out
