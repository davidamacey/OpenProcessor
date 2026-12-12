#!/usr/bin/env python3
"""Render ``contracts/json/precision_accuracy.json``: how much accuracy a served precision loses.

The measured evidence behind the accuracy warning (plan: ``docs/design/v080_rust/``; the OCR measurement is
``docs/benchmarks/precision_accuracy/ocr_2026-12/``). Each entry compares one network at one served precision
with the same executor's FP32 on a pinned public set, under one metric. The frame engine
(``engine/crates/frame_engine/src/models/accuracy.rs``) reads the file and shows the entry of what it placed;
below 99 % of the FP32 score (MLPerf Inference's accuracy rule) the page shows a warning.

The file is rendered from the score files of the measurement (``score-*`` of ``scripts/bench/ocr_precision_accuracy.py``
with the per-item lists removed) and the pins in ``measurement.json``; it is never edited by hand. ``--check`` fails
when the committed file differs from a fresh render.

A new card class or new weights gets its rows from one more measurement folder, added to :data:`MEASUREMENTS`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Final


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'precision_accuracy.json'
BENCH = ROOT / 'docs' / 'benchmarks' / 'precision_accuracy'
MEASUREMENTS: Final = ('ocr_2026-12',)

SCHEMA_VERSION: Final = 1
#: MLPerf Inference: a reduced precision keeps at least 99 % of the FP32 reference score.
BAR: Final = 0.99
#: The executors a measurement covers, as the engine's gauge names them, and the prefix of their score files.
EXECUTORS: Final = (('rust', 'rust'), ('tensorrt', 'trt'))
#: The served precisions an entry is made for (FP32 is the reference).
SERVED: Final = 'fp16'

#: The metric names: a bounded set (they are a Prometheus label value). ``higher_is_better`` false means an
#: error rate, whose ratio is the FP32 error over the served error (the stricter reading of 99 %).
METRICS: Final[dict[str, dict[str, Any]]] = {
    'det_line_hmean': {'network': 'ocr_det', 'higher_is_better': True},
    'det_word_hmean': {'network': 'ocr_det', 'higher_is_better': True},
    'rec_word_accuracy': {'network': 'ocr_rec', 'higher_is_better': True},
    'rec_cer': {'network': 'ocr_rec', 'higher_is_better': False},
}


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'{path}: not a JSON object')
    return value


def _value(scores: Path, prefix: str, precision: str, metric: str) -> float:
    """The score of ``metric`` of the arm ``prefix`` at ``precision`` (the detector with an FP32 recogniser)."""
    if metric.startswith('det_'):
        doc = _load(scores / f'photos_{prefix}_{precision}_fp32.json')
        key = 'det_line' if metric == 'det_line_hmean' else 'det_word'
        return float(doc[key]['hmean'])
    doc = _load(scores / f'crops_{prefix}_{precision}.json')
    return float(doc['all']['word_acc' if metric == 'rec_word_accuracy' else 'cer'])


def ratio_of(metric: str, fp32: float, served: float) -> float:
    return served / fp32 if METRICS[metric]['higher_is_better'] else fp32 / served


def delta_points_of(metric: str, fp32: float, served: float) -> float:
    """Served minus FP32 in points, signed so that a negative number is a loss for every metric."""
    return (
        (served - fp32) * 100.0 if METRICS[metric]['higher_is_better'] else (fp32 - served) * 100.0
    )


def entries_of(folder: Path) -> list[dict[str, Any]]:
    pins = _load(folder / 'measurement.json')
    out: list[dict[str, Any]] = []
    for metric, spec in METRICS.items():
        net = pins['networks'][spec['network']]
        for executor, prefix in EXECUTORS:
            fp32 = _value(folder / 'scores', prefix, 'fp32', metric)
            served = _value(folder / 'scores', prefix, SERVED, metric)
            out.append(
                {
                    'network': spec['network'],
                    'model': net['model'],
                    'weights_sha256': net['weights_sha256'],
                    'executor': executor,
                    'precision': SERVED,
                    'card_class': pins['card_class'],
                    'card': pins['card'],
                    'metric': metric,
                    'fp32_value': fp32,
                    'served_value': served,
                    'ratio': ratio_of(metric, fp32, served),
                    'delta_points': delta_points_of(metric, fp32, served),
                    'dataset': net['dataset'],
                    'tool_commit': pins['tool_commit'],
                    'measured_on': pins['measured_on'],
                }
            )
    return out


def render(measurements: tuple[str, ...] | None = None, base: Path = BENCH) -> str:
    entries: list[dict[str, Any]] = []
    for name in measurements or MEASUREMENTS:
        entries += entries_of(base / name)
    doc = {'schema': SCHEMA_VERSION, 'bar': BAR, 'entries': entries}
    return json.dumps(doc, indent=2) + '\n'


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _case_file import run

    code: int = run(
        argv,
        doc=__doc__,
        script='scripts/codegen/precision_accuracy_contract.py',
        out=OUT,
        render=render,
    )
    return code


if __name__ == '__main__':
    sys.exit(main())
