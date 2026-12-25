#!/usr/bin/env python3
"""Render ``contracts/json/precision_accuracy.json``: how much accuracy a served precision loses.

The measured evidence behind the accuracy warning (plan: ``docs/design/v080_rust/``; the OCR measurement is
``docs/benchmarks/precision_accuracy/ocr_2026-12/``). Each entry compares one network at one served precision
with the same executor's FP32 on a pinned public set, under one metric. The frame engine
(``engine/crates/frame_engine/src/models/accuracy.rs``) reads the file and shows the entry of what it placed;
below 99 % of the FP32 score (MLPerf Inference's accuracy rule) the page shows a warning.

The file is rendered from committed measurement folders and never edited by hand. A folder holds either the score
files of the model harness (``score-*`` of ``scripts/bench/ocr_precision_accuracy.py`` with the per-item lists removed)
and the pins in ``measurement.json``, or a ``rows.json`` of the product-path measurement
(``scripts/bench/ocr_precision_rows.py``). ``--check`` fails when the committed file differs from a fresh render, and
when a row breaks the rules of ``_precision_rows.py``: one row per weights, executor, precision, card class, card,
set and metric, and every bar of a text reading row.

A new card or new weights gets its rows from one more measurement folder, added to :data:`MEASUREMENTS`.

The text reading rows are written under ``agreement`` only when there are some, so the file keeps the shape the
engine's reader (``accuracy.rs``) takes. That reader has to learn ``agreement``, the ``e2e_*`` metrics and the wider
key, and :data:`SCHEMA_VERSION` rises with it in both files, before the first such row is committed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Final

from _precision_rows import BAR, METRICS, delta_points_of, document_problems, ratio_of


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'precision_accuracy.json'
BENCH = ROOT / 'docs' / 'benchmarks' / 'precision_accuracy'
MEASUREMENTS: Final = ('ocr_2026-12',)

SCHEMA_VERSION: Final = 1
#: The executors the harness covers, as the engine's gauge names them, and the prefix of their score files.
EXECUTORS: Final = (('rust', 'rust'), ('tensorrt', 'trt'))
#: The served precisions an entry is made for (FP32 is the reference).
SERVED: Final = 'fp16'
#: The metrics the harness's score files hold.
HARNESS_METRICS: Final = ('det_line_hmean', 'det_word_hmean', 'rec_word_accuracy', 'rec_cer')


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


def entries_of(folder: Path) -> list[dict[str, Any]]:
    pins = _load(folder / 'measurement.json')
    out: list[dict[str, Any]] = []
    for metric in HARNESS_METRICS:
        spec = METRICS[metric]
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


def rows_of(folder: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One measurement folder's accuracy entries and text reading rows."""
    path = folder / 'rows.json'
    if not path.is_file():
        return entries_of(folder), []
    doc = _load(path)
    if set(doc) != {'entries', 'agreement'} or (folder / 'measurement.json').exists():
        raise ValueError(
            f'{folder}: rows.json holds entries and agreement, and is alone in its folder'
        )
    return doc['entries'], doc['agreement']


def render(measurements: tuple[str, ...] | None = None, base: Path | None = None) -> str:
    entries: list[dict[str, Any]] = []
    agreement: list[dict[str, Any]] = []
    for name in measurements or MEASUREMENTS:
        accuracy, reading = rows_of((base or BENCH) / name)
        entries += accuracy
        agreement += reading
    problems = document_problems(entries, agreement)
    if problems:
        raise ValueError('\n'.join(problems))
    doc: dict[str, Any] = {'schema': SCHEMA_VERSION, 'bar': BAR, 'entries': entries}
    if agreement:
        doc['agreement'] = agreement
    return json.dumps(doc, indent=2) + '\n'


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _case_file import run

    try:
        code: int = run(
            argv,
            doc=__doc__,
            script='scripts/codegen/precision_accuracy_contract.py',
            out=OUT,
            render=render,
        )
    except ValueError as refused:
        sys.stderr.write(f'{refused}\n')
        return 1
    return code


if __name__ == '__main__':
    sys.exit(main())
