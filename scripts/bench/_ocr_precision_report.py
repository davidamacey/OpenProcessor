"""The results table of the OCR precision study, from the ``score-*`` files of ``ocr_precision_accuracy.py``.

Files in the results folder: ``crops_<exec>_<prec>.json`` (``score-crops``) and
``photos_<exec>_<detprec>_<recprec>.json`` (``score-photos``), ``exec`` one of ``rust`` and ``trt``, ``prec`` one of
``fp32`` and ``fp16``. Every figure is shown with its share of the same executor's FP32 and of the ``rust`` FP32 (the exact
reference), and flagged against the MLPerf 99 % bar (``_ocr_precision_metrics.meets_bar``).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np

from scripts.bench import _ocr_precision_metrics as metrics


if TYPE_CHECKING:
    from pathlib import Path


EXECUTORS = ('rust', 'trt')
PRECISIONS = ('fp32', 'fp16')
DB_THRESH = 0.2


def _load(folder: Path, name: str) -> dict[str, Any] | None:
    path = folder / f'{name}.json'
    return json.loads(path.read_text()) if path.exists() else None


def _cell(value: float, own: float, exact: float, lower: bool = False) -> str:
    own_r, exact_r = metrics.ratio_to(own, value, lower), metrics.ratio_to(exact, value, lower)
    flag = 'ok' if metrics.meets_bar(own_r) else 'BELOW'
    return f'{value * 100:.2f} ({own_r * 100:.1f}% / {exact_r * 100:.1f}%, {flag})'


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(lines)


def recognition_table(folder: Path) -> str:
    cells = {(e, p): _load(folder, f'crops_{e}_{p}') for e in EXECUTORS for p in PRECISIONS}
    exact = cells[('rust', 'fp32')]
    rows = []
    for (e, p), c in cells.items():
        if c is None or exact is None:
            continue
        own = cells[(e, 'fp32')]
        if own is None:
            continue
        row = [f'{e} {p}']
        row.extend(
            _cell(c[key]['word_acc'], own[key]['word_acc'], exact[key]['word_acc'])
            for key in ('svt', 'ic13', 'all')
        )
        row.append(_cell(c['all']['cer'], own['all']['cer'], exact['all']['cer'], lower=True))
        flips = metrics.paired_bootstrap(own['all']['correct'], c['all']['correct'])
        row.append(
            f'{flips["diff"] * 100:+.2f} [{flips["low"] * 100:+.2f}, {flips["high"] * 100:+.2f}] '
            f'(-{flips["lost"]} +{flips["gained"]})'
        )
        rows.append(row)
    header = [
        'arm',
        'SVT word acc %',
        'IC13 word acc %',
        'all word acc %',
        'CER % (error ratio)',
        'diff vs own FP32, pts [95% CI] (lost, gained)',
    ]
    return _table(header, rows)


def detection_table(folder: Path) -> str:
    rows = []
    for level in ('word', 'line'):
        exact = _load(folder, 'photos_rust_fp32_fp32')
        for e in EXECUTORS:
            own = _load(folder, f'photos_{e}_fp32_fp32')
            for p in PRECISIONS:
                c = _load(folder, f'photos_{e}_{p}_{p}')
                if not (c and own and exact):
                    continue
                d, o, x = c[f'det_{level}'], own[f'det_{level}'], exact[f'det_{level}']
                rows.append(
                    [f'{level}', f'{e} {p}']
                    + [f'{d[k] * 100:.2f}' for k in ('precision', 'recall')]
                    + [_cell(d['hmean'], o['hmean'], x['hmean'])]
                )
    return _table(['GT level', 'arm', 'precision %', 'recall %', 'hmean % (own / rust-FP32)'], rows)


def e2e_table(folder: Path) -> str:
    exact = _load(folder, 'photos_rust_fp32_fp32')
    rows = []
    for e in EXECUTORS:
        own = _load(folder, f'photos_{e}_fp32_fp32')
        for dp in PRECISIONS:
            for rp in PRECISIONS:
                c = _load(folder, f'photos_{e}_{dp}_{rp}')
                if not (c and own and exact):
                    continue
                rows.append(
                    [
                        f'{e} det {dp} + rec {rp}',
                        _cell(
                            c['e2e_line']['hmean'],
                            own['e2e_line']['hmean'],
                            exact['e2e_line']['hmean'],
                        ),
                        _cell(c['e2e_word_acc'], own['e2e_word_acc'], exact['e2e_word_acc']),
                    ]
                )
    return _table(['arm', 'e2e line hmean %', 'e2e word accuracy %'], rows)


def mask_agreement(
    a: Path, b: Path, files: list[str], dims: dict[str, tuple[int, int, int]]
) -> dict[str, float]:
    """Max and mean absolute difference of two detector runs' maps and the IoU of their DB masks."""
    worst, total, count, ious = 0.0, 0.0, 0, []
    for name in files:
        h, w, n = dims[name]
        ma = np.fromfile(a / f'{name}.map.f32', np.float32).reshape(n, h, w)
        mb = np.fromfile(b / f'{name}.map.f32', np.float32).reshape(n, h, w)
        diff = np.abs(ma - mb)
        worst, total, count = (
            max(worst, float(diff.max())),
            total + float(diff.sum()),
            count + diff.size,
        )
        for x, y in zip(ma > DB_THRESH, mb > DB_THRESH, strict=True):
            union = np.logical_or(x, y).sum()
            ious.append(float(np.logical_and(x, y).sum() / union) if union else 1.0)
    return {
        'max_abs': worst,
        'mean_abs': total / max(count, 1),
        'mask_iou_mean': float(np.mean(ious)),
        'mask_iou_min': float(np.min(ious)),
    }
