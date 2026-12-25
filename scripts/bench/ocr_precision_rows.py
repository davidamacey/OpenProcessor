#!/usr/bin/env python3
"""Turn one FP32 against FP16 run of the two text networks into evidence rows (``rows.json``).

Reads ``results/summary.json`` of ``ocr_precision_compare.py`` and the FP16 arm's metrics page before and after its
runs, and writes the accuracy rows (the sets with true text) and the text reading rows (all four sets) that
``scripts/codegen/precision_accuracy_contract.py`` takes. Put ``rows.json`` alone in a folder under
``docs/benchmarks/precision_accuracy/`` and name the folder in that script's ``MEASUREMENTS``.

    .venv/bin/python scripts/bench/ocr_precision_rows.py --summary RUN/results/summary.json \\
        --det-model models/paddleocr_det_trt_uint8 --rec-model models/paddleocr_rec_trt_uint8 \\
        --executor tensorrt --card 'NVIDIA RTX A6000' --card-class sm86 \\
        --metrics-before before.txt --metrics-after after.txt \\
        --dataset-file cocotext400=cocotext400.txt ... --tool-commit SHA --measured-on YYYY-MM-DD --out rows.json

Exit 1 when a row breaks a bar: the file is still written, as the record of the miss, and the contract script will
refuse it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from prometheus_client.parser import text_string_to_metric_families


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.ocr_precision_compare import ACCURACY_SCORES
from scripts.codegen import _precision_rows as rules


NON_FINITE = 'op_frame_engine_model_fp16_non_finite_total'
PLACED = 'op_frame_engine_model_accuracy_ratio'
#: The sets with true text, whose scores become accuracy rows.
TRUTH_SETS = ('cocotext400', 'textocr400')
#: The tables of ``summary.json`` one set's row is summed from.
TABLES = {rules.LARGE: ('large_text', 'large_no_text')}


def figure(doc: dict[str, Any], *path: str) -> Any:
    """The value at ``path`` of the results file, or a refusal that names the path."""
    value: Any = doc
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise SystemExit(f'the results file has no {".".join(path)}')
        value = value[key]
    return value


def samples(page: Path) -> list[Any]:
    families = text_string_to_metric_families(page.read_text(encoding='utf-8'))
    return [sample for family in families for sample in family.samples]


def non_finite(before: list[Any], after: list[Any], model: str) -> int:
    """How many images the model's FP16 pass failed as not finite between the two pages."""

    def read(page: list[Any]) -> float | None:
        found = [s.value for s in page if s.name == NON_FINITE and s.labels.get('model') == model]
        return found[0] if found else None

    end = read(after)
    if end is None:
        raise SystemExit(f'{NON_FINITE} of {model} is not on the metrics page')
    count = end - (read(before) or 0)
    if count < 0:
        raise SystemExit(f'{NON_FINITE} of {model} went back: the engine restarted during the run')
    return int(count)


def require_fp16(after: list[Any], model: str, executor: str) -> None:
    """The engine says it placed the model on ``executor`` at FP16: the arm was the FP16 one."""
    placed = {
        (s.labels.get('executor'), s.labels.get('precision'))
        for s in after
        if s.name == PLACED and s.labels.get('model') == model
    }
    if placed != {(executor, 'fp16')}:
        raise SystemExit(
            f'{model} is not shown on {executor} at fp16, the page shows {sorted(placed)}'
        )


def set_counts(doc: dict[str, Any], set_id: str) -> tuple[int, dict[str, int]]:
    """One set's photos and counts; a part of a table that is empty holds no matched figures."""
    photos = 0
    counts = dict.fromkeys(
        (
            'fp32_lines',
            'lines_found',
            'identical_lines',
            'sure_lines',
            'sure_identical_lines',
            'photos_without_fp32_lines',
            'false_lines',
        ),
        0,
    )
    for name in TABLES.get(set_id, (set_id,)):
        at = ('sets', name)
        photos += figure(doc, *at, 'photos')
        counts['photos_without_fp32_lines'] += figure(doc, *at, 'photos_fp32_none')
        counts['false_lines'] += figure(doc, *at, 'fp16_lines_where_fp32_none')
        if figure(doc, *at, 'all', 'fp32_lines'):
            counts['fp32_lines'] += figure(doc, *at, 'all', 'fp32_lines')
            counts['lines_found'] += figure(doc, *at, 'all', 'matched')
            counts['identical_lines'] += figure(doc, *at, 'all', 'equal_text')
        if figure(doc, *at, 'sure', 'fp32_lines'):
            counts['sure_lines'] += figure(doc, *at, 'sure', 'matched')
            counts['sure_identical_lines'] += figure(doc, *at, 'sure', 'equal_text')
    return photos, counts


def pinned(files: list[str]) -> dict[str, list[dict[str, str]]]:
    """``SET=PATH`` arguments as each set's pinned files."""
    found: dict[str, list[dict[str, str]]] = {s: [] for s in rules.SETS}
    for item in files:
        set_id, _, path = item.partition('=')
        if set_id not in found or not path:
            raise SystemExit(
                f'--dataset-file {item}: want SET=PATH with SET one of {", ".join(rules.SETS)}'
            )
        data = Path(path).read_bytes()
        found[set_id].append({'name': Path(path).name, 'sha256': hashlib.sha256(data).hexdigest()})
    if missing := [s for s, f in found.items() if not f]:
        raise SystemExit(f'no --dataset-file for {", ".join(missing)}')
    return found


def identity(args: argparse.Namespace, network: str, folder: Path) -> dict[str, str]:
    """The key parts of a network's rows; the weights' digest is the one the engine reads from ``model.json``."""
    manifest = json.loads((folder / 'model.json').read_text(encoding='utf-8'))
    return {
        'network': network,
        'model': folder.name,
        'weights_sha256': manifest['source']['sha256'],
        'executor': args.executor,
        'precision': 'fp16',
        'card_class': args.card_class,
        'card': args.card,
    }


def build(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    doc = json.loads(args.summary.read_text(encoding='utf-8'))
    if failed := [line for lines in figure(doc, 'failed').values() for line in lines]:
        raise SystemExit(f'{len(failed)} answers of the run failed, first {failed[0]}')
    before, after = samples(args.metrics_before), samples(args.metrics_after)
    files = pinned(args.dataset_file)
    measured = {'tool_commit': args.tool_commit, 'measured_on': args.measured_on}
    entries: list[dict[str, Any]] = []
    agreement: list[dict[str, Any]] = []
    for network, folder in (('ocr_det', args.det_model), ('ocr_rec', args.rec_model)):
        key = identity(args, network, folder)
        require_fp16(after, folder.name, args.executor)
        overflow = non_finite(before, after, folder.name)
        datasets = {}
        for set_id in rules.SETS:
            photos, counts = set_counts(doc, set_id)
            datasets[set_id] = {
                'name': set_id,
                'unit': 'photos',
                'items': photos,
                'files': files[set_id],
            }
            row: dict[str, Any] = key | counts | {'fp16_non_finite': overflow}
            row |= rules.shares_of(row) | rules.bars_of(set_id)
            agreement.append(row | {'dataset': datasets[set_id]} | measured)
        for set_id in TRUTH_SETS:
            for metric in ACCURACY_SCORES:
                if rules.METRICS[metric]['network'] != network:
                    continue
                fp32, served = (
                    figure(doc, 'accuracy', set_id, metric, arm) for arm in ('fp32', 'fp16')
                )
                entries.append(
                    key
                    | {
                        'metric': metric,
                        'fp32_value': fp32,
                        'served_value': served,
                        'ratio': rules.ratio_of(metric, fp32, served),
                        'delta_points': rules.delta_points_of(metric, fp32, served),
                        'dataset': datasets[set_id],
                    }
                    | measured
                )
    return {'entries': entries, 'agreement': agreement}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or '').split('\n', maxsplit=1)[0])
    ap.add_argument('--summary', type=Path, required=True)
    ap.add_argument('--det-model', type=Path, required=True, help='the model folder (model.json)')
    ap.add_argument('--rec-model', type=Path, required=True)
    ap.add_argument('--executor', choices=('rust', 'tensorrt'), required=True)
    ap.add_argument('--card', required=True, help='the card model the run used')
    ap.add_argument('--card-class', required=True, help='its compute class, such as sm86')
    ap.add_argument('--metrics-before', type=Path, required=True)
    ap.add_argument('--metrics-after', type=Path, required=True)
    ap.add_argument('--dataset-file', action='append', default=[], metavar='SET=PATH')
    ap.add_argument('--tool-commit', required=True)
    ap.add_argument('--measured-on', required=True)
    ap.add_argument('--out', type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    rows = build(args)
    args.out.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    problems = rules.document_problems(rows['entries'], rows['agreement'])
    for problem in problems:
        print(problem, file=sys.stderr)
    print(
        f'{args.out}: {len(rows["entries"])} accuracy rows, {len(rows["agreement"])} text reading rows'
    )
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
