"""The rows of the precision evidence: which two are the same row, and the bars a text reading row is held to.

``precision_accuracy_contract.py`` refuses a document that breaks them; ``scripts/bench/ocr_precision_rows.py`` makes
the rows. Standard library only and no sibling import, so both can load it.

The engine reads the rendered file with the same rules (``engine/crates/frame_engine/src/models/accuracy.rs``); the
cases of ``engine/crates/frame_engine/tests/golden/precision_evidence_cases.json`` hold the two readers together.

Two kinds of row. An accuracy row (``entries``) is one score against true text at FP32 and at the served precision.
A text reading row (``agreement``) says how far the served precision's lines agree with FP32's on one set of photos:
it measures agreement, not accuracy, and every floor it is held to is a field of the row.
"""

from __future__ import annotations

import math
import re
from typing import Any, Final


#: The shape of the evidence file. A file of another number is refused.
SCHEMA_VERSION: Final = 2

#: MLPerf Inference: a reduced precision keeps at least 99 % of the FP32 reference score.
BAR: Final = 0.99

#: The metric names of the accuracy rows: a bounded set (they are a Prometheus label value). ``higher_is_better``
#: false means an error rate, whose ratio is the FP32 error over the served error (the stricter reading of 99 %).
#: The first four are the model harness's; ``e2e_*`` are the reading scores through the product's path.
METRICS: Final[dict[str, dict[str, Any]]] = {
    'det_line_hmean': {'network': 'ocr_det', 'higher_is_better': True},
    'det_word_hmean': {'network': 'ocr_det', 'higher_is_better': True},
    'rec_word_accuracy': {'network': 'ocr_rec', 'higher_is_better': True},
    'rec_cer': {'network': 'ocr_rec', 'higher_is_better': False},
    'e2e_line_hmean': {'network': 'ocr_rec', 'higher_is_better': True},
    'e2e_word_accuracy': {'network': 'ocr_rec', 'higher_is_better': True},
}

NETWORKS: Final = frozenset(spec['network'] for spec in METRICS.values())

#: The sets of one text reading measurement. A row set holds all of them; only the large photos carry the floors on
#: identical text, because they have no true text to be judged against.
SETS: Final = ('cocotext400', 'textocr400', 'coco200', 'large')
LARGE: Final = 'large'
#: The sets with true text, whose scores are the accuracy rows of a row set.
TRUTH_SETS: Final = ('cocotext400', 'textocr400')

#: Where an accuracy row was measured: the model alone in its harness, or the running engine. Only the second kind
#: can be part of a row set.
SOURCES: Final = ('model_harness', 'product_path')
#: The scores of each network that a row set holds, on each set with true text.
ROW_SET_METRICS: Final = {
    'ocr_det': ('det_line_hmean', 'det_word_hmean'),
    'ocr_rec': ('e2e_line_hmean', 'e2e_word_accuracy'),
}

#: FP32 lines also found at the served precision: on each set alone, and pooled over the sets.
LINES_FOUND_FLOOR: Final = 0.985
LINES_FOUND_POOLED_FLOOR: Final = 0.99
#: Found lines with identical text on the large photos: all lines, and lines both readings score 0.5 or more.
IDENTICAL_FLOOR: Final = 0.90
SURE_IDENTICAL_FLOOR: Final = 0.95
#: Lines per 100 photos on which FP32 finds none, pooled over the sets.
FALSE_LINES_CEILING: Final = 1.0
#: Images whose FP16 pass was not finite.
NON_FINITE_CEILING: Final = 0

_IDENTITY: Final = (
    'network',
    'model',
    'weights_sha256',
    'executor',
    'precision',
    'card_class',
    'card',
)
_PROVENANCE: Final = ('dataset', 'tool_commit', 'measured_on')
ENTRY_FIELDS: Final = (
    *_IDENTITY,
    'metric',
    'source',
    'fp32_value',
    'served_value',
    'ratio',
    'delta_points',
    *_PROVENANCE,
)
_COUNTS: Final = (
    'fp32_lines',
    'lines_found',
    'identical_lines',
    'sure_lines',
    'sure_identical_lines',
    'photos_without_fp32_lines',
    'false_lines',
    'fp16_non_finite',
)
AGREEMENT_FIELDS: Final = (
    *_IDENTITY,
    *_COUNTS,
    'lines_found_share',
    'lines_found_floor',
    'lines_found_pooled_floor',
    'identical_share',
    'identical_floor',
    'sure_identical_share',
    'sure_identical_floor',
    'false_lines_per_100',
    'false_lines_per_100_ceiling',
    'fp16_non_finite_ceiling',
    *_PROVENANCE,
)
#: What makes a row one row: the model's name is not part of it (the weights are), and a card class holds several
#: card models. An accuracy row adds its metric.
_KEY: Final = ('weights_sha256', 'executor', 'precision', 'card_class', 'card')
_SHA256: Final = re.compile(r'[0-9a-f]{64}')
_TOLERANCE: Final = 1e-9
_FILE_FIELDS: Final = ('schema', 'bar', 'entries', 'agreement')
#: The engine's counts are 32-bit.
_COUNT_MAX: Final = 2**32 - 1
_TEXT_FIELDS: Final = (*_IDENTITY, 'metric', 'source', 'tool_commit', 'measured_on')
_NUMBER_FIELDS: Final = (
    'fp32_value',
    'served_value',
    'ratio',
    'delta_points',
    'lines_found_floor',
    'lines_found_pooled_floor',
    'false_lines_per_100_ceiling',
)
_NUMBER_OR_NULL_FIELDS: Final = (
    'lines_found_share',
    'identical_share',
    'identical_floor',
    'sure_identical_share',
    'sure_identical_floor',
    'false_lines_per_100',
)
_COUNT_FIELDS: Final = (*_COUNTS, 'fp16_non_finite_ceiling')


def ratio_of(metric: str, fp32: float, served: float) -> float:
    return served / fp32 if METRICS[metric]['higher_is_better'] else fp32 / served


def delta_points_of(metric: str, fp32: float, served: float) -> float:
    """Served minus FP32 in points, signed so that a negative number is a loss for every metric."""
    return (
        (served - fp32) * 100.0 if METRICS[metric]['higher_is_better'] else (fp32 - served) * 100.0
    )


def shares_of(counts: dict[str, Any]) -> dict[str, float | None]:
    """The shares a text reading row states, from its counts; ``None`` where there is nothing to take a share of."""

    def share(part: str, whole: str, scale: float = 1.0) -> float | None:
        return scale * counts[part] / counts[whole] if counts[whole] else None

    return {
        'lines_found_share': share('lines_found', 'fp32_lines'),
        'identical_share': share('identical_lines', 'lines_found'),
        'sure_identical_share': share('sure_identical_lines', 'sure_lines'),
        'false_lines_per_100': share('false_lines', 'photos_without_fp32_lines', 100.0),
    }


def bars_of(set_id: str) -> dict[str, float | None]:
    """The floors and ceilings a text reading row of ``set_id`` carries."""
    large = set_id == LARGE
    return {
        'lines_found_floor': LINES_FOUND_FLOOR,
        'lines_found_pooled_floor': LINES_FOUND_POOLED_FLOOR,
        'identical_floor': IDENTICAL_FLOOR if large else None,
        'sure_identical_floor': SURE_IDENTICAL_FLOOR if large else None,
        'false_lines_per_100_ceiling': FALSE_LINES_CEILING,
        'fp16_non_finite_ceiling': NON_FINITE_CEILING,
    }


def _where(row: dict[str, Any], detail: str) -> str:
    return f'{row.get("executor")} {row.get("precision")} {row.get("network")} on {row.get("card")}, {detail}'


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_count(value: Any) -> bool:
    return type(value) is int and 0 <= value <= _COUNT_MAX


def _type_problems(row: dict[str, Any], where: str) -> list[str]:
    """Each field holds the kind of value the engine's reader takes."""
    problems = []
    for name, value in row.items():
        if name in _TEXT_FIELDS and not isinstance(value, str):
            problems.append(f'{where}: {name} is not text')
        elif name in _NUMBER_FIELDS and not _is_number(value):
            problems.append(f'{where}: {name} is not a number')
        elif name in _NUMBER_OR_NULL_FIELDS and not (value is None or _is_number(value)):
            problems.append(f'{where}: {name} is not a number or null')
        elif name in _COUNT_FIELDS and not _is_count(value):
            problems.append(f'{where}: {name} is not a count')
    return problems


def _keys_are(value: Any, keys: set[str]) -> bool:
    return isinstance(value, dict) and set(value) == keys


def _held(value: Any) -> str:
    return ', '.join(value) if isinstance(value, dict) else repr(value)


def _dataset_problems(dataset: Any, where: str) -> list[str]:
    """The set is named, counted and pinned by its files' digests, and holds nothing else."""
    if not _keys_are(dataset, {'name', 'unit', 'items', 'files'}):
        return [
            f'{where}: dataset does not hold exactly name, unit, items and files: {_held(dataset)}'
        ]
    files = dataset['files']
    if not isinstance(files, list) or not all(_keys_are(f, {'name', 'sha256'}) for f in files):
        held = '; '.join(map(_held, files)) if isinstance(files, list) else repr(files)
        return [f'{where}: dataset files do not each hold exactly name and sha256: {held}']
    texts = [dataset['name'], dataset['unit'], *(v for f in files for v in f.values())]
    if not all(isinstance(t, str) for t in texts):
        return [f'{where}: dataset holds a value that is not text']
    if not dataset['name'] or not _is_count(dataset['items']) or not dataset['items'] or not files:
        return [f'{where}: dataset is not pinned (name, items and files)']
    return []


def _shape_problems(row: dict[str, Any], fields: tuple[str, ...], where: str) -> list[str]:
    """Fields, types, identity and the pinned set: what both kinds of row must get right before a figure is read."""
    problems = [f'{where}: {f} is missing' for f in fields if f not in row]
    problems += [f'{where}: {f} is not a field of this row' for f in row if f not in fields]
    problems = problems or _type_problems(row, where) or _dataset_problems(row['dataset'], where)
    if problems:
        return problems
    digests = [f['sha256'] for f in row['dataset']['files']]
    if not all(_SHA256.fullmatch(d) for d in [row['weights_sha256'], *digests]):
        problems.append(f'{where}: a SHA-256 is not 64 lowercase hex digits')
    if row['network'] not in NETWORKS:
        problems.append(f'{where}: network {row["network"]!r} is not one that reads text')
    if row['executor'] not in ('rust', 'tensorrt'):
        problems.append(f'{where}: executor {row["executor"]!r} is not rust or tensorrt')
    if row['precision'] != 'fp16':
        problems.append(f'{where}: precision {row["precision"]!r} is not fp16')
    return problems


def _entry_problems(row: dict[str, Any]) -> list[str]:
    where = _where(row, f'metric {row.get("metric")}')
    problems = _shape_problems(row, ENTRY_FIELDS, where)
    if problems:
        return problems
    metric = row['metric']
    if metric not in METRICS or METRICS[metric]['network'] != row['network']:
        return [f'{where}: metric is not one of this network']
    if row['source'] not in SOURCES:
        return [f'{where}: source {row["source"]!r} is not one of {", ".join(SOURCES)}']
    scores = (row['fp32_value'], row['served_value'])
    if not all(score > 0 for score in scores):
        return [f'{where}: a score is not a positive number']
    if abs(ratio_of(metric, *scores) - row['ratio']) > _TOLERANCE:
        problems.append(f"{where}: ratio {row['ratio']} is not the scores'")
    if abs(delta_points_of(metric, *scores) - row['delta_points']) > _TOLERANCE * 100:
        problems.append(f"{where}: delta_points {row['delta_points']} is not the scores'")
    return problems


def _count_problems(row: dict[str, Any], where: str) -> list[str]:
    within = (
        ('lines_found', 'fp32_lines'),
        ('identical_lines', 'lines_found'),
        ('sure_lines', 'lines_found'),
        ('sure_identical_lines', 'sure_lines'),
    )
    return [f'{where}: {part} is above {whole}' for part, whole in within if row[part] > row[whole]]


def _same(stated: Any, expected: float | None) -> bool:
    if stated is None or expected is None:
        return stated is None and expected is None
    return bool(abs(stated - expected) <= _TOLERANCE)


def _bar_problems(row: dict[str, Any], where: str) -> list[str]:
    """The figures of one row against its own floors; the two pooled bars are the row set's."""
    large = row['dataset']['name'] == LARGE
    judged = ['lines_found_share']
    if large:
        judged += ['identical_share', 'sure_identical_share']
    problems = []
    for name in judged:
        floor = row[name.replace('_share', '_floor')]
        if row[name] is None:
            problems.append(f'{where}: {name} cannot be judged, there is no line to take it of')
        elif row[name] < floor:
            problems.append(
                f'{where}: {name} {row[name]:.4f} is below {name.replace("_share", "_floor")} {floor}'
            )
    if row['fp16_non_finite'] > row['fp16_non_finite_ceiling']:
        problems.append(
            f'{where}: fp16_non_finite {row["fp16_non_finite"]} is above '
            f'fp16_non_finite_ceiling {row["fp16_non_finite_ceiling"]}'
        )
    return problems


def _agreement_problems(row: dict[str, Any]) -> list[str]:
    dataset = row.get('dataset') or {}
    where = _where(row, f'set {dataset.get("name")}')
    problems = _shape_problems(row, AGREEMENT_FIELDS, where)
    if problems:
        return problems
    if dataset['name'] not in SETS:
        return [f'{where}: the set {dataset["name"]!r} is not one of {", ".join(SETS)}']
    problems = _count_problems(row, where)
    if problems:
        return problems
    for name, expected in bars_of(dataset['name']).items():
        if not _same(row[name], expected):
            problems.append(f'{where}: {name} {row[name]} is not the bar {expected}')
    for name, expected in shares_of(row).items():
        if not _same(row[name], expected):
            problems.append(f"{where}: {name} {row[name]} is not its counts' {expected}")
    return problems or _bar_problems(row, where)


def _row_set_problems(rows: list[dict[str, Any]]) -> list[str]:
    """What only the sets together show: that all are there, the pooled lines found and the pooled false lines."""
    where = _where(rows[0], 'all sets')
    present = {row['dataset']['name'] for row in rows}
    problems = [f'{where}: no row for the set {s}' for s in SETS if s not in present]
    if problems:
        return problems
    totals = {name: sum(row[name] for row in rows) for name in _COUNTS}
    pooled = shares_of(totals)
    found, false = pooled['lines_found_share'], pooled['false_lines_per_100']
    if found is None or found < LINES_FOUND_POOLED_FLOOR:
        problems.append(
            f'{where}: pooled lines found {found} is below lines_found_pooled_floor {LINES_FOUND_POOLED_FLOOR}'
        )
    if false is None:
        problems.append(
            f'{where}: false_lines_per_100 cannot be judged, FP32 finds a line on every photo'
        )
    elif false > FALSE_LINES_CEILING:
        problems.append(
            f'{where}: false_lines_per_100 {false:.2f} over the sets is above '
            f'false_lines_per_100_ceiling {FALSE_LINES_CEILING}'
        )
    return problems


def _repeats(rows: list[dict[str, Any]], with_metric: bool) -> list[str]:
    seen: set[tuple[str, ...]] = set()
    problems = []
    for row in rows:
        name = row['metric'] if with_metric else row['dataset']['name']
        key = (*(row[f] for f in _KEY), row['dataset']['name'], name)
        if key in seen:
            problems.append(f'{_where(row, str(name))}: is listed twice')
        seen.add(key)
    return problems


def document_problems(entries: list[dict[str, Any]], agreement: list[dict[str, Any]]) -> list[str]:
    """Every reason the rows may not enter the evidence file, one sentence each; empty when they may."""
    if not all(isinstance(row, dict) for row in [*entries, *agreement]):
        return ['a row is not an object']
    of_entries = [p for row in entries for p in _entry_problems(row)]
    of_agreement = [p for row in agreement for p in _agreement_problems(row)]
    if of_entries or of_agreement:
        return of_entries + of_agreement
    problems = _repeats(entries, with_metric=True) + _repeats(agreement, with_metric=False)
    if problems:
        return problems
    row_sets: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in agreement:
        row_sets.setdefault((row['network'], *(row[f] for f in _KEY)), []).append(row)
    return [p for rows in row_sets.values() for p in _row_set_problems(rows)]


def file_problems(doc: Any) -> list[str]:
    """Every reason a whole evidence document is refused, as the engine's reader refuses it."""
    if not isinstance(doc, dict):
        return ['the document is not an object']
    problems = [f'{f} is missing' for f in _FILE_FIELDS if f not in doc]
    problems += [f'{f} is not a field of the document' for f in doc if f not in _FILE_FIELDS]
    if problems:
        return problems
    if type(doc['schema']) is not int or doc['schema'] != SCHEMA_VERSION:
        return [f'schema {doc["schema"]} is not {SCHEMA_VERSION}']
    if not _is_number(doc['bar']) or doc['bar'] != BAR:
        return [f'bar {doc["bar"]} is not {BAR}']
    if not isinstance(doc['entries'], list) or not isinstance(doc['agreement'], list):
        return ['entries and agreement are lists']
    return document_problems(doc['entries'], doc['agreement'])


def passing_cases(
    entries: list[dict[str, Any]], agreement: list[dict[str, Any]], network: str, executor: str
) -> list[tuple[str, str]]:
    """The (weights, card class) pairs whose rows let ``auto`` serve ``network`` at FP16 on ``executor``: every
    accuracy row of the pair meets the bar, and one card holds a full row set (each score of the network from the
    running engine on each set with true text, beside its text reading rows). The rows are ones
    :func:`document_problems` accepts, so a text reading row has met its bars and comes with every set.
    """

    def of(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [r for r in rows if (r['network'], r['executor']) == (network, executor)]

    def case(row: dict[str, Any]) -> tuple[str, str]:
        return row['weights_sha256'], row['card_class']

    found = set()
    for row in of(agreement):
        rows = [e for e in of(entries) if case(e) == case(row)]
        if any(e['ratio'] < BAR for e in rows):
            continue
        measured = {
            (e['card'], e['metric'], e['dataset']['name'])
            for e in rows
            if e['source'] == 'product_path'
        }
        if all(
            (row['card'], metric, set_id) in measured
            for metric in ROW_SET_METRICS[network]
            for set_id in TRUTH_SETS
        ):
            found.add(case(row))
    return sorted(found)
