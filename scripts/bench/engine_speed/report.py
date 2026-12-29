"""Read the rows and ``/metrics`` snapshots of an engine speed pass.

    report.py rows ROWS.jsonl                         a text table of one pass
    report.py markdown ROWS.jsonl [ROW_NAME ...]      the tables of the baseline document
    report.py models BEFORE AFTER                     per-model and per-stage figures of one row
    report.py threads ROWS.jsonl ROW_NAME [--top N]   the busiest threads of one row
    report.py compare A.jsonl B.jsonl                 photos per second and p50 of B against A
    report.py compare -a A1 A2 ... -b B1 B2 ...       medians of repeated legs, with a verdict

A ``ROW_NAME`` is the file stem of a row's files beside the rows, for example
``coco_0.3mp_library_full_32``. ``rows`` and ``markdown`` add the card's mean power and the engine's
CPU waiting share when the pass has those side files.

``compare`` also says, per row, whether the two sides gave the same answers, from the answers files
of the load client: for the photos both sides saw, whether a ``discrete`` digest differs that does
not also differ between the A legs.

``compare`` reads the row files of ``video_rows.sh`` too, one figure a line: video hours per wall
hour, frames decoded per second and the streams served. A video row that a leg does not have is a
failed run: it is named and the exit code is 1.

A figure is ``faster`` or ``slower`` only if the medians differ by more than twice the spread of the
A legs; A legs that spread by more than 3 % give ``no verdict``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.engine_speed import thread_time


Row = dict[str, Any]
PREFIX = 'op_frame_engine_'
#: A legs that differ among themselves by more than this give no verdict.
SPREAD_LIMIT = 0.03


def read_rows(path: Path) -> list[Row]:
    """The rows of one JSONL row file."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def split_label(row: Row) -> tuple[str, str, str]:
    """``(set, plan, in flight)``; a fourth label part (the two-engine rows) stays with the plan."""
    parts = str(row.get('label', '')).split('|')
    photo_set, plan, in_flight, *rest = [*parts, '', '']
    if rest and rest[0]:
        plan = f'{plan} ({rest[0]})'
    return photo_set, plan, in_flight


def window(row: Row, part: str) -> Row:
    """The measured window of the ``cpu`` or ``gpu`` evidence, empty when the row has none."""
    return (row.get(part) or {}).get('window') or {}


def cell(value: object, width: int) -> str:
    if isinstance(value, int | float):
        return f'{value:{width}.1f}'
    return f'{"-":>{width}}'


def mean_power(card: Path, row: Row) -> float | None:
    """Mean card power of the samples inside the row's measured window."""
    start, end = row.get('window_start_unix_ms'), row.get('window_end_unix_ms')
    if start is None or end is None or not card.is_file():
        return None
    draws = []
    for line in card.read_text().splitlines():
        stamp, _, rest = line.partition(',')
        try:
            seconds, watts = float(stamp), float(rest.partition(',')[0])
        except ValueError:  # "[N/A]", or a line cut off when the sampler was stopped
            continue
        if start <= 1000 * seconds <= end:
            draws.append(watts)
    return statistics.fmean(draws) if draws else None


@dataclass(frozen=True)
class Extra:
    """One optional column: its heading and a value per row."""

    title: str
    values: list[float | None]


def side_file(rows_path: Path, label: str, suffix: str) -> Path:
    """The file of one row beside its row file, named as photo_rows.sh names it."""
    return rows_path.with_suffix('.metrics') / f'{label.replace("|", "_")}.{suffix}'


def side_columns(rows_path: Path, rows: list[Row]) -> list[Extra]:
    """The columns that the side files of a pass can fill; none for a pass without them."""
    power: list[float | None] = []
    waiting: list[float | None] = []
    for row in rows:
        label = str(row.get('label', ''))
        power.append(mean_power(side_file(rows_path, label, 'card.csv'), row))
        threads = side_file(rows_path, label, 'threads.json')
        share = json.loads(threads.read_text())['cpu_wait_share'] if threads.is_file() else None
        waiting.append(None if share is None else 100 * share)
    columns = [Extra('power W', power), Extra('CPU wait %', waiting)]
    return [column for column in columns if any(value is not None for value in column.values)]


def rows_table(rows: list[Row], extras: list[Extra] | None = None) -> list[str]:
    """One text line per row."""
    extras = extras or []
    lines = [
        (
            f'{"set":14} {"plan":24} {"n":>3} {"photos/s":>9} {"p50 ms":>8} {"p99 ms":>8} '
            f'{"failed":>6} {"cpu ms/ph":>9} {"cores":>6} {"gpu %":>6} {"load":>6}'
        )
        + ''.join(f' {column.title:>10}' for column in extras)
    ]
    for index, row in enumerate(rows):
        photo_set, plan, in_flight = split_label(row)
        cpu = window(row, 'cpu')
        lines.append(
            f'{photo_set:14} {plan:24} {in_flight:>3} {cell(row.get("photos_per_s"), 9)} '
            f'{cell(row.get("p50_ms"), 8)} {cell(row.get("p99_ms"), 8)} {row.get("failed", 0):6} '
            f'{cell(cpu.get("cpu_ms_per_photo"), 9)} {cell(cpu.get("cores_busy"), 6)} '
            f'{cell(window(row, "gpu").get("busy_pct_mean"), 6)} '
            f'{cell((row.get("host") or {}).get("load1_start"), 6)}'
            + ''.join(f' {cell(column.values[index], 10)}' for column in extras)
        )
    return lines


def markdown_table(rows: list[Row], extras: list[Extra] | None = None) -> list[str]:
    """The photo table of the baseline document. A row with failed photos is refused."""
    extras = extras or []
    lines = [
        (
            '| Photos | Plan | In flight | Photos/s | p50 ms | p99 ms | CPU ms/photo | Cores busy |'
            ' GPU busy % | Host load |'
        )
        + ''.join(f' {column.title[0].upper()}{column.title[1:]} |' for column in extras),
        '|---|---|---|---|---|---|---|---|---|---|' + '---|' * len(extras),
    ]
    for index, row in enumerate(rows):
        if row['failed']:
            msg = f'{row["label"]}: {row["failed"]} photos failed, the row is not a result'
            raise ValueError(msg)
        photo_set, plan, in_flight = split_label(row)
        cpu = window(row, 'cpu')
        lines.append(
            f'| {photo_set} | `{plan}` | {in_flight} | {row["photos_per_s"]:.1f} |'
            f' {row["p50_ms"]:.0f} | {row["p99_ms"]:.0f} | {cpu.get("cpu_ms_per_photo", 0):.0f} |'
            f' {cpu.get("cores_busy", 0):.1f} | {window(row, "gpu").get("busy_pct_mean", 0):.0f} |'
            f' {row["host"]["load1_start"]:.0f} |'
            + ''.join(f' {cell(column.values[index], 0).strip()} |' for column in extras)
        )
    return lines


def read_metrics(path: Path) -> dict[str, float]:
    """The samples of a ``/metrics`` snapshot, keyed by name and labels."""
    samples: dict[str, float] = {}
    for line in path.read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        key, _, value = line.rpartition(' ')
        try:
            samples[key] = float(value)
        except ValueError:
            continue
    return samples


@dataclass(frozen=True)
class Interval:
    """What the counters gained between two snapshots."""

    delta: dict[str, float]

    @classmethod
    def between(cls, before: Path, after: Path) -> Interval:
        old = read_metrics(before)
        return cls({key: value - old.get(key, 0.0) for key, value in read_metrics(after).items()})

    @property
    def photos(self) -> float:
        total = sum(
            value
            for key, value in self.delta.items()
            if key.startswith(f'{PREFIX}plan_photos_total')
        )
        if total <= 0:
            msg = 'no photo was answered between the two snapshots'
            raise ValueError(msg)
        return total

    def of_model(self, name: str, model: str) -> float:
        return self.delta.get(f'{PREFIX}{name}{{model="{model}"}}', 0.0)

    def models(self) -> list[str]:
        """The models that ran a batch in the interval."""
        pattern = re.compile(r'model_exec_count_total\{model="([^"]+)"')
        names = {found.group(1) for key in self.delta if (found := pattern.search(key))}
        return sorted(name for name in names if self.of_model('model_exec_count_total', name))

    def stages(self, name: str) -> dict[str, float]:
        """A per-stage counter, keyed by stage."""
        pattern = re.compile(rf'^{PREFIX}{name}\{{stage="([^"]+)"\}}')
        return {
            found.group(1): value
            for key, value in self.delta.items()
            if (found := pattern.match(key))
        }


@dataclass(frozen=True)
class ModelFigures:
    """One model's figures over an interval."""

    name: str
    calls: float
    batches: float
    rows: float
    compute_s: float
    queue_s: float

    @classmethod
    def of(cls, interval: Interval, name: str) -> ModelFigures:
        return cls(
            name,
            calls=interval.of_model('model_inference_count_total', name),
            batches=interval.of_model('model_exec_count_total', name),
            rows=interval.of_model('model_batch_rows_sum', name),
            compute_s=interval.of_model('model_compute_seconds_total', name),
            queue_s=interval.of_model('model_queue_wait_seconds_sum', name),
        )


def markdown_models(interval: Interval, row_name: str) -> list[str]:
    """The per-model table and the stage line of one row, as the baseline document has them."""
    photos = interval.photos
    lines = [
        '',
        f'**`{row_name}`** ({photos:.0f} photos in the snapshot interval)',
        '',
        (
            '| Model | Rows per photo | Rows per batch | ms per batch | ms per row |'
            ' Queue ms per call |'
        ),
        '|---|---|---|---|---|---|',
    ]
    for name in interval.models():
        model = ModelFigures.of(interval, name)
        lines.append(
            f'| `{name}` | {model.rows / photos:.2f} | {model.rows / model.batches:.2f} |'
            f' {1000 * model.compute_s / model.batches:.1f} |'
            f' {1000 * model.compute_s / model.rows:.1f} |'
            f' {1000 * model.queue_s / max(model.calls, 1):.0f} |'
        )
    stages = sorted(interval.stages('stage_seconds_total').items(), key=lambda item: -item[1])
    top = [
        f'`{stage}` {1000 * seconds / photos:.0f}'
        for stage, seconds in stages[:6]
        if 1000 * seconds / photos >= 1
    ]
    lines += ['', 'Stage ms per photo (wall time inside the stage, waits included): ']
    lines[-1] += ', '.join(top) + '.'
    return lines


def models_text(interval: Interval) -> list[str]:
    """Per-model and per-stage figures of one row, with the overload and CPU counters."""
    photos = interval.photos
    lines = [
        f'photos answered ok: {photos:.0f}',
        (
            f'{"model":26} {"calls":>6} {"batches":>7} {"rows":>7} {"rows/b":>6} {"rows/ph":>7} '
            f'{"ms/batch":>8} {"ms/row":>7} {"compute ms/ph":>13} {"queue ms/call":>13}'
        ),
    ]
    for name in interval.models():
        model = ModelFigures.of(interval, name)
        lines.append(
            f'{name:26} {model.calls:6.0f} {model.batches:7.0f} {model.rows:7.0f} '
            f'{model.rows / model.batches:6.2f} {model.rows / photos:7.2f} '
            f'{1000 * model.compute_s / model.batches:8.1f} '
            f'{1000 * model.compute_s / max(model.rows, 1):7.2f} '
            f'{1000 * model.compute_s / photos:13.1f} '
            f'{1000 * model.queue_s / max(model.calls, 1):13.1f}'
        )
    lines.append(f'{"stage":22} {"ms/photo":>9} {"images":>7}')
    seen = interval.stages('stage_observations_total')
    stages = sorted(interval.stages('stage_seconds_total').items(), key=lambda item: -item[1])
    lines += [
        f'{stage:22} {1000 * seconds / photos:9.1f} {seen.get(stage, 0):7.0f}'
        for stage, seconds in stages[:12]
        if seconds > 0
    ]
    for key in (
        f'{PREFIX}overloads_total{{cause="budget"}}',
        f'{PREFIX}overloads_total{{cause="in_flight"}}',
        'process_cpu_seconds_total',
    ):
        if interval.delta.get(key):
            lines.append(f'{key} {round(interval.delta[key], 1)}')
    return lines


def spread(values: list[float]) -> float | None:
    """The largest relative difference between legs; unknown for fewer than two legs."""
    if len(values) < 2 or min(values) <= 0:
        return None
    return (max(values) - min(values)) / min(values)


def verdict(base: list[float], variant: list[float]) -> str:
    """Whether the variant's median differs from the base's by more than twice the base spread."""
    noise = spread(base)
    if noise is None or noise > SPREAD_LIMIT or len(variant) < 2:
        return 'no verdict'
    change = statistics.median(variant) / statistics.median(base) - 1
    if abs(change) <= 2 * noise:
        return 'within spread'
    return 'faster' if change > 0 else 'slower'


def compare_table(first: list[Row], second: list[Row]) -> list[str]:
    """Every label of both files: photos per second, the ratio B/A, p50 and failed photos."""
    others = {row['label']: row for row in second}
    mine = {row['label']: row for row in first}
    lines = [
        (
            f'{"row":44} {"A photos/s":>10} {"B photos/s":>10} {"B/A":>5} '
            f'{"A p50 ms":>8} {"B p50 ms":>8} {"failed A/B":>10}'
        )
    ]
    for label, a in mine.items():
        b = others.get(label)
        if b is None:
            continue
        ratio = b['photos_per_s'] / a['photos_per_s'] if a['photos_per_s'] else None
        ratio_text = f'{ratio:5.2f}' if ratio is not None else f'{"-":>5}'
        failed = f'{a["failed"]}/{b["failed"]}'
        lines.append(
            f'{label:44} {a["photos_per_s"]:10.1f} {b["photos_per_s"]:10.1f} {ratio_text} '
            f'{cell(a.get("p50_ms"), 8)} {cell(b.get("p50_ms"), 8)} {failed:>10}'
        )
    if len(lines) == 1:
        msg = 'the two files share no row label'
        raise ValueError(msg)
    return lines


def clean_values(rows: list[Row], key: str) -> list[float]:
    """``key`` of the legs that answered every photo; a leg with failed photos is not a result."""
    return [row[key] for row in rows if not row['failed'] and row.get(key) is not None]


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def by_label(legs: list[list[Row]]) -> dict[str, list[Row]]:
    """Each label's rows across the legs of one side."""
    found: dict[str, list[Row]] = {}
    for leg in legs:
        for row in leg:
            found.setdefault(row['label'], []).append(row)
    return found


def judged_table(first: list[list[Row]], second: list[list[Row]]) -> list[str]:
    """Medians over the legs of each side, the ratio B/A, the spread of A against A and a verdict."""
    theirs = by_label(second)
    lines = [
        (
            f'{"row":44} {"A photos/s":>10} {"B photos/s":>10} {"B/A":>5} {"A spread%":>9} '
            f'{"A p50 ms":>8} {"B p50 ms":>8} {"failed A/B":>10}  verdict'
        )
    ]
    for label, a in by_label(first).items():
        b = theirs.get(label)
        if b is None:
            continue
        rates_a, rates_b = clean_values(a, 'photos_per_s'), clean_values(b, 'photos_per_s')
        rate_a, rate_b = median_or_none(rates_a), median_or_none(rates_b)
        noise = spread(rates_a)
        ratio_text = f'{rate_b / rate_a:5.2f}' if rate_a and rate_b is not None else f'{"-":>5}'
        failed = f'{sum(row["failed"] for row in a)}/{sum(row["failed"] for row in b)}'
        lines.append(
            f'{label:44} {cell(rate_a, 10)} {cell(rate_b, 10)} {ratio_text} '
            f'{cell(None if noise is None else 100 * noise, 9)} '
            f'{cell(median_or_none(clean_values(a, "p50_ms")), 8)} '
            f'{cell(median_or_none(clean_values(b, "p50_ms")), 8)} {failed:>10}  '
            f'{verdict(rates_a, rates_b)}'
        )
    if len(lines) == 1:
        msg = 'the two sides share no row label'
        raise ValueError(msg)
    return lines


class MissingRowsError(ValueError):
    """A comparison with rows that a leg does not have; ``lines`` is the table of the others."""

    def __init__(self, labels: list[str], lines: list[str]) -> None:
        super().__init__(f'video rows missing from a leg: {", ".join(labels)}')
        self.lines = lines


def is_video(row: Row) -> bool:
    """Whether the row is one of ``video_rows.sh``."""
    return 'raw' in row and 'value' in row


#: The video figures that are judged; a higher value is better.
VIDEO_FIGURES = (
    ('hours/h', lambda row: row['value']),
    ('frames/s', lambda row: row['raw']['frames_decoded'] / row['raw']['wall_s']),
)


def video_refusal(sides: list[list[Row]], legs: list[int]) -> str | None:
    """Why a video row's figures cannot be judged, or ``None``."""
    if any(len(rows) < count for rows, count in zip(sides, legs, strict=True)):
        return 'no verdict: a leg has no row'
    if len({row['raw']['clips'] for rows in sides for row in rows}) > 1:
        return 'no verdict: the streams served differ'
    return None


def video_line(label: str, figure: str, sides: list[list[float]], refusal: str | None) -> str:
    rate_a, rate_b = (median_or_none(values) for values in sides)
    noise = spread(sides[0])
    ratio = f'{rate_b / rate_a:5.2f}' if rate_a and rate_b is not None else f'{"-":>5}'
    if refusal is None and len(sides[1]) > 1 and noise is not None and noise > SPREAD_LIMIT:
        refusal = f'no verdict: the A legs spread over {100 * SPREAD_LIMIT:.0f} %'
    return (
        f'{label:44} {figure:9} {cell(rate_a, 9)} {cell(rate_b, 9)} {ratio} '
        f'{cell(None if noise is None else 100 * noise, 9)}  {refusal or verdict(*sides)}'
    )


def video_compare(first: list[list[Row]], second: list[list[Row]]) -> list[str]:
    """Each video row of either side: its figures, medians over the legs, and their verdicts."""
    mine, theirs = by_label(first), by_label(second)
    legs = [len(first), len(second)]
    lines = [f'{"row":44} {"figure":9} {"A":>9} {"B":>9} {"B/A":>5} {"A spread%":>9}  verdict']
    missing = []
    for label in dict.fromkeys([*mine, *theirs]):
        sides = [mine.get(label, []), theirs.get(label, [])]
        short = [
            name for name, rows, count in zip('AB', sides, legs, strict=True) if len(rows) < count
        ]
        if short:
            missing.append(f'{label} ({", ".join(short)})')
        refusal = video_refusal(sides, legs)
        lines += [
            video_line(label, figure, [[value(row) for row in rows] for rows in sides], refusal)
            for figure, value in VIDEO_FIGURES
        ]
        served = [sorted({row['raw']['clips'] for row in rows}) for rows in sides]
        same = 'same' if served[0] == served[1] and len(served[0]) == 1 else 'differ'
        a, b = ('/'.join(map(str, clips)) or '-' for clips in served)
        lines.append(f'{label:44} {"streams":9} {a:>9} {b:>9} {"":5} {"":9}  {same}')
    lines.append('still latency: not recorded by the video client, so not judged')
    if legs == [1, 1]:
        lines.append('one run a side: no verdict')
    if missing:
        raise MissingRowsError(missing, lines)
    return lines


@dataclass(frozen=True)
class LegAnswers:
    """What one leg's row was answered with: the ``discrete`` digest of each photo, by list index."""

    photos: dict[int, str]
    unstable: set[int]
    list_sha: str | None


def answers_file(rows_path: Path, row: Row) -> Path:
    return side_file(rows_path, str(row.get('label', '')), 'answers.jsonl')


def leg_answers(rows_path: Path, row: Row) -> LegAnswers:
    """The answers of ``row``. A file that is not the row's own raises ``ValueError``."""
    path = answers_file(rows_path, row)
    if not path.is_file():
        msg = f'no answers file: {path}'
        raise ValueError(msg)
    lines = read_rows(path)
    if len(lines) != (row.get('answers') or {}).get('photos'):
        msg = f"{path} does not hold the row's photos"
        raise ValueError(msg)
    return LegAnswers(
        photos={line['index']: line['discrete'] for line in lines},
        unstable={line['index'] for line in lines if line['unstable']},
        list_sha=(row.get('list') or {}).get('sha256'),
    )


def digests_of(legs: list[LegAnswers]) -> dict[int, set[str]]:
    """Every digest each photo was answered with across the legs of one side."""
    found: dict[int, set[str]] = {}
    for leg in legs:
        for index, digest in leg.photos.items():
            found.setdefault(index, set()).add(digest)
    return found


def answers_verdict(a: list[LegAnswers], b: list[LegAnswers]) -> str:
    """Compare the photos both sides saw. A photo differs when its legs hold two digests or one of
    them was answered two ways (``unstable``); one that already does so among the A legs is noise.
    """
    if len({leg.list_sha for leg in (*a, *b)}) > 1:
        return 'no answers verdict: the legs ran different photo lists'
    first, second = digests_of(a), digests_of(b)
    shared = first.keys() & second.keys()
    if not shared:
        return 'no answers verdict: no photo was seen on both sides'
    unstable_a: set[int] = set().union(*(leg.unstable for leg in a))
    unstable_b: set[int] = set().union(*(leg.unstable for leg in b))
    different = {i for i in shared if len(first[i] | second[i]) > 1} | (
        shared & (unstable_a | unstable_b)
    )
    inside_a = {i for i in different if len(first[i]) > 1 or i in unstable_a}
    verdict_text = 'answers differ' if different - inside_a else 'same answers'
    return (
        f'shared {len(shared)}, different {len(different)}, different inside A {len(inside_a)}: '
        f'{verdict_text}'
    )


def answers_table(first: list[Path], second: list[Path]) -> list[str]:
    """One line per row both sides hold; nothing for passes that recorded no answers."""
    sides = [
        [(path, row) for path in paths for row in read_rows(path)] for paths in (first, second)
    ]
    if not any(
        'answers' in row or answers_file(path, row).is_file()
        for side in sides
        for path, row in side
    ):
        return []
    by_side: list[dict[str, list[tuple[Path, Row]]]] = [{}, {}]
    for found, side in zip(by_side, sides, strict=True):
        for path, row in side:
            found.setdefault(row['label'], []).append((path, row))
    lines = ['', 'answers (photos both sides saw, by their discrete digests)']
    for label, a in by_side[0].items():
        b = by_side[1].get(label)
        if b is None:
            continue
        try:
            result = answers_verdict(
                [leg_answers(*leg) for leg in a], [leg_answers(*leg) for leg in b]
            )
        except ValueError as exc:
            result = f'no answers verdict: {exc}'
        lines.append(f'{label:44} {result}')
    return lines


def compare_report(first: list[Path], second: list[Path]) -> list[str]:
    """One run a side prints the plain comparison; several legs are judged."""
    if not first or not second:
        msg = 'compare needs row files for both sides'
        raise ValueError(msg)
    legs = [[read_rows(p) for p in side] for side in (first, second)]
    kinds = {is_video(row) for side in legs for rows in side for row in rows}
    if len(kinds) > 1:
        msg = 'photo rows and video rows cannot be compared with each other'
        raise ValueError(msg)
    if True in kinds:
        return video_compare(*legs)
    if len(first) == 1 and len(second) == 1:
        table = compare_table(legs[0][0], legs[1][0])
        return [*table, *answers_table(first, second), 'one run a side: no verdict']
    return [*judged_table(*legs), *answers_table(first, second)]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('rows', help='a text table of one pass').add_argument('rows', type=Path)
    markdown = commands.add_parser('markdown', help='the tables of the baseline document')
    markdown.add_argument('rows', type=Path)
    markdown.add_argument('row_names', nargs='*', help='rows to show per-model figures of')
    models = commands.add_parser('models', help='figures from two /metrics snapshots')
    models.add_argument('before', type=Path)
    models.add_argument('after', type=Path)
    threads = commands.add_parser('threads', help='the busiest threads of one row')
    threads.add_argument('rows', type=Path)
    threads.add_argument('row_name')
    threads.add_argument('--top', type=int, default=15)
    compare = commands.add_parser('compare', help='photos per second of B against A')
    compare.add_argument('first', type=Path, nargs='?', metavar='A.jsonl')
    compare.add_argument('second', type=Path, nargs='?', metavar='B.jsonl')
    compare.add_argument('-a', dest='a_legs', type=Path, nargs='+', default=[], help='legs of A')
    compare.add_argument('-b', dest='b_legs', type=Path, nargs='+', default=[], help='legs of B')
    return parser.parse_args(argv)


def report(args: argparse.Namespace) -> list[str]:
    """The lines of the chosen subcommand."""
    if args.command == 'rows':
        rows = read_rows(args.rows)
        return rows_table(rows, side_columns(args.rows, rows))
    if args.command == 'threads':
        path = args.rows.with_suffix('.metrics') / f'{args.row_name}.threads.json'
        return thread_time.table(json.loads(path.read_text()), args.top)
    if args.command == 'models':
        return models_text(Interval.between(args.before, args.after))
    if args.command == 'compare':
        first = [args.first] if args.first else []
        second = [args.second] if args.second else []
        return compare_report(first + args.a_legs, second + args.b_legs)
    rows = read_rows(args.rows)
    lines = markdown_table(rows, side_columns(args.rows, rows))
    metrics = args.rows.with_suffix('.metrics')
    for name in args.row_names:
        interval = Interval.between(metrics / f'{name}.before', metrics / f'{name}.after')
        lines += markdown_models(interval, name)
    return lines


def main(argv: list[str] | None = None) -> int:
    try:
        lines = report(parse_args(argv))
    except MissingRowsError as exc:
        sys.stdout.write('\n'.join(exc.lines) + '\n')
        sys.stderr.write(f'report: {exc}\n')
        return 1
    except (OSError, ValueError) as exc:
        sys.stderr.write(f'report: {exc}\n')
        return 1
    sys.stdout.write('\n'.join(lines) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
