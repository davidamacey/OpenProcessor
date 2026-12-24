"""Read the rows and ``/metrics`` snapshots of an engine speed pass.

    report.py rows ROWS.jsonl                         a text table of one pass
    report.py markdown ROWS.jsonl [ROW_NAME ...]      the tables of the baseline document
    report.py models BEFORE AFTER                     per-model and per-stage figures of one row
    report.py compare A.jsonl B.jsonl                 photos per second and p50 of B against A

A ``ROW_NAME`` is the file stem of a snapshot pair beside the rows, for example
``coco_0.3mp_library_full_32``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


Row = dict[str, Any]
PREFIX = 'op_frame_engine_'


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


def rows_table(rows: list[Row]) -> list[str]:
    """One text line per row."""
    lines = [
        (
            f'{"set":14} {"plan":24} {"n":>3} {"photos/s":>9} {"p50 ms":>8} {"p99 ms":>8} '
            f'{"failed":>6} {"cpu ms/ph":>9} {"cores":>6} {"gpu %":>6} {"load":>6}'
        )
    ]
    for row in rows:
        photo_set, plan, in_flight = split_label(row)
        cpu = window(row, 'cpu')
        lines.append(
            f'{photo_set:14} {plan:24} {in_flight:>3} {cell(row.get("photos_per_s"), 9)} '
            f'{cell(row.get("p50_ms"), 8)} {cell(row.get("p99_ms"), 8)} {row.get("failed", 0):6} '
            f'{cell(cpu.get("cpu_ms_per_photo"), 9)} {cell(cpu.get("cores_busy"), 6)} '
            f'{cell(window(row, "gpu").get("busy_pct_mean"), 6)} '
            f'{cell((row.get("host") or {}).get("load1_start"), 6)}'
        )
    return lines


def markdown_table(rows: list[Row]) -> list[str]:
    """The photo table of the baseline document. A row with failed photos is refused."""
    lines = [
        (
            '| Photos | Plan | In flight | Photos/s | p50 ms | p99 ms | CPU ms/photo | Cores busy |'
            ' GPU busy % | Host load |'
        ),
        '|---|---|---|---|---|---|---|---|---|---|',
    ]
    for row in rows:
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
    compare = commands.add_parser('compare', help='photos per second of B against A')
    compare.add_argument('first', type=Path, metavar='A.jsonl')
    compare.add_argument('second', type=Path, metavar='B.jsonl')
    return parser.parse_args(argv)


def report(args: argparse.Namespace) -> list[str]:
    """The lines of the chosen subcommand."""
    if args.command == 'rows':
        return rows_table(read_rows(args.rows))
    if args.command == 'models':
        return models_text(Interval.between(args.before, args.after))
    if args.command == 'compare':
        return compare_table(read_rows(args.first), read_rows(args.second))
    lines = markdown_table(read_rows(args.rows))
    metrics = args.rows.with_suffix('.metrics')
    for name in args.row_names:
        interval = Interval.between(metrics / f'{name}.before', metrics / f'{name}.after')
        lines += markdown_models(interval, name)
    return lines


def main(argv: list[str] | None = None) -> int:
    try:
        lines = report(parse_args(argv))
    except (OSError, ValueError) as exc:
        sys.stderr.write(f'report: {exc}\n')
        return 1
    sys.stdout.write('\n'.join(lines) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
