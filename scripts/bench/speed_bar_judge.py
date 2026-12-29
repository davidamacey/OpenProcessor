#!/usr/bin/env python3
"""Judge what a speed tier measured against the tracked bar file, ``scripts/bench/speed_bars.toml``.

A bar is our own absolute time, measured on a quiet host, of one cell (a preset, or a count of video streams) on one
card with one executor. A measured cell is red below 90 % of its bar. A cell with no bar, or with no measurement, is
not green either, and is named: a speed tier that compares with nothing has proved nothing.

Exit 0: every cell is at its bar. 1: a cell is below. 4: none is below, but a cell has no bar or no measurement.
The image rows are those of ``op_cmp.py run`` (``runs/rows.jsonl``, this step's runs picked by the stamp of their
run tags); the video rows are those of ``video_hold.py`` (``video_summary_*.json``).
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any


BARS = Path(__file__).with_name('speed_bars.toml')
FLOOR = 0.9
GREEN, RED, NOT_PROVEN = 0, 1, 4
# table of the bar file -> (the key that names the cell, the key of the rate, the unit printed)
TABLES = {
    'image': ('preset', 'photos_per_s', 'photos/s'),
    'video': ('streams', 'video_hours_per_hour', 'video hours per hour'),
}


@dataclass(frozen=True)
class Measured:
    cell: str
    executor: str
    card: str = ''
    rate: float | None = None
    load: float | None = None


def load_bars(path: Path, kind: str) -> dict[tuple[str, str, str], float]:
    """``(cell, card, executor) -> rate`` of the table ``kind``; a second row for one key is refused."""
    cell_key, rate_key, _ = TABLES[kind]
    bars: dict[tuple[str, str, str], float] = {}
    for row in tomllib.loads(path.read_text(encoding='utf-8')).get(kind, []):
        key = (str(row[cell_key]), str(row['card']), str(row['executor']))
        if key in bars:
            raise ValueError(f'{path}: two {kind} bars for {key}')
        bars[key] = float(row[rate_key])
    return bars


def image_rows(rows: Path, stamp: str, cells: list[tuple[str, str]]) -> list[Measured]:
    """One per ``(executor, preset)``: the median of the complete runs of this stamp."""
    records = []
    if rows.is_file():
        records = [
            json.loads(line) for line in rows.read_text(encoding='utf-8').splitlines() if line
        ]
    found = []
    for executor, preset in cells:
        runs = [
            r
            for r in records
            if r.get('label') == f'speed-{executor}-{preset}'
            and str(r.get('run_tag', '')).endswith(f'-{stamp}')
            and r.get('status') == 'complete'
            and r.get('photos_per_s_full') is not None
        ]
        if not runs:
            found.append(Measured(preset, executor))
            continue
        gate = runs[-1].get('gate_before', {})
        found.append(
            Measured(
                preset,
                executor,
                card=str(gate.get('gpu', {}).get('name', '')),
                rate=float(median(r['photos_per_s_full'] for r in runs)),
                load=max((r.get('gate_before', {}).get('load1', 0.0) for r in runs), default=None),
            )
        )
    return found


def video_rows(out_dir: Path, card: str, executor: str, streams: list[int]) -> list[Measured]:
    """One per stream count: the median of its valid passes; a void row was not measured."""
    rows: dict[str, Any] = {}
    for summary in sorted(out_dir.glob('video_summary_*.json')):
        rows.update(json.loads(summary.read_text(encoding='utf-8'))['rows'])
    found = []
    for n in streams:
        stack = rows.get(f'video-{n}', {}).get('stacks', {}).get('C', {})
        rate = None if stack.get('void') else stack.get('median')
        found.append(
            Measured(str(n), executor, card=card, rate=None if rate is None else float(rate))
        )
    return found


def judge(kind: str, measured: list[Measured], bars: dict[tuple[str, str, str], float]) -> int:
    """Print one line per cell; the worst of the cells is the exit code."""
    unit = TABLES[kind][2]
    red = unproven = False
    for m in measured:
        name = f'speed-bar {kind} {m.cell}, {m.executor}'
        if m.rate is None:
            unproven = True
            print(f'{name}: NOT GREEN, no measurement')
            continue
        load = '' if m.load is None else f', load {m.load}'
        said = f'{name} on {m.card}: {m.rate:g} {unit}{load}'
        bar = bars.get((m.cell, m.card, m.executor))
        if bar is None:
            unproven = True
            print(f'{said}: NOT GREEN, no bar yet (measure it on a quiet host and add the row)')
            continue
        below = m.rate < FLOOR * bar
        red = red or below
        print(f'{said}, bar {bar:g}: {100 * m.rate / bar:.0f} % {"RED" if below else "ok"}')
    if red:
        return RED
    return NOT_PROVEN if unproven or not measured else GREEN


def _pair(text: str) -> tuple[str, str]:
    executor, sep, preset = text.partition(':')
    if not sep or not executor or not preset:
        raise argparse.ArgumentTypeError(f'{text!r} is not EXECUTOR:PRESET')
    return executor, preset


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--bars', type=Path, default=BARS)
    sub = ap.add_subparsers(dest='kind', required=True)
    image = sub.add_parser('image')
    image.add_argument('--rows', type=Path, required=True, help="op_cmp's runs/rows.jsonl")
    image.add_argument('--stamp', required=True, help='the end of the run tags of this tier')
    image.add_argument(
        '--cell', type=_pair, action='append', required=True, metavar='EXECUTOR:PRESET'
    )
    video = sub.add_parser('video')
    video.add_argument('--out-dir', type=Path, required=True, help="video_hold's --out")
    video.add_argument('--card', required=True, help='the name nvidia-smi gives the engine card')
    video.add_argument('--executor', required=True)
    video.add_argument('--streams', type=int, action='append', required=True)
    args = ap.parse_args(argv)
    if args.kind == 'image':
        measured = image_rows(args.rows, args.stamp, args.cell)
    else:
        measured = video_rows(args.out_dir, args.card, args.executor, args.streams)
    return judge(args.kind, measured, load_bars(args.bars, args.kind))


if __name__ == '__main__':
    sys.exit(main())
