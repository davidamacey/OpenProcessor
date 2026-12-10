"""Compare a footprint run with ``scripts/bench/footprint_bars.tsv`` and exit non-zero on a miss.

``footprint_bars.tsv`` columns: ``footprint``, ``layout`` (``home``, ``scale`` or ``-`` for both), ``card``, ``metric``, ``op`` (``le`` or ``ge``), ``value``,
``status`` (``proposed``, ``measured`` or ``report``). A ``report`` row never fails: it is printed.
``card`` is the card budget of the row (``6``, ``8``, ``12`` GB) or ``-`` for any. Metrics are the keys of
the run's result JSON (``footprint/run.py``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final


BARS: Final = Path(__file__).resolve().parents[1] / 'footprint_bars.tsv'
OPS: Final = ('le', 'ge')
STATUSES: Final = ('proposed', 'measured', 'report')
LAYOUTS: Final = ('home', 'scale')


@dataclass(frozen=True)
class Bar:
    footprint: str
    layout: str
    card: str
    metric: str
    op: str
    value: float
    status: str


@dataclass(frozen=True)
class Verdict:
    bar: Bar
    actual: float | None
    ok: bool


def load_bars(path: Path = BARS) -> list[Bar]:
    with path.open(newline='') as fh:
        rows = [r for r in csv.reader(fh, delimiter='\t') if r and not r[0].startswith('#')]
    header, body = rows[0], rows[1:]
    if header != ['footprint', 'layout', 'card', 'metric', 'op', 'value', 'status']:
        msg = f'{path}: unexpected header {header}'
        raise ValueError(msg)
    bars = [Bar(r[0], r[1], r[2], r[3], r[4], float(r[5]), r[6]) for r in body]
    for bar in bars:
        if bar.op not in OPS or bar.status not in STATUSES or bar.layout not in (*LAYOUTS, '-'):
            msg = f'{path}: bad row {bar}'
            raise ValueError(msg)
    return bars


def check(
    bars: list[Bar], result: dict[str, Any], footprint: str, card: str, layout: str
) -> list[Verdict]:
    """A verdict for each bar of this footprint, card and layout. A missing metric fails a ``proposed`` or
    ``measured`` bar: a run that did not measure it proves nothing."""
    out: list[Verdict] = []
    for bar in bars:
        if (
            bar.footprint != footprint
            or bar.card not in (card, '-')
            or bar.layout not in (layout, '-')
        ):
            continue
        raw = result.get(bar.metric)
        actual = None if raw is None else float(raw)
        if bar.status == 'report':
            ok = True
        elif actual is None:
            ok = False
        else:
            ok = actual <= bar.value if bar.op == 'le' else actual >= bar.value
        out.append(Verdict(bar, actual, ok))
    return out


def render(verdicts: list[Verdict]) -> str:
    lines = ['| metric | bar | actual | status | |', '|---|---|---|---|---|']
    for v in verdicts:
        sign = '<=' if v.bar.op == 'le' else '>='
        actual = 'not measured' if v.actual is None else f'{v.actual:g}'
        mark = 'report' if v.bar.status == 'report' else ('pass' if v.ok else 'FAIL')
        lines.append(
            f'| {v.bar.metric} | {sign} {v.bar.value:g} | {actual} | {v.bar.status} | {mark} |'
        )
    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('result', type=Path, help='result JSON of footprint/run.py')
    p.add_argument('--footprint', required=True, choices=('tiny', 'small', 'standard'))
    p.add_argument('--layout', required=True, choices=LAYOUTS)
    p.add_argument('--card', default='-', help='card budget in GB of the row (6, 8, 12) or -')
    p.add_argument('--bars', type=Path, default=BARS)
    args = p.parse_args(argv)
    verdicts = check(
        load_bars(args.bars),
        json.loads(args.result.read_text()),
        args.footprint,
        args.card,
        args.layout,
    )
    print(render(verdicts))
    return 0 if all(v.ok for v in verdicts) else 1


if __name__ == '__main__':
    sys.exit(main())
