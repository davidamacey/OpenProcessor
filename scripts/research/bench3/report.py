"""Turn a hold summary into the comparison tables, split into publishable and private (plan 05 sections 5.5, 5.6).

A measurement is private when ``run_hold`` marked it so: stack B's video engine is DeepStream, whose EULA (section 3.I)
bars disclosing benchmark results without NVIDIA's written permission. A comparison with a private side is private
too. The publishable file carries only a count of what it withheld, never a value. Both files are written under
``artifacts_local/`` only; the coordinator copies publishable rows into the documents.

A stack the accuracy check named "not equal work" gets no ratio. A void stack gets none either. A difference
counts only beyond twice the larger same-stack spread (rules.differs).
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

from scripts.research.bench3 import paths, rules


def _compare(x: str, y: str, row: dict[str, Any], bad: set[str]) -> dict[str, Any]:
    sx, sy = row['stacks'][x], row['stacks'][y]
    if sx['void'] or sy['void']:
        return {'status': 'void', 'reason': sx['void'] or sy['void']}
    if x in bad or y in bad:
        return {'status': 'not equal work'}
    return {
        'status': 'compared',
        'ratio': sx['mean'] / sy['mean'],
        'beyond_noise': rules.differs(sx['values'], sy['values']),
    }


def _row_view(row: dict[str, Any], bad: set[str], public: bool) -> dict[str, Any]:
    stacks = {s: v for s, v in row['stacks'].items() if not (public and v['private'])}
    withheld = len(row['stacks']) - len(stacks)
    comparisons = {}
    for y, x in itertools.combinations(sorted(row['stacks']), 2):
        # the later letter over the earlier: C-A, C-B, B-A
        if public and (x not in stacks or y not in stacks):
            continue
        comparisons[f'{x}-{y}'] = _compare(x, y, row, bad)
    view = {
        'kind': row['kind'],
        'level': row['level'],
        'unit': row['unit'],
        'stacks': stacks,
        'comparisons': comparisons,
    }
    if public:
        view['withheld'] = withheld
    return view


def split(
    summary: dict[str, Any], accuracy: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(publishable, private) views of one hold summary."""
    bad = set(accuracy.get('not_equal_work', []))
    head = {
        'date': summary['date'],
        'gpu_index': summary['gpu_index'],
        'evidence': summary['evidence'],
    }
    pub = {**head, 'rows': {k: _row_view(r, bad, True) for k, r in summary['rows'].items()}}
    priv = {**head, 'rows': {k: _row_view(r, bad, False) for k, r in summary['rows'].items()}}
    return pub, priv


def write_outputs(summary: dict[str, Any], accuracy: dict[str, Any], out: Path) -> None:
    out = paths.require_private_dir(out)
    pub, priv = split(summary, accuracy)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'publishable.json').write_text(json.dumps(pub, indent=2) + '\n')
    (out / 'private.json').write_text(json.dumps(priv, indent=2) + '\n')


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--summary', type=Path, required=True, help='hold_summary.json from run_hold')
    ap.add_argument(
        '--accuracy', type=Path, default=None, help='the JSON printed by accuracy_equal.py pair'
    )
    ap.add_argument('--out', type=Path, default=None, help='default: the folder of --summary')
    args = ap.parse_args(argv)
    summary = json.loads(args.summary.read_text())
    accuracy = json.loads(args.accuracy.read_text()) if args.accuracy else {}
    write_outputs(summary, accuracy, args.out or args.summary.parent)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
