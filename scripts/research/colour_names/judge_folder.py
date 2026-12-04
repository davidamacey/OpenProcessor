"""Write the first photos per colour a candidate rule would serve, as a judge folder.

The layout is the kit's (``artifacts_local/reports/gates/combined/judge/ch9_colour_w10r/``): one subfolder per
colour holding ``NN_<id>.jpg`` (``NN`` from 01, ``<id>`` the COCO file stem), and ``index.json``
``{colour: {id: file}}``. A colour with fewer members than ``--count`` gets all of them.

The order is the one the product would serve under the rule:

* ``--order strength``: rule (e), the members by the rule's strength for that colour, strongest first, the
  higher photo key on a tie (the file name stands in for the photo key);
* ``--order library``: the library's ``taken`` order. The COCO files carry no capture time, so the timeline
  falls back to the photo key, which follows the order the ingest workers finished in: a seeded shuffle
  stands in for it.

Usage:
    .venv/bin/python scripts/research/colour_names/judge_folder.py STATS.npz SRC_DIR OUT_DIR --rule d_lch2_centre
        [--order strength|library] [--count 50]
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import colour_rules as rules
import numpy as np


SEED = 20261203


def order_of(members: np.ndarray, strength: np.ndarray, files: list[str], how: str) -> list[int]:
    rows = [int(r) for r in np.flatnonzero(members)]
    if how == 'library':
        random.Random(SEED).shuffle(rows)
        return rows
    return sorted(rows, key=lambda r: (-strength[r], [-ord(ch) for ch in files[r]]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('stats', type=Path)
    ap.add_argument('src', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--rule', required=True, choices=sorted(rules.RULES))
    ap.add_argument('--order', default='strength', choices=('strength', 'library'))
    ap.add_argument('--count', type=int, default=50)
    args = ap.parse_args(argv)
    if args.out.exists():
        print(f'{args.out} exists; remove it first', file=sys.stderr)
        return 2
    stats = rules.Stats(args.stats)
    rule = rules.RULES[args.rule]
    keep = rules.members(stats, rule)
    s = rules.rank_strengths(stats, rule)
    index: dict[str, dict[str, str]] = {}
    for c, name in enumerate(rules.models.NAMES):
        chosen = order_of(keep[:, c], s[:, c], stats.files, args.order)[: args.count]
        (args.out / name).mkdir(parents=True)
        index[name] = {}
        for k, row in enumerate(chosen, start=1):
            stem = Path(stats.files[row]).stem
            target = f'{k:02d}_{stem}.jpg'
            shutil.copyfile(args.src / stats.files[row], args.out / name / target)
            index[name][stem] = target
    (args.out / 'index.json').write_text(json.dumps(index, indent=1))
    meta = {
        'rule': rule.__dict__,
        'order': args.order,
        'members_of_all': {n: int(keep[:, c].sum()) for c, n in enumerate(rules.models.NAMES)},
        'photos': stats.n,
        'made_by': 'scripts/research/colour_names/judge_folder.py',
    }
    (args.out / 'rule.json').write_text(json.dumps(meta, indent=1))
    print(f'{sum(map(len, index.values()))} photos -> {args.out}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
