"""What the judges accepted and rejected: per colour, the colour's pixels in the photos judged yes, unsure and no.

For each colour of a judged folder (``match_judge.py`` maps its tiles to files; the verdicts are
``{colour: {no: [nn], unsure: [nn]}}``), and for the pixels a naming model gives that colour, the median and
quartiles over the photos of each verdict of: the colour's share, its mean hue (circular), chroma and
lightness (CIELAB D50 LCh), and its share at chroma 35 or more. The causes in section 1 of
``docs/design/colour_naming_v2_plan.md`` come from this table on the w10 first pass with ``--model current``.

Usage:
    .venv/bin/python scripts/research/colour_names/judged_stats.py STATS.npz MAP.json VERDICTS.json [--model current]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import colour_models as models
import colour_rules as rules
import numpy as np


def describe(
    stats: rules.Stats, offsets: np.ndarray, row: int, table: np.ndarray, cls: int
) -> dict[str, float] | None:
    lum, chroma, hue = models.cell_lch()
    a, b = offsets[row], offsets[row + 1]
    cells, counts = stats.cells[a:b], stats.whole[a:b]
    mine = table[cells] == cls
    w = counts[mine]
    if w.sum() == 0:
        return None
    angle = np.angle(np.average(np.exp(1j * np.radians(hue[cells[mine]])), weights=w))
    return {
        'share': float(w.sum() / counts.sum()),
        'h': float(np.degrees(angle) % 360),
        'C': float(np.average(chroma[cells[mine]], weights=w)),
        'L': float(np.average(lum[cells[mine]], weights=w)),
        'vivid': float((w * (chroma[cells[mine]] >= 35)).sum() / counts.sum()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('stats', type=Path)
    ap.add_argument('map', type=Path)
    ap.add_argument('verdicts', type=Path)
    ap.add_argument('--model', default='current', choices=sorted(models.MODELS))
    args = ap.parse_args(argv)
    stats = rules.Stats(args.stats)
    offsets = np.load(args.stats)['offsets']
    where = {f: i for i, f in enumerate(stats.files)}
    tiles = json.loads(args.map.read_text())
    verdicts = json.loads(args.verdicts.read_text())
    table = models.MODELS[args.model]()
    for colour, by_tile in tiles.items():
        no = set(verdicts[colour]['no'])
        unsure = set(verdicts[colour].get('unsure', []))
        print(f'== {colour}')
        groups = {
            'yes': [k for k in by_tile if k not in no and k not in unsure],
            'unsure': [k for k in by_tile if k in unsure],
            'no': [k for k in by_tile if k in no],
        }
        for verdict, keys in groups.items():
            found = [
                describe(stats, offsets, where[by_tile[k]], table, models.IDX[colour]) for k in keys
            ]
            rows = [d for d in found if d]
            if not rows:
                continue
            cells = []
            for key in rows[0]:
                v = np.array([d[key] for d in rows])
                cells.append(
                    f'{key}={np.median(v):.2f}[{np.percentile(v, 25):.2f},{np.percentile(v, 75):.2f}]'
                )
            print(f' {verdict:6s} n={len(rows):2d} ' + ' '.join(cells))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
