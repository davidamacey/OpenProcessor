"""The readable-height ladder of run R-DET: exact rate of each reader by plate height on the OpenALPR hand boxes.

    python -I height_ladder.py <openalpr_root> <out_dir> --readers todays,cct-s-v2-global-model \\
        --stack http://localhost:4603 [--device cuda]

Each photo is downscaled (never up) so its hand-box plate has each height of ``height_fit.LADDER``; the plate is cut
from the hand box and read by the product's path (``read_plates.make_reader``). ``aggregates_ladder.json`` holds the
exact rate per level and reader, the fitted height of each reader against its G-1 bar and the two floors
(``IDENTITY_TEXT_READ_MIN_PX``, ``IDENTITY_TEXT_VEHICLE_MIN_PX``). Rule: ``docs/research/identity_text_detector_eval.md``.
``todays`` is PP-OCR, any other reader name is the plate reader. No plate string is written.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.lib import api_auth
from scripts.research.identity_text import height_fit, product, read_plates, score


def ladder_items(root: Path, level: int) -> list[read_plates.Item]:
    """The plates of every photo whose hand box is at least ``level`` px high, at that height."""
    items: list[read_plates.Item] = []
    for region in read_plates.REGIONS:
        folder = root / 'endtoend' / region
        for txt in sorted(folder.glob('*.txt')):
            name, x, y, w, h, text = txt.read_text().strip().split('\t')
            scale = height_fit.scale_for_height(int(h), level)
            if scale is None:
                continue
            img = cv2.imread(str(read_plates.photo_path(folder, name)))
            if img is None:
                raise ValueError(f'unreadable photo in {region}')
            small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            x0, y0 = max(round(int(x) * scale), 0), max(round(int(y) * scale), 0)
            crop = small[
                y0 : round((int(y) + int(h)) * scale), x0 : round((int(x) + int(w)) * scale)
            ]
            if crop.size:
                items.append(
                    read_plates.Item(f'{region}/{txt.stem}', region, crop, product.normalize(text))
                )
    return items


def run(args: argparse.Namespace) -> dict[str, Any]:
    names = args.readers.split(',')
    readers = {n: read_plates.make_reader(n, args.stack, args.device, args=args) for n in names}
    rows: dict[str, list[tuple[int, bool]]] = {n: [] for n in names}
    levels: dict[str, int] = {}
    for level in height_fit.LADDER:
        items = ladder_items(Path(args.root), level)
        levels[str(level)] = len(items)
        for name, reader in readers.items():
            outs = read_plates.read_all(reader, items)
            rows[name] += [
                (level, score.exact(o.text, it.truth or ''))
                for it, o in zip(items, outs, strict=True)
            ]
    per_reader: dict[str, Any] = {}
    fits: dict[str, int | None] = {}
    for name in names:
        rates = height_fit.level_rates(rows[name])
        bar = height_fit.G1_BARS['todays' if name == read_plates.TODAYS else 'plate']
        fits[name] = height_fit.fitted_height(rates, bar)
        per_reader[name] = {
            'bar': bar,
            'fitted_height': fits[name],
            'levels': {
                str(lv): {**c, 'rate': c['k'] / c['n'], 'wilson': score.wilson(c['k'], c['n'])}
                for lv, c in sorted(rates.items())
            },
        }
    result = {'photos_per_level': levels, 'readers': per_reader, **height_fit.floors(fits)}
    out = Path(args.out)
    score.write_aggregates(out / 'aggregates_ladder.json', result, root=out)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('root', help='OpenALPR dataset root (holds endtoend/)')
    ap.add_argument('out', help='output folder (artifacts_local/research/identity_text_detector)')
    ap.add_argument('--readers', default=f'{read_plates.TODAYS},cct-s-v2-global-model')
    ap.add_argument('--stack', default=None, help="API base URL for today's reader")
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    run(ap.parse_args(argv))
    return 0


if __name__ == '__main__':
    sys.exit(main())
