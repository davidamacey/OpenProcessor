"""Map the numbered photos of a judge folder back to the source files they were made from.

A judge folder (``artifacts_local/reports/gates/combined/judge/<run>/``: one subfolder per colour, files
``NN_<photo id>.jpg``, ``index.json``) holds renditions served by the library, named by the library's
photo id, not by the source file. Each rendition's 8 x 8 thumbnail is matched to the nearest of the
thumbnails ``photo_stats.py`` stored; a match whose distance is not clearly below the second nearest is
reported, never guessed.

Usage:
    .venv/bin/python scripts/research/colour_names/match_judge.py STATS.npz JUDGE_DIR OUT.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


THUMB = 8


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('stats', type=Path)
    ap.add_argument('judge', type=Path)
    ap.add_argument('out', type=Path)
    args = ap.parse_args(argv)
    z = np.load(args.stats)
    files = [str(f) for f in z['files']]
    thumbs = z['thumb'].reshape(len(files), -1).astype(np.float64)
    index = json.loads((args.judge / 'index.json').read_text())
    out: dict[str, dict[str, str]] = {}
    doubtful = 0
    for colour, photos in index.items():
        out[colour] = {}
        for name in photos.values():
            with Image.open(args.judge / colour / name) as im:
                t = (
                    ImageOps.exif_transpose(im)
                    .convert('RGB')
                    .resize((THUMB, THUMB), Image.Resampling.BOX)
                )
            d = np.sqrt(((thumbs - np.asarray(t, dtype=np.float64).ravel()) ** 2).mean(axis=1))
            first, second = np.argsort(d)[:2]
            if not d[first] < 0.5 * d[second]:
                doubtful += 1
                print(f'{colour}/{name}: {d[first]:.1f} vs {d[second]:.1f}', file=sys.stderr)
            out[colour][name.split('_', 1)[0]] = files[first]
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(
        f'{sum(map(len, out.values()))} matched, {doubtful} doubtful -> {args.out}', file=sys.stderr
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
