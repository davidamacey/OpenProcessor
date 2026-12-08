"""Per-photo colour statistics of a folder of photos, stored once as one compact ``.npz``.

Each photo is read the way the engine's ``signals`` branch reads it (``engine/crates/frame_engine/src/branches/signals.rs``):
an sRGB picture at a long edge of at most 2,048 px (a smaller frame is used as it is; a larger one is
resampled with Lanczos, as ``Image.thumbnail`` does), and every pixel is a cell of the 64-level table
(``(r >> 2) << 12 | (g >> 2) << 6 | b >> 2``, ``src/domain/colours.py`` ``TABLE_BITS``). What is stored per photo is
the sparse histogram of those cells, twice: over the whole picture and over its centre box (the middle
``CENTRE`` of each side). Every naming model and weighting of ``colour_models.py`` is a function of the cell, so
every share the rules need (per colour, chroma-weighted, centre-weighted, mean L and chroma) is computed
from these histograms without decoding a photo again (``features.py``).

Also stored: the frame size, the EXIF capture time (the library's ``taken`` order) and an 8 x 8 RGB
thumbnail (to match photos of a judge folder back to their files).

A fresh set for a blind check: ``--exclude DIR`` leaves out every file name present in DIR (the set already
judged), and ``--sample N --seed S`` draws N of the rest with ``random.Random(S).sample`` over the sorted names.

Usage:
    .venv/bin/python scripts/research/colour_names/photo_stats.py SRC_DIR OUT.npz [--workers 12] [--limit N]
        [--exclude DIR] [--sample N --seed S]
"""

from __future__ import annotations

import argparse
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image


LONG_EDGE = 2048
TABLE_BITS = 6
#: The centre box keeps the middle 60 % of each side (36 % of the area).
CENTRE = 0.6
THUMB = 8
_EXIF_IFD = 0x8769
_DATE_ORIGINAL = 0x9003
_DATE_TIME = 0x0132


def cells_of(rgb: np.ndarray) -> np.ndarray:
    """The 64-level table cell of every pixel of an ``[h, w, 3]`` ``uint8`` picture."""
    shift = 8 - TABLE_BITS
    c = rgb.astype(np.int32) >> shift
    return (c[..., 0] << (2 * TABLE_BITS)) | (c[..., 1] << TABLE_BITS) | c[..., 2]


def taken_of(im: Image.Image) -> str:
    """The EXIF capture time (``DateTimeOriginal``, else ``DateTime``), ``''`` when there is none."""
    try:
        exif = im.getexif()
        value = exif.get_ifd(_EXIF_IFD).get(_DATE_ORIGINAL) or exif.get(_DATE_TIME) or ''
    except (OSError, ValueError, KeyError):
        return ''
    return str(value).strip('\x00 ')


def one(path: Path) -> tuple[str, int, int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with Image.open(path) as im:
        taken = taken_of(im)
        frame = im.convert('RGB')
    w, h = frame.size
    if max(w, h) > LONG_EDGE:
        frame.thumbnail((LONG_EDGE, LONG_EDGE), Image.Resampling.LANCZOS)
    rgb = np.asarray(frame)
    cells = cells_of(rgb)
    ph, pw = cells.shape
    y0, y1 = round(ph * (1 - CENTRE) / 2), round(ph * (1 + CENTRE) / 2)
    x0, x1 = round(pw * (1 - CENTRE) / 2), round(pw * (1 + CENTRE) / 2)
    whole = np.bincount(cells.ravel(), minlength=1 << (3 * TABLE_BITS))
    centre = np.bincount(cells[y0:y1, x0:x1].ravel(), minlength=1 << (3 * TABLE_BITS))
    used = np.flatnonzero(whole).astype(np.uint32)
    thumb = np.asarray(frame.resize((THUMB, THUMB), Image.Resampling.BOX), dtype=np.uint8)
    return (
        path.name,
        w,
        h,
        taken,
        used,
        whole[used].astype(np.uint32),
        centre[used].astype(np.uint32),
        thumb,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('src', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--exclude', type=Path)
    ap.add_argument('--sample', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    files = sorted(p for p in args.src.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if args.exclude:
        seen = {p.name for p in args.exclude.iterdir()}
        files = [p for p in files if p.name not in seen]
    if args.sample:
        files = sorted(random.Random(args.seed).sample(files, args.sample))
    if args.limit:
        files = files[: args.limit]
    with Pool(args.workers) as pool:
        rows = pool.map(one, files, chunksize=32)
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(r[4]) for r in rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        files=np.array([r[0] for r in rows]),
        size=np.array([(r[1], r[2]) for r in rows], dtype=np.int32),
        taken=np.array([r[3] for r in rows]),
        offsets=offsets,
        cells=np.concatenate([r[4] for r in rows]),
        whole=np.concatenate([r[5] for r in rows]),
        centre=np.concatenate([r[6] for r in rows]),
        thumb=np.stack([r[7] for r in rows]),
    )
    print(f'{len(rows)} photos, {offsets[-1]:,} cells -> {args.out}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
