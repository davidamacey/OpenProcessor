#!/usr/bin/env python3
"""Sharpness of a photo at several long edges, for recalibrating the thresholds that read it.

``photo_signals.sharpness`` is the variance of the 4-neighbour Laplacian of the grey picture at a
long edge of ``src.domain.quality_signals.LONG_EDGE``. A change of that edge changes the scale of
every stored value and of every constant compared with it (``blur_max``, ``SHARP_SPAN``,
``NEUTRAL_SHARPNESS``). This tool measures the same photos at two edges on the CPU, with the
engine's definitions (``scripts/research/photo_quality/signals.py``: the integer grey, the mirrored
border, the Lanczos fit of ``fitted_size``), so the old and new scale can be compared photo by photo.

Input on stdin, one photo per line, tab separated: ``<stored sharpness or ->`` then ``<path>``.
Paths are never printed or written: the output holds numbers only (``--out`` is an ``.npz`` of
arrays), and the printed summary is percentiles. A file that cannot be read is counted, not named.

    psql ... | sharpness_scales.py --edges 2048 1024 --workers 3 --out run.npz

The stored value, when given, is checked against the CPU value at the first edge (the parity of the
CPU reference with the engine).
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from scripts.research.photo_quality.signals import grey_bt601, laplacian_variance
from src.domain.quality_signals import fitted_size


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)


def sharpness_at(rgb_image: Image.Image, edges: Sequence[int]) -> list[float]:
    """The Laplacian variance of ``rgb_image`` fitted to each long edge (a smaller frame as it is)."""
    out: list[float] = []
    width, height = rgb_image.size
    for edge in edges:
        size = fitted_size(width, height, edge)
        picture = (
            rgb_image
            if size == (width, height)
            else rgb_image.resize(size, Image.Resampling.LANCZOS)
        )
        out.append(laplacian_variance(grey_bt601(np.asarray(picture))))
    return out


def _measure(job: tuple[str, Sequence[int], float]) -> tuple[int, int, list[float]] | None:
    path, edges, blur_fraction = job
    try:
        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert('RGB')
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    if blur_fraction > 0:
        rgb = rgb.filter(ImageFilter.GaussianBlur(blur_fraction * max(rgb.size)))
    return rgb.size[0], rgb.size[1], sharpness_at(rgb, edges)


def _read_jobs(stream: Iterable[str]) -> tuple[list[float], list[str]]:
    stored: list[float] = []
    paths: list[str] = []
    for line in stream:
        text = line.rstrip('\n')
        if not text:
            continue
        value, _, path = text.partition('\t')
        stored.append(float('nan') if value in {'', '-'} else float(value))
        paths.append(path)
    return stored, paths


def percentile_row(values: np.ndarray) -> str:
    return ' '.join(f'p{p}={np.percentile(values, p):.4g}' for p in PERCENTILES)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--edges', type=int, nargs='+', default=[2048, 1024], help='long edges to measure at'
    )
    parser.add_argument(
        '--blur-fraction',
        type=float,
        default=0.0,
        help='blur each photo first with a Gaussian of this sigma as a share of its long edge '
        '(a known-blur ladder; 0 measures the photo as it is)',
    )
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument(
        '--out', required=True, help='.npz of width, height, stored and one array per edge'
    )
    args = parser.parse_args(argv)
    from pi_heif import register_heif_opener  # a phone library is HEIC; Pillow needs the opener

    register_heif_opener()

    stored, paths = _read_jobs(sys.stdin)
    with Pool(args.workers) as pool:
        results = pool.map(
            _measure, [(p, args.edges, args.blur_fraction) for p in paths], chunksize=8
        )
    ok = [i for i, r in enumerate(results) if r is not None]
    print(f'read {len(ok)} of {len(paths)} photos ({len(paths) - len(ok)} unreadable)')
    measured = [r for r in results if r is not None]
    arrays: dict[str, np.ndarray] = {
        'width': np.array([r[0] for r in measured]),
        'height': np.array([r[1] for r in measured]),
        'stored': np.array([stored[i] for i in ok]),
    }
    for k, edge in enumerate(args.edges):
        arrays[f'edge{edge}'] = np.array([r[2][k] for r in measured])
    np.savez(
        args.out, **cast('dict[str, Any]', arrays)
    )  # numpy types **kwds as the allow_pickle flag
    for edge in args.edges:
        print(f'edge {edge}: {percentile_row(arrays[f"edge{edge}"])}')
    known = ~np.isnan(arrays['stored'])
    if known.any():
        ratio = arrays[f'edge{args.edges[0]}'][known] / np.maximum(arrays['stored'][known], 1e-9)
        print(
            f'cpu / stored at edge {args.edges[0]} (n={int(known.sum())}): {percentile_row(ratio)}'
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
