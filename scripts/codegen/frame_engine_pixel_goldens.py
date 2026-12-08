#!/usr/bin/env python3
"""Pixel goldens for the frame engine's linear-light renditions (lane L-LL of chapter 9).

The stored renditions are resampled in linear light: the 8-bit sRGB values are decoded, averaged with
the engine's Lanczos weights, and encoded back (``engine/crates/frame_engine/kernels/prep.cu``,
``resample_h_linear`` and ``resample_v_linear``; note ``docs/research/decoders_and_linear_light.md``).
This script is the reference, in float64 with the exact power functions of IEC 61966-2-1 (the W3C CSS
Color 4 definition, https://www.w3.org/TR/css-color-4/#predefined-sRGB; the constants are the ones
``scripts/bench/icc_srgb.py`` uses). It writes two files under ``engine/crates/frame_engine/tests/golden/linear/``:

* ``renditions.json``: seeded patterns (formulas in ``support.rs``, which the Rust tests include, so
  the source pixels are the same on both sides) with the linear-light result in float64 rounded to
  8 bits. ``tests/linear_host.rs`` holds the CPU twin ``derivatives::host_resample`` to it (at most 1
  level, at most 0.25 level on average); ``tests/golden_linear_renditions.rs`` holds the kernel to it
  on a GPU, at the wave.
* ``signals_picture.json``: the encoded-value picture the ``signals`` branch reads, from a float32
  emulation of the kernel's loop order, with the five sums of ``frame_engine_signals_goldens.py``'s
  definitions. ``tests/signals_picture_unchanged.rs`` holds the Rust path to it byte for byte: the
  linear-light flag must not move blur, exposure or colours (INTERFACE fact 4).

``--photos DIR --out DIR`` writes the same reference for public photos (the 20 of the evaluation kit's
manifest, at the three rendition sizes) as raw interleaved RGB files (``<stem>.rgb`` the photo,
``<stem>_<side>.rgb`` the reference, ``<stem>.size`` its ``W H``) for the ignored photo rows of the two
Rust tests; nothing from it is committed. ``--check`` regenerates the two goldens in memory and compares.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'engine' / 'crates' / 'frame_engine' / 'tests' / 'golden' / 'linear'
RENDITIONS_OUT = OUT_DIR / 'renditions.json'
SIGNALS_OUT = OUT_DIR / 'signals_picture.json'
#: ``engine/crates/frame_engine/src/photo/derived_files.rs`` ``RENDITIONS``: the long sides.
RENDITION_SIDES = (360, 720, 1600)
#: ``branches/signals.rs`` ``LONG_EDGE``.
SIGNALS_LONG_EDGE = 1024
#: Source size of the signals picture: past ``LONG_EDGE``, so the frame is resampled.
SIGNALS_SOURCE = (2200, 1100)

#: name, source size, long sides of the outputs. Output sides stay small: the pixels are committed.
CASES: list[tuple[str, tuple[int, int], tuple[int, ...]]] = [
    ('stripes', (512, 384), (64,)),
    ('checker', (480, 360), (64, 40)),
    ('ramp', (600, 300), (64,)),
    ('gradient_noise', (640, 480), (64, 80)),
    ('dark_detail', (500, 400), (64,)),
    ('bright_detail', (500, 400), (64,)),
    ('colour_stripes', (450, 300), (64,)),
    ('line_on_black', (400, 300), (40,)),
    ('line_on_grey', (400, 300), (40,)),
    ('flat_grey', (300, 200), (48,)),
]


def _hash_byte(x: np.ndarray, y: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The byte ``support.rs`` ``hash_byte`` makes: a hash of the position in 32-bit arithmetic."""
    v = (x * np.uint64(73856093)) ^ (y * np.uint64(19349663)) ^ (c * np.uint64(83492791))
    v = ((v & np.uint64(0xFFFFFFFF)) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    out: np.ndarray = (v >> np.uint64(24)).astype(np.int64)
    return out


def pattern(name: str, w: int, h: int) -> np.ndarray:
    """The HxWx3 uint8 picture ``support.rs`` ``make`` builds, formula for formula."""
    y, x, c = np.meshgrid(
        np.arange(h, dtype=np.int64),
        np.arange(w, dtype=np.int64),
        np.arange(3, dtype=np.int64),
        indexing='ij',
    )
    v: np.ndarray
    if name == 'stripes':
        v = np.where(x % 2 == 0, 255, 0)
    elif name == 'checker':
        v = ((x // 3 + y // 3) % 2) * 255
    elif name == 'ramp':
        base = (x * 255) // (w - 1)
        v = np.where(c == 1, 255 - base, base)
    elif name == 'gradient_noise':
        base = (x * 200) // w + (y * 55) // h
        noise = _hash_byte(x.astype(np.uint64), y.astype(np.uint64), c.astype(np.uint64)) >> 4
        v = np.clip(base + noise - 8, 0, 255)
    elif name == 'dark_detail':
        v = np.where(x % 5 == 0, 220, 20 + 4 * c)
    elif name == 'bright_detail':
        v = np.where(x % 5 == 0, 35, 235 - 4 * c)
    elif name == 'colour_stripes':
        v = np.where(x % 3 == c, 255, 0)
    elif name == 'line_on_black':
        v = np.where(x == w // 2, 255, 0)
    elif name == 'line_on_grey':
        v = np.where(x == w // 2, 255, 100)
    elif name == 'flat_grey':
        v = np.full_like(x, 117)
    elif name == 'noise':
        v = _hash_byte(x.astype(np.uint64), y.astype(np.uint64), c.astype(np.uint64))
    else:
        raise SystemExit(f'unknown pattern {name}')
    out: np.ndarray = v.astype(np.uint8)
    return out


def fit_size(w: int, h: int, side: int) -> tuple[int, int]:
    """``PIL.Image.thumbnail``'s size (``geometry::fit_size``): the long side fits, never enlarged."""
    if max(w, h) <= side:
        return w, h
    if w >= h:
        return side, max(1, round(h * side / w))
    return max(1, round(w * side / h)), side


def _sinc(x: np.ndarray) -> np.ndarray:
    y = np.pi * np.where(x == 0, 1e-20, x)
    out: np.ndarray = np.sin(y) / y
    return out


def lanczos_weights(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``geometry::lanczos_filter_weights`` in float64: ``first``, ``count`` and the padded weights."""
    stretch = max(n_in / n_out, 1.0)
    scale = n_in / n_out
    support = 3.0 * stretch
    centers = (np.arange(n_out) + 0.5) * scale
    first = np.maximum(np.floor(centers - support + 0.5), 0).astype(np.int64)
    last = np.minimum(np.floor(centers + support + 0.5), n_in).astype(np.int64)
    count = np.maximum(last - first, 0)
    kmax = int(max(count.max(), 1))
    k = np.arange(kmax)
    u = (first[:, None] + k[None, :] - centers[:, None] + 0.5) / stretch
    w = np.where(np.abs(u) < 3.0, _sinc(u) * _sinc(u / 3.0), 0.0)
    w = np.where(k[None, :] < count[:, None], w, 0.0)
    total = w.sum(axis=1, keepdims=True)
    w = np.where(total != 0.0, w / np.where(total != 0.0, total, 1.0), 0.0)
    return first, count, w


def srgb_decode(code: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 decoding of 8-bit codes to linear light, float64."""
    v = code.astype(np.float64) / 255.0
    out: np.ndarray = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return out


def srgb_encode(linear: np.ndarray) -> np.ndarray:
    """Linear light, clamped to 0..1, to the encoded value in 0..1 (``icc_srgb.py``'s ``_srgb_encode``)."""
    v = np.clip(linear, 0.0, 1.0)
    out: np.ndarray = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    return out


def _axis_pass(values: np.ndarray, axis: int, n_out: int, dtype: Any) -> np.ndarray:
    """The Lanczos pass along ``axis`` (1 columns, 0 rows) of an HxWx3 array, taps in kernel order."""
    n_in = values.shape[axis]
    first, count, w = lanczos_weights(n_in, n_out)
    w = w.astype(dtype)
    shape = list(values.shape)
    shape[axis] = n_out
    acc = np.zeros(shape, dtype=dtype)
    for k in range(w.shape[1]):
        idx = np.minimum(first + k, n_in - 1)
        live = (k < count).astype(dtype)
        wk = w[:, k] * live
        taken = np.take(values, idx, axis=axis)
        wshape = [1, 1, 1]
        wshape[axis] = n_out
        acc = acc + wk.reshape(wshape) * taken
    return acc


def resample(rgb: np.ndarray, out: tuple[int, int], *, linear: bool) -> np.ndarray:
    """The picture of ``rgb`` at ``out`` (width, height), float64: linear light or the encoded values."""
    ow, oh = out
    values = srgb_decode(rgb) if linear else rgb.astype(np.float64)
    mid = _axis_pass(values, 1, ow, np.float64)
    fin = _axis_pass(mid, 0, oh, np.float64)
    level = 255.0 * srgb_encode(fin) if linear else fin
    result: np.ndarray = np.clip(np.rint(level), 0, 255).astype(np.uint8)
    return result


def resample_f32_encoded(rgb: np.ndarray, out: tuple[int, int]) -> np.ndarray:
    """``prep.cu``'s ``resample_h`` then ``resample_v``: float32 sums in tap order, one ``rintf``.

    Each add follows its multiply as a separate rounding, as the CPU twin does (the GPU contracts them to
    fused multiply-adds, so the kernel itself is within a level of this, not byte-equal).
    """
    ow, oh = out
    mid = _axis_pass(rgb.astype(np.float32), 1, ow, np.float32)
    fin = _axis_pass(mid, 0, oh, np.float32)
    result: np.ndarray = np.clip(np.rint(fin), 0, 255).astype(np.uint8)
    return result


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode('ascii')


def build_renditions() -> dict[str, Any]:
    cases = []
    for name, (w, h), sides in CASES:
        src = pattern(name, w, h)
        for side in sides:
            ow, oh = fit_size(w, h, side)
            cases.append(
                {
                    'pattern': name,
                    'w': w,
                    'h': h,
                    'out_w': ow,
                    'out_h': oh,
                    'linear_rgb_b64': _b64(resample(src, (ow, oh), linear=True)),
                    'encoded_sha256': hashlib.sha256(
                        resample(src, (ow, oh), linear=False).tobytes()
                    ).hexdigest(),
                }
            )
    return {
        'generated_by': 'scripts/codegen/frame_engine_pixel_goldens.py',
        'numpy': np.__version__,
        'note': 'linear_rgb_b64 is the float64 linear-light result rounded to 8 bits, interleaved RGB',
        'cases': cases,
    }


def _signals_module() -> Any:
    path = ROOT / 'scripts' / 'codegen' / 'frame_engine_signals_goldens.py'
    spec = importlib.util.spec_from_file_location('frame_engine_signals_goldens', path)
    if spec is None or spec.loader is None:
        raise SystemExit(f'cannot load {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_signals() -> dict[str, Any]:
    w, h = SIGNALS_SOURCE
    ow, oh = fit_size(w, h, SIGNALS_LONG_EDGE)
    picture = resample_f32_encoded(pattern('noise', w, h), (ow, oh))
    return {
        'generated_by': 'scripts/codegen/frame_engine_pixel_goldens.py',
        'numpy': np.__version__,
        'pattern': 'noise',
        'w': w,
        'h': h,
        'out_w': ow,
        'out_h': oh,
        'picture_sha256': hashlib.sha256(picture.tobytes()).hexdigest(),
        'order': ['pixels', 'laplacian_sum', 'laplacian_squares', 'dark', 'bright'],
        'sums': _signals_module().sums(picture),
    }


def write_photos(photos: Path, out: Path) -> None:
    """The reference of every ``*.jpg`` of ``photos`` at the three rendition sizes, as raw RGB."""
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(photos.glob('*.jpg')):
        src = np.asarray(Image.open(path).convert('RGB'))
        h, w = src.shape[:2]
        (out / f'{path.stem}.rgb').write_bytes(src.tobytes())
        (out / f'{path.stem}.size').write_text(f'{w} {h}\n')
        for side in RENDITION_SIDES:
            size = fit_size(w, h, side)
            if size != (w, h):
                (out / f'{path.stem}_{side}.rgb').write_bytes(
                    resample(src, size, linear=True).tobytes()
                )


def _dump(doc: dict[str, Any]) -> str:
    return json.dumps(doc, indent=1) + '\n'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare with the committed files')
    parser.add_argument('--photos', type=Path, help='a folder of public photos (*.jpg)')
    parser.add_argument('--out', type=Path, help='where --photos writes the .npy references')
    args = parser.parse_args()
    if args.photos or args.out:
        if not (args.photos and args.out):
            parser.error('--photos and --out go together')
        write_photos(args.photos, args.out)
        return 0
    docs = {RENDITIONS_OUT: build_renditions(), SIGNALS_OUT: build_signals()}
    if args.check:
        stale = [p for p, d in docs.items() if not p.exists() or p.read_text() != _dump(d)]
        for path in stale:
            print(f'{path.relative_to(ROOT)} is stale: run {Path(__file__).name}', file=sys.stderr)
        return 1 if stale else 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, doc in docs.items():
        path.write_text(_dump(doc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
