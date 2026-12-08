#!/usr/bin/env python3
"""Write the goldens of the reduced JPEG decode: ``engine/crates/frame_engine/tests/golden/scaled/``.

A photo larger than the frame cap is decoded once at a fraction of the table TurboJPEG reports
(``docs/design/large_photo_decode_plan.md`` sections 5 and 13). Three small JPEGs made here with
Pillow 13 (a 96 x 64 baseline 4:2:0 with EXIF orientation 6, an 80 x 60 progressive 4:4:4, a
64 x 48 grey) are decoded by Pillow at each scale of the ladder, and ``tests/scaled_jpeg.rs`` holds
the engine to the result:

* 1/2 and 1/4: Pillow's ``Image.draft('RGB', size)``, which asks libjpeg for exactly that scale,
  then ``ImageOps.exif_transpose``. The rule is ``--draft-rule``: ``exact`` when the engine's
  TurboJPEG decode at default settings gives the same bytes (the check is run first, on one file,
  and its result is recorded in the JSON as ``draft_equals_turbojpeg``), else ``psnr``.
* 7/8, 3/4, 5/8 and 3/8, which ``draft`` cannot make: Pillow's full decode shrunk by area (the box
  filter) to the TurboJPEG size, held to a PSNR floor of 38 dB.

Usage:

    .venv/bin/python scripts/codegen/frame_engine_scaled_goldens.py [--draft-rule exact|psnr]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'engine' / 'crates' / 'frame_engine' / 'tests' / 'golden' / 'scaled'
#: Scales ``Image.draft`` can make, and the ones it cannot (the ladder of the engine's scale.rs).
DRAFT_SCALES = ((1, 2), (1, 4))
AREA_SCALES = ((7, 8), (3, 4), (5, 8), (3, 8))
PSNR_FLOOR_DB = 38.0
#: Name, stored size, mode, subsampling, progressive, EXIF orientation.
INPUTS = (
    ('baseline_420_orientation_6', (96, 64), 'RGB', 2, False, 6),
    ('progressive_444', (80, 60), 'RGB', 0, True, 1),
    ('grey', (64, 48), 'L', 0, False, 1),
)


def picture(size: tuple[int, int], mode: str) -> Image.Image:
    """A seeded picture: a gradient, two blocks and a little noise, softened like a photo's edges."""
    rng = random.Random(size[0] * 1000 + size[1])
    w, h = size
    pixels = []
    for y in range(h):
        for x in range(w):
            noise = rng.randint(-1, 1)
            pixels.append(
                (
                    max(0, min(255, x * 255 // (w - 1) + noise)),
                    max(0, min(255, y * 255 // (h - 1) + noise)),
                    max(0, min(255, (x + y) * 255 // (w + h - 2) + noise)),
                )
            )
    img = Image.new('RGB', size)
    img.putdata(pixels)
    img.paste((230, 20, 20), (4, 4, 4 + w // 4, 4 + h // 4))
    img.paste((20, 200, 40), (w // 2, h // 2, w // 2 + w // 5, h // 2 + h // 5))
    # a photo's edges are soft: sharp ones would hold the 38 dB floor to the filters, not to the decode
    img = img.filter(ImageFilter.GaussianBlur(radius=3))
    return img.convert('L') if mode == 'L' else img


def jpeg_of(spec: tuple) -> bytes:
    """The input file: ``spec`` is an entry of :data:`INPUTS`."""
    _, size, mode, subsampling, progressive, orientation = spec
    exif = Image.Exif()
    exif[0x0112] = orientation
    out = io.BytesIO()
    kwargs: dict = {'quality': 85, 'progressive': progressive, 'exif': exif.tobytes()}
    if mode == 'RGB':
        kwargs['subsampling'] = subsampling
    picture(size, mode).save(out, 'JPEG', **kwargs)
    return out.getvalue()


def scaled_size(size: tuple[int, int], scale: tuple[int, int]) -> tuple[int, int]:
    """``TJSCALED`` of both sides: ``ceil(side * num / denom)``."""
    num, denom = scale
    return (math.ceil(size[0] * num / denom), math.ceil(size[1] * num / denom))


def draft_pixels(data: bytes, scale: tuple[int, int]) -> Image.Image:
    """Pillow's libjpeg scaled decode of the file, upright, as RGB."""
    img = Image.open(io.BytesIO(data))
    img.draft('RGB', scaled_size(img.size, scale))
    return ImageOps.exif_transpose(img).convert('RGB')


def area_pixels(data: bytes, scale: tuple[int, int]) -> Image.Image:
    """Pillow's full decode shrunk by area to the TurboJPEG size, upright, as RGB."""
    img = Image.open(io.BytesIO(data))
    target = scaled_size(img.size, scale)
    turned = img.getexif().get(0x0112, 1) in (5, 6, 7, 8)
    upright = ImageOps.exif_transpose(img).convert('RGB')
    return upright.resize(target[::-1] if turned else target, Image.Resampling.BOX)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--draft-rule',
        choices=('exact', 'psnr'),
        default='exact',
        help='how scales 1/2 and 1/4 are held: byte for byte, or to the PSNR floor',
    )
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    for spec in INPUTS:
        name = spec[0]
        data = jpeg_of(spec)
        (OUT / f'{name}.jpg').write_bytes(data)
        for scale in DRAFT_SCALES + AREA_SCALES:
            draft = scale in DRAFT_SCALES
            img = draft_pixels(data, scale) if draft else area_pixels(data, scale)
            file = f'{name}_{scale[0]}_{scale[1]}.rgb'
            (OUT / file).write_bytes(img.tobytes())
            cases.append(
                {
                    'name': f'{name} at {scale[0]}/{scale[1]}',
                    'file': f'{name}.jpg',
                    'scale': list(scale),
                    'size': list(img.size),
                    'pixels': file,
                    'rule': args.draft_rule if draft else 'psnr',
                    'min_psnr_db': PSNR_FLOOR_DB,
                }
            )
    document = {
        'generated_by': 'scripts/codegen/frame_engine_scaled_goldens.py',
        'draft_equals_turbojpeg': args.draft_rule == 'exact',
        'cases': cases,
    }
    (OUT / 'cases.json').write_text(json.dumps(document, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
