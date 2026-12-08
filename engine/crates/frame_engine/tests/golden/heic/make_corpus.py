"""Write the HEIC golden corpus of `tests/golden_heic.rs` and the pixels pillow-heif decodes from it.

Every picture is generated here (gradients, bars, a diagonal and a disc; no photograph), so the
files carry no third-party content and need no licence beyond this repository's. The one input
that is not generated is the Display P3 profile `tests/fixtures/icc/DisplayP3-v4.icc` (Compact-ICC-Profiles,
CC0; `scripts/datasets/manifests/icc_displayp3.json`), embedded as the wide-gamut case.

Run in a venv with `numpy==2.5.4 pillow==13.0.0 pillow-heif==1.8.1` (its wheel bundles libheif
1.23.6 with the x265 encoder and the libde265 decoder), from the repository root:

    <venv>/bin/python engine/crates/frame_engine/tests/golden/heic/make_corpus.py

`cases.json` lists, per file, the stored size, the upright size and the sha-256 of the profile; the
`<name>.rgb` file is the 8-bit RGB of the upright frame as pillow-heif decodes it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
P3_PROFILE = HERE.parents[4] / 'tests' / 'fixtures' / 'icc' / 'DisplayP3-v4.icc'
EXIF_ORIENTATION = 0x0112
QUALITY = 90


def picture(width: int, height: int) -> Image.Image:
    """A deterministic test picture: smooth gradients under hard-edged shapes in saturated colours."""
    x = np.linspace(0, 255, width, dtype=np.float32)[None, :]
    y = np.linspace(0, 255, height, dtype=np.float32)[:, None]
    base = np.stack(
        [np.broadcast_to(x, (height, width)), np.broadcast_to(y, (height, width)), (x + y) / 2],
        axis=-1,
    ).astype(np.uint8)
    img = Image.fromarray(base, 'RGB')
    draw = ImageDraw.Draw(img)
    draw.rectangle([width // 8, height // 8, width // 2, height // 3], fill=(230, 30, 30))
    draw.rectangle([width // 2, height // 2, width - 4, height - 4], fill=(20, 60, 230))
    draw.ellipse([width // 4, height // 2, width // 2, height - 6], fill=(250, 220, 20))
    draw.line([0, 0, width - 1, height - 1], fill=(255, 255, 255), width=3)
    return img


def exif_with(orientation: int) -> bytes:
    """An EXIF block with the orientation tag; as bytes, which is what makes pillow-heif write the
    matching `irot`/`imir` boxes (it ignores an `Image.Exif` object), keeping the tag as phones do."""
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = orientation
    return exif.tobytes()


def save_heic(path: Path, img: Image.Image, **args: object) -> None:
    img.save(path, format='HEIF', quality=QUALITY, **args)


def save_ten_bit(path: Path, img: Image.Image) -> None:
    """A 10-bit HEIC, what the newest phones write: 16-bit samples with ten bits used."""
    samples = np.asarray(img, dtype=np.uint16) * 4
    heif = pillow_heif.from_bytes(
        'RGB;16', img.size, (samples << 6).astype('<u2').tobytes(), bit_depth=10
    )
    heif.save(path, quality=QUALITY)


def save_alpha(path: Path, img: Image.Image) -> None:
    rgba = img.convert('RGBA')
    rgba.putalpha(128)
    save_heic(path, rgba)


# name, picture size, how the file is written from the picture
CASES = [
    ('rgb_420', (160, 112), save_heic),
    ('odd_size', (101, 67), save_heic),
    ('chroma_444', (96, 64), lambda p, i: save_heic(p, i, chroma=444)),
    ('grey', (96, 64), lambda p, i: save_heic(p, i.convert('L'))),
    ('alpha', (96, 64), save_alpha),
    ('ten_bit', (96, 64), save_ten_bit),
    ('orient_6_rotated', (160, 112), lambda p, i: save_heic(p, i, exif=exif_with(6))),
    ('orient_5_transposed', (160, 112), lambda p, i: save_heic(p, i, exif=exif_with(5))),
    ('orient_2_mirrored', (160, 112), lambda p, i: save_heic(p, i, exif=exif_with(2))),
    ('p3_profile', (96, 64), lambda p, i: save_heic(p, i, icc_profile=P3_PROFILE.read_bytes())),
]


def main() -> None:
    pillow_heif.register_heif_opener()
    cases = []
    for name, size, write in CASES:
        path = HERE / f'{name}.heic'
        write(path, picture(*size))
        with Image.open(path) as opened:
            upright = opened.convert('RGB')
            icc = opened.info.get('icc_profile')
        (HERE / f'{name}.rgb').write_bytes(upright.tobytes())
        cases.append(
            {
                'name': name,
                'file': path.name,
                'pixels': f'{name}.rgb',
                'size': list(upright.size),
                'icc_sha256': hashlib.sha256(icc).hexdigest() if icc else None,
            }
        )
    (HERE / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')


if __name__ == '__main__':
    main()
