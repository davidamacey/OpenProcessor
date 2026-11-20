"""Run R6: write the Display P3 twins of a seeded sample of public photos.

Output folders under --out: ``srgb`` (the originals, copied), ``on`` (Display P3 pixels with the
profile embedded) and ``off`` (the same JPEG bytes with the ICC segment cut out, so no second
compression). The engine reads ``off`` as sRGB, as a decoder without colour management does.
"""

from __future__ import annotations

import argparse
import io
import random
import shutil
import struct
from pathlib import Path

from PIL import Image, ImageCms


SEED = 20261120
JPEG_QUALITY = 95
_ICC_TAG = b'ICC_PROFILE\x00'


def strip_icc(jpeg: bytes) -> bytes:
    """The JPEG with every APP2 ICC_PROFILE segment removed; all other bytes unchanged."""
    if jpeg[:2] != b'\xff\xd8':
        raise ValueError('not a JPEG')
    out = bytearray(jpeg[:2])
    pos = 2
    while pos + 4 <= len(jpeg) and jpeg[pos] == 0xFF:
        marker = jpeg[pos + 1]
        if marker == 0xDA:  # start of scan: the rest is entropy-coded data
            break
        (length,) = struct.unpack('>H', jpeg[pos + 2 : pos + 4])
        segment = jpeg[pos : pos + 2 + length]
        if not (marker == 0xE2 and segment[4 : 4 + len(_ICC_TAG)] == _ICC_TAG):
            out += segment
        pos += 2 + length
    out += jpeg[pos:]
    return bytes(out)


def has_icc(jpeg: bytes) -> bool:
    """True when the JPEG carries an embedded ICC profile."""
    with Image.open(io.BytesIO(jpeg)) as img:
        return bool(img.info.get('icc_profile'))


def to_display_p3(img: Image.Image, p3_profile: bytes) -> bytes:
    """JPEG bytes of ``img`` (taken as sRGB) converted to Display P3 with the profile embedded."""
    src = ImageCms.createProfile('sRGB')
    dst = ImageCms.ImageCmsProfile(io.BytesIO(p3_profile))
    converted = ImageCms.profileToProfile(
        img.convert('RGB'), src, dst, renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC
    )
    if converted is None:
        raise ValueError('colour conversion returned no image')
    buf = io.BytesIO()
    converted.save(buf, 'JPEG', quality=JPEG_QUALITY, subsampling=0, icc_profile=p3_profile)
    return buf.getvalue()


def sample(names: list[str], n: int) -> list[str]:
    """The seeded sample of ``n`` of the sorted names."""
    return sorted(random.Random(SEED).sample(sorted(names), n))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--coco', type=Path, required=True, help='folder of coco_val2017 JPEGs')
    ap.add_argument('--profile', type=Path, required=True, help='DisplayP3-v4.icc')
    ap.add_argument('--out', type=Path, required=True, help='new folder for srgb/, on/, off/')
    ap.add_argument('--count', type=int, default=500)
    args = ap.parse_args()
    names = [p.name for p in args.coco.glob('*.jpg')]
    chosen = sample(names, min(args.count, len(names)))
    profile = args.profile.read_bytes()
    for sub in ('srgb', 'on', 'off'):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    for name in chosen:
        src = args.coco / name
        shutil.copyfile(src, args.out / 'srgb' / name)
        with Image.open(src) as img:
            twin = to_display_p3(img, profile)
        (args.out / 'on' / name).write_bytes(twin)
        (args.out / 'off' / name).write_bytes(strip_icc(twin))
    print(f'twins written: {len(chosen)}')


if __name__ == '__main__':
    main()
