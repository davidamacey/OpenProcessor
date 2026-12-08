#!/usr/bin/env python3
"""Write the corpus of the engine's new photo formats: ``engine/crates/frame_engine/tests/golden/formats/``.

Each picture is a small seeded gradient written in the format by an encoder that is not the
engine's decoder (Pillow 13's libavif and OpenJPEG, Pillow's MPO writer, a PSD writer of the
Adobe specification's raw-compression layout below, and ImageMagick's ``convert`` for the
layered PSD it writes from a PNG), together with the pixels the encoder was
given or Pillow decodes back (``.rgb``, interleaved RGB). ``tests/golden_formats.rs`` holds the
engine to them. The JPEG XL files are not written here: the libjxl test data (CC-BY-4.0,
``jxl/blending/cropped_traffic_light.jxl`` and its reference PNG ``..._frame-0.png``) is fetched
by ``--jxl-dir``, a folder holding the two files as downloaded from
https://github.com/libjxl/testdata (no JPEG XL encoder is installed).

Usage:

    .venv/bin/python scripts/codegen/frame_engine_formats_corpus.py --jxl-dir <folder>
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import subprocess  # nosec B404  ImageMagick writes one PSD case, a fixed argv list
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'engine' / 'crates' / 'frame_engine' / 'tests' / 'golden' / 'formats'
SIZE = (48, 32)
CONVERT_TIMEOUT_SECONDS = 60
SVG_HEAD = '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'


def picture(seed: int) -> np.ndarray:
    """A seeded RGB picture: a gradient with three flat blocks and a little noise."""
    rng = np.random.default_rng(seed)
    w, h = SIZE
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    img = np.stack([x * 255 // (w - 1), y * 255 // (h - 1), (x + y) * 255 // (w + h - 2)], axis=2)
    img[4:12, 4:16] = (230, 20, 20)
    img[18:28, 20:34] = (20, 200, 40)
    img[2:8, 36:46] = (30, 40, 220)
    noise = rng.integers(-3, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def psd(pixels: np.ndarray, *, mode: int = 3, depth: int = 8, version: int = 1) -> bytes:
    """A PSD of the specification's layout: header, empty colour mode data, resources and layer
    sections, then the merged image, raw compression, planar."""
    h, w = pixels.shape[:2]
    planes = [pixels[:, :, c] for c in range(pixels.shape[2])] if pixels.ndim == 3 else [pixels]
    head = b'8BPS' + struct.pack('>H6xHIIHH', version, len(planes), h, w, depth, mode)
    body = struct.pack('>I', 0) + struct.pack('>I', 0) + struct.pack('>I', 0)
    data = struct.pack('>H', 0) + b''.join(np.ascontiguousarray(p).tobytes() for p in planes)
    return head + body + data


def psd_with_icc(pixels: np.ndarray, icc: bytes) -> bytes:
    """An RGB PSD whose image resources hold the ICC profile (resource 1039)."""
    padded = icc + (b'\0' if len(icc) % 2 else b'')
    block = b'8BIM' + struct.pack('>H', 1039) + b'\0\0' + struct.pack('>I', len(icc)) + padded
    base = psd(pixels)
    head = base[:26] + struct.pack('>I', 0)
    return head + struct.pack('>I', len(block)) + block + base[26 + 8 :]


def magick_psd(pixels: np.ndarray) -> bytes:
    """The PSD ImageMagick's ``convert`` writes from a PNG of ``pixels``: one layer whose channels are
    ZIP-compressed (the PNG's compression carried over) and a PackBits composite, the layout of the
    chapter 9 kit's public sample."""
    with tempfile.TemporaryDirectory() as tmp:
        png, out = Path(tmp) / 'in.png', Path(tmp) / 'out.psd'
        Image.fromarray(pixels).save(png)
        subprocess.run(  # nosec B603 B607  fixed argv list, no shell, paths made here
            ['convert', str(png), str(out)], check=True, timeout=CONVERT_TIMEOUT_SECONDS
        )
        return out.read_bytes()


def save(im: Image.Image, fmt: str, **kw: object) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt, **kw)
    return buf.getvalue()


def svg_files() -> dict[str, str]:
    flat = (
        f'{SVG_HEAD} width="40" height="20" viewBox="0 0 40 20">'
        '<rect width="40" height="20" fill="#ffffff"/>'
        '<rect x="0" y="0" width="20" height="20" fill="#e61414"/>'
        '<rect x="20" y="0" width="20" height="10" fill="#1428dc"/></svg>'
    )
    hostile = (
        f'{SVG_HEAD} width="40" height="20" viewBox="0 0 40 20">'
        '<rect width="40" height="20" fill="#ffffff"/>'
        '<script>document.body.remove()</script>'
        '<rect x="0" y="0" width="20" height="20" fill="#e61414" onload="alert(1)"/>'
        '<image x="20" y="0" width="20" height="20" href="/etc/hostname"/>'
        '<image x="20" y="0" width="20" height="20" xlink:href="http://127.0.0.1:9/x.png"/>'
        '<image x="20" y="0" width="20" height="20" href="file:///etc/passwd"/>'
        '<text x="22" y="10" font-size="8" fill="#000">Aa</text></svg>'
    )
    return {'svg_flat.svg': flat, 'svg_external_and_script.svg': hostile}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--jxl-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    rgb, grey = picture(1), picture(2)[:, :, 1]
    cases: list[dict[str, object]] = []

    def add(
        name: str, data: bytes, pixels: np.ndarray | None, levels: int = 0, **extra: object
    ) -> None:
        ext = extra.pop('ext', name.rsplit('_', 1)[-1])
        file = f'{name}.{ext}'
        (OUT / file).write_bytes(data)
        case: dict[str, object] = {
            'name': name,
            'file': file,
            'sha256': hashlib.sha256(data).hexdigest(),
        }
        if pixels is None:
            case['expect'] = 'decoder'
        else:
            (OUT / f'{name}.rgb').write_bytes(pixels.tobytes())
            case |= {
                'expect': 'ok',
                'size': [pixels.shape[1], pixels.shape[0]],
                'pixels': f'{name}.rgb',
                'levels': levels,
            }
        cases.append(case | extra)

    grey3 = np.repeat(grey[:, :, None], 3, axis=2)
    # JPEG 2000: lossless (reversible) so the pixels are the encoder's input.
    add(
        'jp2_rgb',
        save(Image.fromarray(rgb), 'JPEG2000', irreversible=False, no_jp2=False),
        rgb,
        ext='jp2',
    )
    add(
        'j2k_rgb',
        save(Image.fromarray(rgb), 'JPEG2000', irreversible=False, no_jp2=True),
        rgb,
        ext='j2k',
    )
    add('jp2_grey', save(Image.fromarray(grey), 'JPEG2000', irreversible=False), grey3, ext='jp2')
    # AVIF: lossy AV1; the reference is Pillow's decode (libavif), the engine's is libheif.
    avif = save(Image.fromarray(rgb), 'AVIF', quality=100, subsampling='4:4:4')
    avif_ref = np.asarray(Image.open(io.BytesIO(avif)).convert('RGB'))
    add('avif_rgb', avif, avif_ref, levels=3, ext='avif')
    # PSD: only 8-bit RGB and grey are taken.
    add('psd_rgb', psd(rgb), rgb, ext='psd')
    add('psd_grey', psd(grey, mode=1), grey3, ext='psd')
    icc = Image.new('RGB', (1, 1)).info.get('icc_profile') or b''
    if not icc:
        from PIL import ImageCms

        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    add('psd_rgb_icc', psd_with_icc(rgb, icc), rgb, ext='psd', icc=True)
    add('psd_cmyk', psd(np.dstack([rgb, grey]), mode=4), None, ext='psd')
    add('psd_rgb16', psd(rgb, depth=16), None, ext='psd')
    add('psd_psb', psd(rgb, version=2), None, ext='psb')
    add('psd_magick', magick_psd(rgb), rgb, ext='psd', source='ImageMagick 6.9.12 convert of a PNG')
    # MPO: Pillow's writer, two frames; the first is the picture.
    second = np.flipud(rgb).copy()
    mpo = save(
        Image.fromarray(rgb),
        'MPO',
        save_all=True,
        append_images=[Image.fromarray(second)],
        quality=92,
    )
    mpo_ref = np.asarray(Image.open(io.BytesIO(mpo)).convert('RGB'))
    add('mpo_rgb', mpo, mpo_ref, levels=1, ext='mpo')
    # Insta360: a JPEG with a trailer after the end of the image data (layout not documented; the
    # 32-character identifier of the vendor's trailer, RN9b).
    jpeg = save(Image.fromarray(rgb), 'JPEG', quality=92)
    insp = jpeg + bytes(range(40)) + b'8db42d694ccc418790edff439fe026bf'
    insp_ref = np.asarray(Image.open(io.BytesIO(jpeg)).convert('RGB'))
    add('insp_rgb', insp, insp_ref, levels=1, ext='insp')
    # SVG: drawn at the largest rendition side (1600); the test samples points.
    for name, text in svg_files().items():
        stem = name.removesuffix('.svg')
        (OUT / name).write_text(text)
        cases.append(
            {
                'name': stem,
                'file': name,
                'sha256': hashlib.sha256(text.encode()).hexdigest(),
                'expect': 'svg',
            }
        )
    # JPEG XL: the libjxl test data, first frame against its reference PNG.
    jxl = (args.jxl_dir / 'cropped_traffic_light.jxl').read_bytes()
    ref = np.asarray(Image.open(args.jxl_dir / 'cropped_traffic_light_frame-0.png').convert('RGB'))
    add(
        'jxl_traffic',
        jxl,
        ref,
        levels=1,
        ext='jxl',
        source='libjxl/testdata jxl/blending/cropped_traffic_light.jxl, CC-BY-4.0',
    )
    # Truncated files: each format cut in half is a `decoder` fault.
    for case in list(cases):
        if case['expect'] in ('ok', 'svg') and not str(case['name']).startswith('psd_rgb_icc'):
            data = (OUT / str(case['file'])).read_bytes()
            suffix = str(case['file']).rsplit('.', 1)[1]
            cut = data[: len(data) // 2]
            name = f'truncated_{case["name"]}'
            (OUT / f'{name}.{suffix}').write_bytes(cut)
            cases.append(
                {
                    'name': name,
                    'file': f'{name}.{suffix}',
                    'sha256': hashlib.sha256(cut).hexdigest(),
                    'expect': 'decoder',
                }
            )
    (OUT / 'cases.json').write_text(json.dumps(cases, indent=1) + '\n')
    print(f'{len(cases)} cases in {OUT}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
