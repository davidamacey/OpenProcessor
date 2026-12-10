"""The input pin of the detector speed measurement (plan 05 section 4.2 step D0).

Both arms of the comparison, ``yolors bench`` (native) and ``trt_arm.py`` (TensorRT), must be fed the same pixels:
a plan with NMS inside does work that depends on the pixels, and the native FP16 rerun count and its decode work do
too. This writes the pin: N real photos (COCO val2017), preprocessed the way the product's photo engine prepares a
detector input, in the two forms the arms read.

The rule (``engine/crates/frame_engine/src/branches/detect.rs`` ``canvas_rect``, geometry in ``geometry.rs``
``letterbox_rect``): the frame, upright by its EXIF orientation, is resampled with the antialiased triangle filter
(Pillow ``BILINEAR``) to ``new_w x new_h``, one scale for both axes (the smaller fit), and pasted on a canvas of the
model's input size filled with 114 at ``left = (W - new_w) // 2`` and ``top = (H - new_h) // 2``, each axis centred on
its own side. The planes are RGB, channel first, and the value is the byte over 255 in float32 (the model's first layer
reads ``byte / 255``). The square geometry is :func:`src.domain.image_geometry.letterbox_geometry`; ``letterbox_rect``
below is its per-axis form and is checked against the Rust golden in the test.

Pillow rounds between its two passes and the engine's kernel does not, so a pixel can differ by one level from the
engine's own output; ``tests/research_scripts/test_input_pin.py`` holds it to the kernel's arithmetic within that.

Outputs, next to ``--out``:

* ``<out>.npz``: ``numpy.savez`` with one float32 array ``[rows, 3, H, W]`` under the input name (``--input-name``,
  ``images`` for the exported detectors); ``trt_arm.py --inputs`` reads it.
* ``<out>.f32``: the same tensor for ``yolors bench --inputs``: the 8 bytes ``OPPIN1\\0\\0``, a little-endian u64 length
  ``n`` of the header, ``n`` bytes of JSON (shape, dtype, preprocessing parameters, the sha256 of every source photo
  and the row each photo fills), then the float32 values little-endian, row-major.

``--rows`` repeats the photos in order up to that many rows (``trt_arm.py`` needs at least as many rows as its largest
batch; ``yolors bench`` repeats rows by itself, but a pin of equal rows for both arms is the fair one).

    python -m scripts.research.detector_speed.input_pin --photos /path/to/val2017 --count 64 --size 640 \\
        --out pin640

Docs: NumPy ``numpy.savez`` and the ``.npz`` format (https://numpy.org/doc/stable/reference/generated/numpy.savez.html,
https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html); Pillow ``Image.resize`` and
``ImageOps.exif_transpose``; Ultralytics 8.4.220 ``LetterBox`` as a cross-check only (it centres the same way and fills
114): the product's Rust rule is the source of truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.domain.image_geometry import letterbox_geometry


FILL = 114
MAGIC = b'OPPIN1\0\0'
PHOTO_SUFFIXES = ('.jpg', '.jpeg', '.png')


@dataclass(frozen=True)
class Letterbox:
    """``geometry.rs`` ``Letterbox``: where the scaled frame sits on the canvas."""

    new_w: int
    new_h: int
    left: int
    top: int
    scale: float
    pad_w: float
    pad_h: float


@dataclass(frozen=True)
class Pin:
    """The preprocessed rows and what they came from."""

    input_name: str
    tensor: np.ndarray
    header: dict[str, Any]


def letterbox_rect(w: int, h: int, target_w: int, target_h: int) -> Letterbox:
    """``geometry.rs`` ``letterbox_rect``: one scale for both axes, the margin of each axis split on its own side.

    A square canvas is :func:`src.domain.image_geometry.letterbox_geometry` itself.
    """
    if target_w == target_h:
        lb = letterbox_geometry(w, h, target_w)
        return Letterbox(*lb)
    if w <= 0 or h <= 0:
        msg = f'degenerate image size: ({w}, {h})'
        raise ValueError(msg)
    scale = min(target_h / h, target_w / w)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    left = (target_w - new_w) // 2
    top = (target_h - new_h) // 2
    return Letterbox(new_w, new_h, left, top, float(scale), float(left), float(top))


def preprocess(img: Any, width: int, height: int, fill: int = FILL) -> np.ndarray:
    """One PIL image as the detector input ``[3, height, width]`` float32: bytes over 255."""
    from PIL import Image, ImageOps

    upright = ImageOps.exif_transpose(img).convert('RGB')
    lb = letterbox_rect(*upright.size, width, height)
    resized = upright.resize((lb.new_w, lb.new_h), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (width, height), (fill, fill, fill))
    canvas.paste(resized, (lb.left, lb.top))
    planar = np.ascontiguousarray(np.asarray(canvas).transpose(2, 0, 1))
    return planar.astype(np.float32) / np.float32(255.0)


def list_photos(sources: list[Path], count: int) -> list[Path]:
    """The first ``count`` photos in sorted path order; folders are listed, files are taken as named."""
    found: set[Path] = set()
    for source in sources:
        if source.is_dir():
            found.update(p for p in source.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
        elif source.is_file():
            found.add(source)
        else:
            raise SystemExit(f'{source} is not a photo or a folder')
    if len(found) < count:
        raise SystemExit(f'--count {count} asked of {len(found)} photos')
    return sorted(found)[:count]


def build(
    photos: list[Path], width: int, height: int, *, input_name: str, rows: int | None = None
) -> Pin:
    """Preprocess ``photos`` (kept in the order given after sorting) into a pin of ``rows`` rows."""
    from PIL import Image

    ordered = sorted(photos)
    if not ordered:
        raise SystemExit('no photos')
    total = rows if rows is not None else len(ordered)
    if total < len(ordered):
        raise SystemExit(f'--rows {total} is fewer than the {len(ordered)} photos')
    done: list[np.ndarray] = []
    sources: list[dict[str, Any]] = []
    for path in ordered:
        with Image.open(path) as img:
            size = list(img.size)
            done.append(preprocess(img, width, height))
        sources.append(
            {
                'name': path.name,
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'size': size,
            }
        )
    tensor = np.stack([done[i % len(done)] for i in range(total)])
    header = {
        'format': 'oppin1',
        'input_name': input_name,
        'dtype': 'float32',
        'shape': list(tensor.shape),
        'preprocessing': {
            'rule': 'frame_engine detect canvas_rect: Pillow BILINEAR (antialiased triangle) letterbox, '
            'each axis centred, RGB planar, byte / 255',
            'fill': FILL,
            'size': [width, height],
            'exif_upright': True,
        },
        'sources': sources,
        'row_sources': [i % len(done) for i in range(total)],
    }
    return Pin(input_name, tensor, header)


def write(pin: Pin, stem: Path) -> tuple[Path, Path]:
    """``<stem>.npz`` and ``<stem>.f32``; returns both paths."""
    npz = stem.with_name(stem.name + '.npz')
    raw = stem.with_name(stem.name + '.f32')
    arrays: dict[str, Any] = {pin.input_name: pin.tensor}
    np.savez(npz, **arrays)
    head = json.dumps(pin.header, sort_keys=True).encode()
    data = np.ascontiguousarray(pin.tensor, dtype='<f4').tobytes()
    raw.write_bytes(MAGIC + struct.pack('<Q', len(head)) + head + data)
    return npz, raw


def read_raw(path: Path) -> tuple[dict[str, Any], np.ndarray]:
    """The header and tensor of a ``.f32`` file; ``ValueError`` for a file that is not whole."""
    blob = path.read_bytes()
    if blob[:8] != MAGIC or len(blob) < 16:
        raise ValueError(f'{path} is not an OPPIN1 file')
    (n,) = struct.unpack('<Q', blob[8:16])
    header = json.loads(blob[16 : 16 + n])
    shape = tuple(header['shape'])
    want = int(np.prod(shape)) * 4
    body = blob[16 + n :]
    if len(body) != want:
        raise ValueError(f'{path} holds {len(body)} bytes of values, its header says {want}')
    return header, np.frombuffer(body, dtype='<f4').reshape(shape)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[1])
    parser.add_argument(
        '--photos', type=Path, nargs='+', required=True, help='photo files or folders'
    )
    parser.add_argument(
        '--count', type=int, required=True, help='photos taken, first in sorted path order'
    )
    parser.add_argument(
        '--size', type=int, nargs='+', required=True, metavar='N', help='W (square) or W H'
    )
    parser.add_argument('--input-name', default='images', help='the ONNX input name (npz key)')
    parser.add_argument('--rows', type=int, help='repeat the photos in order up to this many rows')
    parser.add_argument(
        '--out', type=Path, required=True, help='output stem: writes <out>.npz and <out>.f32'
    )
    args = parser.parse_args(argv)
    if len(args.size) not in (1, 2) or min(args.size) < 1 or args.count < 1:
        parser.error('--size takes W or W H; --count at least 1')
    width, height = args.size[0], args.size[-1]
    pin = build(
        list_photos(args.photos, args.count),
        width,
        height,
        input_name=args.input_name,
        rows=args.rows,
    )
    npz, raw = write(pin, args.out)
    _, written = read_raw(raw)
    if not np.array_equal(written, pin.tensor):
        raise SystemExit(f'{raw} does not read back as the tensor that was written')
    print(json.dumps({'npz': str(npz), 'f32': str(raw), 'shape': pin.header['shape']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
