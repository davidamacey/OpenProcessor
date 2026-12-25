#!/usr/bin/env python3
"""Planar ``uint8`` inputs of the real-weights parity runs, from public photos only (plan section 7, rung 3).

    real_inputs.py letterbox640 --out DIR --coco DIR --pin scripts/datasets/manifests/coco_va_200.json [--count 64]
    real_inputs.py letterbox_rect --out DIR --coco DIR --pin PIN --hw 384x640 [--count 64]   # a rect of the shape set
    real_inputs.py plates640    --out DIR --plates DIR [--count 64]
    real_inputs.py cropped_plates  --out DIR --plates DIR [--count 64]
    real_inputs.py centre_crop  --out DIR --coco DIR --pin PIN --side 224 [--count 16]   # a classifier's input
    real_inputs.py squares      --out DIR --coco DIR --pin PIN --side 256 [--count 16]
    real_inputs.py ocr_det      --out DIR --text-photos DIR [--count 16]
    real_inputs.py ocr_rec      --out DIR --words PARQUET [--count 32]
    real_inputs.py prompts      --out DIR
    real_inputs.py ocr_fp16_set --out DIR --text-photos DIR --words PARQUET [--count 16]   # the OCR FP16 check set

Each family writes ``<out>/<name>.u8`` (``N * 3 * H * W`` bytes, planar RGB, the layout the engine's model
sessions take) and ``<out>/<name>.json`` (``n``, ``h``, ``w`` and the source file of every row), so a Rust
harness, the ONNX Runtime oracle and the comparison all read the same bytes. Every source is a public set of
the registry (``artifacts_local/datasets/REGISTRY.md``); a pinned list is checked against its hashes
by ``capture_inputs.py``, the rest are taken in sorted order so a re-run gives the same bytes.

Docs read: OpenCV ``cv2.resize`` (``INTER_AREA``), Apache Arrow ``pyarrow.parquet.read_table``, Ultralytics 8.4.220
``data/augment.py`` ``classify_transforms``.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.native_parity._common import GateInputError, parse_hw


READER_CROP_HW = (64, 128)  # the plate reader's input
LETTERBOX_FILL = 114


def _read_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as img:
        return np.asarray(img.convert('RGB'))


def _resize(rgb: np.ndarray, h: int, w: int) -> np.ndarray:
    import cv2

    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)


def _letterbox(rgb: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    """The image scaled to fit ``size`` (a side, or ``(height, width)``) and centred on the fill colour.

    One scale for both axes, the margin of each axis split on that axis, no model-specific rounding: the
    engine's rect letterbox (``frame_engine::geometry::letterbox_rect``) places the frame the same way.
    """
    th, tw = (size, size) if isinstance(size, int) else size
    h, w = rgb.shape[:2]
    scale = min(th / h, tw / w)
    nh, nw = round(h * scale), round(w * scale)
    out = np.full((th, tw, 3), LETTERBOX_FILL, dtype=np.uint8)
    top, left = (th - nh) // 2, (tw - nw) // 2
    out[top : top + nh, left : left + nw] = _resize(rgb, nh, nw)
    return out


def _planar(images: list[np.ndarray]) -> np.ndarray:
    return np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2))


def write_family(out: Path, name: str, planes: np.ndarray, sources: list[str]) -> None:
    """``planes`` ``[N, 3, H, W]`` ``uint8`` and where each row came from."""
    if planes.dtype != np.uint8 or planes.ndim != 4 or planes.shape[1] != 3:
        raise GateInputError(f'{name}: want uint8 [N, 3, H, W], got {planes.dtype} {planes.shape}')
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{name}.u8').write_bytes(planes.tobytes())
    meta = {'n': len(planes), 'h': planes.shape[2], 'w': planes.shape[3], 'sources': sources}
    (out / f'{name}.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(f'{name}: {len(planes)} x 3 x {planes.shape[2]} x {planes.shape[3]}')


def _pinned_files(pin: Path, images: Path, count: int) -> list[Path]:
    rows = json.loads(pin.read_text())
    files = [images / row['file_name'] for row in rows]
    return [f for f in files if f.is_file()][:count]


def letterbox640(args: argparse.Namespace) -> None:
    files = _pinned_files(args.pin, args.coco, args.count)
    planes = _planar([_letterbox(_read_rgb(f), 640) for f in files])
    write_family(args.out, 'letterbox640', planes, [f.name for f in files])


def letterbox_rect(args: argparse.Namespace) -> None:
    """COCO photos letterboxed to a rectangle of the detector's shape set (``--hw 384x640`` or ``640x384``)."""
    hw = parse_hw(args.hw)
    files = _pinned_files(args.pin, args.coco, args.count)
    planes = _planar([_letterbox(_read_rgb(f), hw) for f in files])
    write_family(args.out, f'letterbox{hw[0]}x{hw[1]}', planes, [f.name for f in files])


def squares(args: argparse.Namespace) -> None:
    files = _pinned_files(args.pin, args.coco, args.count)
    planes = _planar([_resize(_read_rgb(f), args.side, args.side) for f in files])
    write_family(args.out, f'squares{args.side}', planes, [f.name for f in files])


def centre_crop(args: argparse.Namespace) -> None:
    """A classifier's input: the shortest edge resized to ``--side`` and the centre cut out, by the first two of
    Ultralytics' ``classify_transforms`` (what its predictor does on the host before scaling to 0..1)."""
    from PIL import Image
    from ultralytics.data.augment import classify_transforms

    resize, crop = classify_transforms(args.side).transforms[:2]
    files = _pinned_files(args.pin, args.coco, args.count)
    planes = _planar([np.asarray(crop(resize(Image.fromarray(_read_rgb(f))))) for f in files])
    write_family(args.out, f'centre_crop{args.side}', planes, [f.name for f in files])


def _labelled_plates(root: Path, count: int) -> list[tuple[Path, list[list[float]]]]:
    """Open Images photos with plates and their YOLO boxes (``class cx cy w h``, fractions), sorted."""
    pairs = []
    for split in ('test', 'validation'):
        for label in sorted((root / 'labels' / split).glob('*.txt')):
            image = root / 'images' / split / f'{label.stem}.jpg'
            boxes = [
                [float(v) for v in line.split()[1:5]] for line in label.read_text().splitlines()
            ]
            if image.is_file() and boxes:
                pairs.append((image, boxes))
    return pairs[:count]


def plates640(args: argparse.Namespace) -> None:
    pairs = _labelled_plates(args.plates, args.count)
    planes = _planar([_letterbox(_read_rgb(p), 640) for p, _ in pairs])
    write_family(args.out, 'plates640', planes, [p.name for p, _ in pairs])


def cropped_plates(args: argparse.Namespace) -> None:
    """The largest labelled plate of each photo, cut out and resized to the reader's 64 x 128."""
    crops, sources = [], []
    for path, boxes in _labelled_plates(args.plates, args.count * 3):
        rgb = _read_rgb(path)
        h, w = rgb.shape[:2]
        cx, cy, bw, bh = max(boxes, key=lambda b: b[2] * b[3])
        x0, x1 = max(0, round((cx - bw / 2) * w)), min(w, round((cx + bw / 2) * w))
        y0, y1 = max(0, round((cy - bh / 2) * h)), min(h, round((cy + bh / 2) * h))
        if x1 - x0 < 12 or y1 - y0 < 6:
            continue
        crops.append(_resize(rgb[y0:y1, x0:x1], *READER_CROP_HW))
        sources.append(path.name)
        if len(crops) == args.count:
            break
    write_family(args.out, 'cropped_plates', _planar(crops), sources)


def ocr_det(args: argparse.Namespace) -> None:
    """COCO-Text photos at two bucket shapes (square and wide), half of the photos each."""
    files = sorted(args.text_photos.glob('*.jpg'))[: args.count]
    halves = [files[: len(files) // 2], files[len(files) // 2 :]]
    for hw, group in zip(((640, 640), (736, 960)), halves, strict=True):
        planes = _planar([_resize(_read_rgb(f), *hw) for f in group])
        write_family(args.out, f'ocr_det_{hw[0]}x{hw[1]}', planes, [f.name for f in group])


def ocr_rec(args: argparse.Namespace) -> None:
    """Word crops of a parquet file (an ``image`` column of ``{'bytes': ...}``) at two widths, 48 rows high."""
    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(args.words).to_pylist()
    words = []
    for row in table:
        cell = row.get('image')
        if isinstance(cell, dict) and cell.get('bytes'):
            with Image.open(io.BytesIO(cell['bytes'])) as img:
                words.append(np.asarray(img.convert('RGB')))
        if len(words) == args.count:
            break
    for width, group in zip(
        (160, 320), (words[: len(words) // 2], words[len(words) // 2 :]), strict=True
    ):
        planes = _planar([_resize(w, 48, width) for w in group])
        write_family(
            args.out, f'ocr_rec_48x{width}', planes, [f'row{i}' for i in range(len(group))]
        )


def ocr_fp16_set(args: argparse.Namespace) -> None:
    """The check set of ``ppocr_rs``'s ``fp16_real_gpu`` writer: both detector shapes and both recogniser widths of
    ``ocr_det`` and ``ocr_rec`` in one folder, listed in ``manifest.json`` (``det``: ``file``, ``h``, ``w``, ``n``;
    ``rec``: ``file``, ``w``, ``n``)."""
    ocr_det(args)
    ocr_rec(args)
    det, rec = [], []
    for meta_file in sorted(args.out.glob('ocr_det_*.json')):
        meta = json.loads(meta_file.read_text())
        det.append(
            {
                'file': meta_file.with_suffix('.u8').name,
                'h': meta['h'],
                'w': meta['w'],
                'n': meta['n'],
            }
        )
    for meta_file in sorted(args.out.glob('ocr_rec_48x*.json')):
        meta = json.loads(meta_file.read_text())
        rec.append({'file': meta_file.with_suffix('.u8').name, 'w': meta['w'], 'n': meta['n']})
    (args.out / 'manifest.json').write_text(json.dumps({'det': det, 'rec': rec}, indent=1) + '\n')
    print(f'manifest.json: {len(det)} detector files, {len(rec)} recogniser files')


EXTRA_PROMPTS = (
    'a photo of a red fire truck parked on a street',
    'a woman holding an umbrella in the rain',
    'a plate of pasta with tomato sauce and basil',
    'aerial view of a harbour with sailboats',
    'a black and white photo of a cat sleeping on a sofa',
    'two people playing tennis on a clay court',
    'a bus stopped at a traffic light in the city',
    'a close-up of a yellow sunflower',
)


def prompts(args: argparse.Namespace) -> None:
    """Token ids of fixed prompts for both text towers: ``ids_mci.npy`` ``[N, 77]`` and ``ids_pe.npy`` ``[N, 32]``
    (each also as raw little-endian ``.i32`` for the Rust harness).

    PE's own ``SimpleTokenizer`` (CLIP's byte-pair vocabulary, start and end ids, zero padding) serves both: the
    two towers share that vocabulary, and the parity run needs ids, not a tokenizer test.
    """
    for directory in (_REPO_ROOT / 'export', _REPO_ROOT):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from core.vision_encoder.tokenizer import SimpleTokenizer
    from pe_text_constants import PARITY_PROMPTS

    texts = [*PARITY_PROMPTS, *EXTRA_PROMPTS]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, context in (('mci', 77), ('pe', 32)):
        ids = np.asarray(SimpleTokenizer(context_length=context)(texts), dtype=np.int64)
        np.save(args.out / f'ids_{name}.npy', ids)
        ids.astype('<i4').tofile(args.out / f'ids_{name}.i32')  # what the Rust harness reads
        print(f'ids_{name}: {ids.shape}')


FAMILIES: dict[str, Any] = {
    'prompts': prompts,
    'letterbox640': letterbox640,
    'letterbox_rect': letterbox_rect,
    'squares': squares,
    'centre_crop': centre_crop,
    'plates640': plates640,
    'cropped_plates': cropped_plates,
    'ocr_det': ocr_det,
    'ocr_rec': ocr_rec,
    'ocr_fp16_set': ocr_fp16_set,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('family', choices=sorted(FAMILIES))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--count', type=int, default=64)
    parser.add_argument('--coco', type=Path, help='the COCO val2017 photo folder')
    parser.add_argument('--pin', type=Path, help='a pinned list (scripts/datasets/manifests)')
    parser.add_argument('--plates', type=Path, help='the openimages_plates folder')
    parser.add_argument('--text-photos', type=Path, help='the ocr_text images folder')
    parser.add_argument('--words', type=Path, help='a word-crop parquet file (ocr_text2)')
    parser.add_argument('--side', type=int, default=256)
    parser.add_argument('--hw', default='384x640', help='letterbox_rect: HxW of the input')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        FAMILIES[args.family](args)
    except (GateInputError, OSError, KeyError, ValueError) as exc:
        print(f'INPUT ERROR: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
