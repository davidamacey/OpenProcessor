#!/usr/bin/env python3
"""Cases for the key rule of derived files, in both languages.

Writes ``contracts/json/derived_key_cases.json``: boxes with their box id, crop variants and
file names, the plain crop name of a detector's float pixel box (the name the engine gives at ingest), the table of thumbnail names with their long side and quality, and whole keys in the
Rust store's form and in Python's. The answers are never typed here: ``src/domain/derived_keys.py``
and ``src/domain/storage_keys.py`` are the definition, and ``engine/crates/frame_engine/src/photo/derived_files.rs``
(and ``engine/crates/op_storage`` for the key) are held to them case by case.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

from _case_file import run


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'derived_key_cases.json'
SCRIPT = 'scripts/codegen/derived_key_cases.py'
SOURCES = [
    'src/domain/derived_keys.py',
    'src/domain/storage_keys.py',
    'src/domain/preview_geometry.py',
    'src/services/detection/geometry.py',
]

IMAGE = '0123456789abcdef0123456789abcdef'
#: Content hashes of RAW files: a leading zero, the SHA-256 of ``abc``, all ones and all fs.
RAW_SHAS = [
    '00' + '1' * 62,
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    '1' * 64,
    'f' * 64,
    'e3a02ff8de5544a2d2b2070d89c2fadfdfadb36e2ab1542c654258d9517b9361',
    '0123456789abcdef' * 4,
]
#: Values that round at the fifth decimal, in every way a float can: exact ties of a binary
#: fraction (``0.03125``), decimal ties that sit just above or below, and the ends of the range.
EDGES = [
    0.0, 1.0, 0.5, 0.25, 0.1, 0.2, 0.3, 0.7, 0.9, 0.03125, 0.09375, 0.15625, 0.00005, 0.00015,
    0.12345, 0.12355, 0.99995, 0.99999, 0.00001, 0.33333, 0.66667, 0.1234, 0.12341, 0.12349,
    0.45675, 0.45685, 0.00625, 0.01875,
]  # fmt: skip


def _boxes() -> list[list[float]]:
    rng = random.Random(20261117)
    boxes = [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]
    boxes.extend(EDGES[i : i + 4] for i in range(len(EDGES) - 3))
    boxes.extend(
        [(2 * k + 1) / 20000, (2 * k + 3) / 20000, 1 - (2 * k + 1) / 20000, 1.0] for k in range(40)
    )
    for _ in range(60):
        x1, y1 = rng.random() * 0.8, rng.random() * 0.8
        boxes.append([x1, y1, x1 + rng.random() * 0.2, y1 + rng.random() * 0.2])
    return boxes


def _variants() -> list[dict[str, Any]]:
    pads = [0.0, 0.1, 0.25, 0.6, 1.0, 1.5, 2.0, 0.05, 0.3333333333333333]
    sides = [0, 32, 64, 320, 1024, 2048, 4096]
    out = [{'pad': 0.0, 'min_side': 0, 'max_side': 0}]
    for pad in pads:
        for min_side, max_side in [(0, 0), (0, 1024), (320, 0), (320, 1024), (32, 64)]:
            out.append({'pad': pad, 'min_side': min_side, 'max_side': max_side})
    out.extend({'pad': 0.6, 'min_side': side, 'max_side': 4096} for side in sides)
    out.append({'pad': 0.6, 'min_side': 4096, 'max_side': 8192})
    out.extend({'pad': pad, 'min_side': 0, 'max_side': 8192} for pad in (0.0, 0.6))
    return out


def _detected_frames() -> list[tuple[tuple[int, int], list[float]]]:
    """Frame sizes with the detector's float pixel box, as ingest stores it (never whole pixels)."""
    rng = random.Random(20261118)
    frames = [
        ((4032, 3024), [1234.37, 567.81, 2480.22, 1990.64]),
        ((1000, 750), [-3.25, 10.5, 1003.75, 749.5]),
        ((640, 480), [0.4999, 0.5001, 639.5, 479.9999]),
    ]
    for _ in range(40):
        w, h = rng.randrange(200, 6000), rng.randrange(200, 4500)
        x1, y1 = rng.random() * w * 0.8, rng.random() * h * 0.8
        frames.append(((w, h), [x1, y1, x1 + rng.random() * w * 0.2, y1 + rng.random() * h * 0.2]))
    return frames


def _preview_boxes() -> list[list[float]]:
    """Boxes with an area, inside the photo and past its edges, and tiny ones: the places where a
    box's pixels are clamped. A box with no area is refused before any geometry."""
    rng = random.Random(20261119)
    boxes = [
        [0.0, 0.0, 1.0, 1.0], [0.9999, 0.0, 1.0, 1.0], [0.501, 0.5, 0.502, 0.6],
        [1.0, 0.2, 1.4, 0.6], [0.2, 1.0, 0.6, 1.2], [-0.3, -0.2, 0.0005, 0.0005],
        [-0.5, -0.5, 1.5, 1.5], [0.99999, 0.99999, 1.0, 1.0], [0.0, 0.0, 0.00001, 0.00001],
        [0.125, 0.125, 0.8750004, 0.8750006], [0.3, 0.3, 0.5, 0.5],
    ]  # fmt: skip
    for _ in range(40):
        x1, y1 = rng.random() * 1.1 - 0.05, rng.random() * 1.1 - 0.05
        boxes.append([x1, y1, x1 + rng.random() * 0.3 + 1e-4, y1 + rng.random() * 0.3 + 1e-4])
    return boxes


def _previews() -> list[dict[str, Any]]:
    """Crop previews: a box, the photo's size and the padding, with the pixel rectangle that is cut."""
    from src.domain.preview_geometry import padded_pixel_box

    rng = random.Random(20261120)
    sizes = [(200, 100), (100, 100), (4032, 3024), (1, 1), (7, 5), (640, 480)]
    sizes += [(rng.randrange(1, 3000), rng.randrange(1, 3000)) for _ in range(6)]
    pads = [0.0, 0.1, 0.5, 0.6, 1.0, 2.0, 0.3333333333333333]
    out = []
    for i, box in enumerate(_preview_boxes()):
        for size in (sizes[i % len(sizes)], sizes[(i * 7 + 3) % len(sizes)]):
            pad = pads[(i + size[0]) % len(pads)]
            context, _inner = padded_pixel_box(box, *size, pad)
            out.append({'box': box, 'size': list(size), 'pad': pad, 'context': list(context)})
    return out


def render() -> str:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.domain import derived_keys as dk
    from src.domain.storage_keys import crop_key, make_key, raw_preview_key, rust_key
    from src.services.detection.geometry import bbox_norm

    boxes = _boxes()
    variants = _variants()
    cases: dict[str, Any] = {
        'generated_by': SCRIPT,
        'sources': SOURCES,
        'box_ids': [
            {'box': b, 'text': ':'.join(f'{v:.4f}' for v in b), 'box_id': dk.box_id(b)}
            for b in boxes
        ],
        'variants': [{**v, 'variant': dk.variant(**v)} for v in variants],
        'crop_names': [
            {'box': b, **v, 'name': dk.crop_name(b, **v)}
            for b, v in zip(boxes[::2], variants * 4, strict=False)
        ],
        'detected_crops': [
            {
                'size': list(size),
                'frame_box': box,
                'bbox_norm': (norm := bbox_norm((box[0], box[1], box[2], box[3]), *size)),
                'name': dk.crop_name(norm, 0.0, 0, 0),
            }
            for size, box in _detected_frames()
        ],
        'previews': _previews(),
        'renditions': [
            {
                'name': r.name,
                'long_side': r.long_side,
                'quality': r.quality,
                'file_name': dk.rendition_file_name(r.name),
            }
            for r in dk.RENDITIONS
        ],
        'jpeg_classes': [c._asdict() for c in dk.JPEG_CLASSES],
        'keys': [],
        'raw_previews': [],
    }
    for project_key in (1, 12, 987654321):
        for sha in RAW_SHAS:
            python = raw_preview_key(project_key, sha)
            cases['raw_previews'].append(
                {
                    'project_key': project_key,
                    'sha256': sha,
                    'path': dk.raw_preview_path(sha),
                    'rust_key': rust_key(python),
                    'python_key': python,
                }
            )
        for box, v in zip(boxes[:3], variants[:3], strict=True):
            name = dk.crop_name(box, **v)
            python = crop_key(project_key, IMAGE, name)
            cases['keys'].append(
                {
                    'project_key': project_key,
                    'image_id': IMAGE,
                    'kind': dk.CROPS,
                    'name': name,
                    'rust_key': rust_key(python),
                    'python_key': python,
                }
            )
        for r in dk.RENDITIONS:
            file_name = dk.rendition_file_name(r.name)
            python = make_key(
                'store', *dk.derived_dir(project_key).split('/'), dk.THUMBS, IMAGE, file_name
            )
            cases['keys'].append(
                {
                    'project_key': project_key,
                    'image_id': IMAGE,
                    'kind': dk.THUMBS,
                    'name': file_name,
                    'rust_key': rust_key(python),
                    'python_key': python,
                }
            )
    return json.dumps(cases, indent=2, sort_keys=True) + '\n'


def main(argv: list[str] | None = None) -> int:
    # the sibling module is found at run time, not by mypy: the annotation types its answer
    status: int = run(argv, doc=__doc__, script=SCRIPT, out=OUT, render=render)
    return status


if __name__ == '__main__':
    raise SystemExit(main())
