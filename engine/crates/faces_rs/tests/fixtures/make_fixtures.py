#!/usr/bin/env python3
"""Write the synthetic fixtures of the face tests (card P4.2): a tiny detector and a tiny recogniser, and ONNX
Runtime's tensors on them.

    .venv/bin/python engine/crates/faces_rs/tests/fixtures/make_fixtures.py

The models are tiny graphs with the node order, operators and attributes of the published exports
(``tests/export/face_tiny.py``: random weights, never a real checkpoint): SCRFD at 64 x 64 and ArcFace at
32 x 32. The converters (``export/weights/{scrfd,arcface}.py``) write ``tiny_scrfd/`` and ``tiny_arcface/``
(``model.safetensors`` and ``model.json``, verified at 1e-4 against ONNX Runtime on the source graph);
``golden.safetensors`` holds the input images and, for each, ONNX Runtime's tensors on the source graph:
the stem, every block and the neck outputs of the detector with its nine head tensors
(``<image>/score_8`` ... ``<image>/kps_32``), the stem, every block and the embedding of the recogniser
(``<image>/output``).

The folders are regenerated, not edited: the Rust tests refuse a changed file by its digest.
"""

# ruff: noqa: E402
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for _dir in (ROOT / 'export', ROOT, ROOT / 'tests' / 'export'):
    sys.path.insert(0, str(_dir))

import face_tiny as tiny
import onnx
from weights import arcface, scrfd


URL = 'https://example.test/tiny.onnx'


def images(size: int) -> dict[str, np.ndarray]:
    """Three structured uint8 images ``[1, 3, size, size]``: two smooth ones and one of noise."""
    rng = np.random.default_rng(20261208)
    yy, xx = np.mgrid[0:size, 0:size]
    out = {}
    for i in range(2):
        planes = [
            127 + 120 * np.sin((xx + 3 * i) / (4.0 + c)) * np.cos((yy + i) / (5.0 + c))
            for c in range(3)
        ]
        out[f'img{i}'] = np.clip(np.stack(planes), 0, 255).astype(np.uint8)[None]
    out['img2'] = rng.integers(0, 256, (1, 3, size, size)).astype(np.uint8)
    return out


def write(folder: Path, golden: dict[str, np.ndarray]) -> None:
    save_file(
        {k: np.ascontiguousarray(v) for k, v in golden.items()}, str(folder / 'golden.safetensors')
    )


def make_scrfd(root: Path) -> None:
    folder = root / 'tiny_scrfd'
    shutil.rmtree(folder, ignore_errors=True)
    model = tiny.build_scrfd(batched=True)
    path = root / '.scrfd.onnx'
    onnx.save(model, str(path))
    src = scrfd.from_model(model, path, URL)
    imgs = images(64)
    scrfd.convert(src, folder, 'tiny-scrfd', 1)
    scrfd.verify(folder, src, 'tiny-scrfd', 1, imgs)
    golden: dict[str, np.ndarray] = {}
    for key, stages in scrfd._ort_stages(src, imgs).items():
        golden[f'{key}/input'] = imgs[key]
        golden.update({f'{key}/{stage}': value for stage, value in stages.items()})
    write(folder, golden)
    path.unlink()


def make_arcface(root: Path) -> None:
    folder = root / 'tiny_arcface'
    shutil.rmtree(folder, ignore_errors=True)
    model = tiny.build_arcface()
    path = root / '.arcface.onnx'
    onnx.save(model, str(path))
    src = arcface.from_model(model, path, URL)
    imgs = images(32)
    arcface.convert(src, folder, 'tiny-arcface', 1)
    arcface.verify(folder, src, 'tiny-arcface', 1, imgs)
    golden: dict[str, np.ndarray] = {}
    for key, stages in arcface._ort_stages(src, imgs).items():
        golden[f'{key}/input'] = imgs[key]
        golden.update({f'{key}/{stage}': value for stage, value in stages.items()})
    write(folder, golden)
    path.unlink()


if __name__ == '__main__':
    make_scrfd(HERE)
    make_arcface(HERE)
    print('wrote tiny_scrfd and tiny_arcface')
