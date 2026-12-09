#!/usr/bin/env python3
"""Write the synthetic fixtures of the OCR tests (card P4.3): two tiny networks and ONNX Runtime's outputs.

    .venv/bin/python engine/crates/ppocr_rs/tests/fixtures/make_fixtures.py

The models are tiny graphs with the operators and constants of the PP-OCRv6 medium exports
(``tests/export/ppocr_tiny.py``: random weights, never a real checkpoint): the detector has 7 blocks over 4
feature levels with a neck of 16, 8 and 4 channels; the recogniser 5 blocks, 2 transformer layers of 2 heads
and 10 classes. The converter (``export/weights/ppocr.py``) writes ``tiny_det/`` and ``tiny_rec/``
(``model.safetensors``, ``model.json``, verified at 1e-4 against ONNX Runtime); ``golden.safetensors`` of each
holds the ``uint8`` inputs of several shapes (the detector at 64 x 96, 32 x 32 and 96 x 64; the recogniser at
widths 72, 75 and 48, an odd one among them) and ONNX Runtime's tensor at every stage the converter names.

The folders are regenerated, not edited: the Rust tests refuse a changed file by its digest.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from safetensors.numpy import save_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for _dir in (ROOT / 'export', ROOT, ROOT / 'tests' / 'export'):
    sys.path.insert(0, str(_dir))

import ppocr_tiny as tiny
from weights import ppocr


NAMES = ('<blank>', *'abcdefgh', ' ')
CASES = {
    'det': {'a0': (64, 96, 1), 'a1': (64, 96, 2), 'b0': (32, 32, 3), 'c0': (96, 64, 4)},
    'rec': {'a0': (48, 72, 1), 'a1': (48, 72, 2), 'b0': (48, 75, 3), 'c0': (48, 48, 4)},
}


def build(kind: str) -> None:
    model = tiny.tiny_det() if kind == 'det' else tiny.tiny_rec()
    out = HERE / f'tiny_{kind}'
    if out.exists():
        shutil.rmtree(out)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f'tiny_{kind}.onnx'
        onnx.save(model, str(path))
        src = ppocr.from_model(
            kind, model, path, 'https://example.test/tiny.onnx', NAMES if kind == 'rec' else ()
        )
        ppocr.convert(src, out, f'tiny-{kind}', 1)
        done = ppocr.verify(out, src, f'tiny-{kind}', 1, ppocr.synthetic_inputs(kind))
        assert done.verification.passed
        inputs = {
            case: ppocr.synthetic_image((3, h, w), seed)
            for case, (h, w, seed) in CASES[kind].items()
        }
        stages = ppocr.ort_stages(src, inputs)
    golden: dict[str, np.ndarray] = {}
    for case, image in inputs.items():
        golden[f'{case}/input'] = image
        for stage, array in stages[case].items():
            golden[f'{case}/{stage}'] = np.ascontiguousarray(array, dtype=np.float32)
    save_file(golden, str(out / 'golden.safetensors'))


if __name__ == '__main__':
    for k in ('det', 'rec'):
        build(k)
