#!/usr/bin/env python3
"""Writes the committed synthetic fixtures of the original-YOLOv5 detector of `yolors` (`tiny_detect_v5`, and
`tiny_detect_v5_focus` with the v5.0 stem and pyramid pooling, `tiny_detect_v5_p6` with the fourth level of
`yolov5s6.pt`'s graph, a 1 x 1 map at stride 64): a tiny model in the pickle layout of the
ultralytics/yolov5 repository (built by `tests/export/yolov5_tiny.py` without that repository's code), random
weights, converted and verified by the converter itself (`export/weights/yolo.py`, which reads the checkpoint
through the restricted loader of `weights/yolov5_pt.py`).

    .venv/bin/python make_yolov5_fixture.py [--out DIR] [--only NAME ...]

Each folder holds ``model.safetensors`` and ``model.json`` and ``golden.safetensors``: the uint8 input
``small/input`` (2 x 3 x 64 x 64, as floats), the output of every layer ``small/layer.N`` (NCHW), the decoded boxes
``small/head.boxes`` (``[2, 252, 4]``, xyxy pixels; 255 with a P6 level) and scores ``small/head.scores``
(``[2, 252, 3]``, objectness times class) in the repository's order (level, anchor, row, column), and ``small/rows``,
what the product serves (``[2, 252, 6]``). Docs read: yolov5 v7.0 ``models/yolo.py`` ``Detect.forward``, ``utils/general.py``
``non_max_suppression``; safetensors 0.8.0 ``safetensors.torch.save_file``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parents[5]
for _dir in (ROOT, ROOT / 'export', ROOT / 'tests' / 'export'):
    sys.path.insert(0, str(_dir))


SEED = 20261210
SEEDS = {'tiny_detect_v5_p6': 2}  # the weights' seed of a fixture, where one is not the default
SIZE = 64


def write(out: Path, name: str, **kwargs: bool | str | int) -> None:
    from weights import yolo, yolov5_pt
    from yolov5_tiny import TINY, save, synthetic

    # the fixture's scale `t` is no scale of the family: the converter knows it for this run only
    yolov5_pt._MULTIPLES[(round(TINY[0], 2), round(TINY[1], 2))] = 't'

    out.mkdir(parents=True, exist_ok=True)
    _, ckpt = synthetic(**kwargs)
    with tempfile.TemporaryDirectory() as tmp:
        src = yolo.load_pt(save(ckpt, Path(tmp) / 'yolov5n.pt'), 'https://example.invalid/none')
    g = torch.Generator().manual_seed(SEED + 1)
    images = torch.randint(0, 256, (2, 3, SIZE, SIZE), generator=g, dtype=torch.uint8).float()
    runs = [src.torch_reference((images[i : i + 1] / 255.0).numpy()) for i in range(2)]
    head = src.spec['layers'][-1]['attrs']
    anchors = sum((SIZE // s) ** 2 for s in head['strides']) * head['na']
    golden: dict[str, torch.Tensor] = {'small/input': images}
    for key in runs[0]:
        stacked = np.concatenate([r[key] for r in runs], axis=0).astype(np.float32)
        if key == 'output':
            golden['small/rows'] = torch.from_numpy(stacked[:, :anchors])
        else:
            golden[f'small/{key.replace("model.", "layer.")}'] = torch.from_numpy(stacked)
    save_file({k: v.contiguous() for k, v in golden.items()}, str(out / 'golden.safetensors'))
    yolo.convert(src, out, name)
    lit = {f'synthetic{i}': (images[i : i + 1] / 255.0).numpy() for i in range(2)}
    yolo.verify(out, src, name, 1, lit)
    found = int((golden['small/rows'][..., 4] > 0).sum(dim=1).min())
    print(f'{name}: {found} rows with detections in the emptier image')


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument(
        '--only',
        nargs='*',
        default=[],
        help='write only these fixtures (the others stay as committed)',
    )
    args = ap.parse_args()
    cases: dict[str, dict[str, bool | str | int]] = {
        'tiny_detect_v5': {},
        'tiny_detect_v5_focus': {'focus': True, 'spp': True},
        'tiny_detect_v5_p6': {'p6': True, 'scale': 't', 'seed': SEEDS['tiny_detect_v5_p6']},
    }
    for name, kwargs in cases.items():
        if not args.only or name in args.only:
            write(args.out / name, name, **kwargs)


if __name__ == '__main__':
    main()
