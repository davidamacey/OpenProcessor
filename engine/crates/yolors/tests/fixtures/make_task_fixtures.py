#!/usr/bin/env python3
"""Writes the committed synthetic fixtures of the oriented-box, classification, segmentation and pose models
of `yolors`: a tiny YOLO26 and a tiny YOLO11 model of each task, random weights (never real weights), converted and
verified by the converter itself (`export/weights/yolo.py`, which also reads the live graph into
`model.json`'s `spec`), with PyTorch's output at every layer, the raw head and the served answer.

    .venv/bin/python make_task_fixtures.py [--out DIR] [--only NAME ...]

For each of `tiny_obb26`, `tiny_obb11`, `tiny_cls26`, `tiny_cls11`, `tiny_seg26`, `tiny_seg11`, `tiny_pose26`,
`tiny_pose11`, `tiny_detect11` (the YOLO11 detector, whose rows are `NMSModel`'s, the oracle of kernel K10),
`tiny_detect8` (YOLOv8) and `tiny_detect5u` (YOLOv5u, the anchor-free form with `C3` blocks and a 6 x 6 stem), and
their P6 forms `tiny_detect8_p6` (`yolov8-p6.yaml`, `C2` blocks in the neck) and `tiny_detect5u_p6` (`yolov5-p6.yaml`):
a fourth level at stride 64, a 1 x 1 map at 64 px:

- ``model.safetensors`` and ``model.json``: batch norm folded, the head's own branch names;
- ``golden.safetensors``: the uint8 input ``small/input`` (2 x 3 x 64 x 64, as floats), the output of every
  layer ``small/layer.N``, the raw head (``small/head.boxes``, ``small/head.logits``, and for an oriented
  box ``small/head.angle``) and ``small/rows``, what the model serves: oriented rows ``[2, 84, 7]`` (the
  one-to-one head keeps 84 of its 300, the NMS recipe's leading 84 of 300 zero-padded rows) or a
  classifier's probabilities ``[2, nc]``; a segmentation model adds ``small/head.coeffs``, ``small/head.protos``
  and ``small/masks`` (Ultralytics' ``process_mask(upsample=True)`` of the 8 leading rows of each image, 0 or 1,
  ``scripts/native_parity/oracle_yolo_task.py``), a pose model ``small/head.kpts`` (raw keypoints) and the decoded
  ones in the rows;
- ``meta.json``: task, family, scale and the number of rows that hold detections.

The existing fixtures (`make_fixtures.py`) are not touched: these use their own seeds.

Docs read: Ultralytics 8.4.220 ``nn/modules/head.py`` (`OBB`, `OBB26`, `Classify`), ``nn/tasks.py``
(`OBBModel`, `ClassificationModel`), ``utils/nms.py``; safetensors 0.8.0 ``safetensors.torch.save_file``.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import ultralytics
import yaml
from make_fixtures import converter, randomise
from safetensors.torch import save_file
from ultralytics.nn.tasks import (
    ClassificationModel,
    DetectionModel,
    OBBModel,
    PoseModel,
    SegmentationModel,
)


SEED = 20261209
SCALE = [0.5, 0.03125, 1024]
SIZE = 64
MASK_ROWS = 8  # leading rows whose masks are goldens

CASES = [
    # name, yaml, model class, task, classes, family
    ('tiny_obb26', '26/yolo26-obb.yaml', OBBModel, 'obb', 3, 'yolo26'),
    ('tiny_obb11', '11/yolo11-obb.yaml', OBBModel, 'obb', 3, 'yolo11'),
    ('tiny_cls26', '26/yolo26-cls.yaml', ClassificationModel, 'classify', 5, 'yolo26'),
    ('tiny_cls11', '11/yolo11-cls.yaml', ClassificationModel, 'classify', 5, 'yolo11'),
    ('tiny_seg26', '26/yolo26-seg.yaml', SegmentationModel, 'segment', 3, 'yolo26'),
    ('tiny_seg11', '11/yolo11-seg.yaml', SegmentationModel, 'segment', 3, 'yolo11'),
    ('tiny_pose26', '26/yolo26-pose.yaml', PoseModel, 'pose', 2, 'yolo26'),
    ('tiny_pose11', '11/yolo11-pose.yaml', PoseModel, 'pose', 2, 'yolo11'),
    ('tiny_detect11', '11/yolo11.yaml', DetectionModel, 'detect', 3, 'yolo11'),
    ('tiny_detect8', 'v8/yolov8.yaml', DetectionModel, 'detect', 3, 'yolov8'),
    ('tiny_detect5u', 'v5/yolov5.yaml', DetectionModel, 'detect', 3, 'yolov5'),
    ('tiny_detect8_p6', 'v8/yolov8-p6.yaml', DetectionModel, 'detect', 3, 'yolov8-p6'),
    ('tiny_detect5u_p6', 'v5/yolov5-p6.yaml', DetectionModel, 'detect', 3, 'yolov5-p6'),
]
KPT_SHAPES = {
    'yolo26': (5, 3),
    'yolo11': (4, 2),
}  # the two forms of keypoint (with and without visibility)


def build(case: tuple, gen: torch.Generator):
    _, cfg_file, kind, task, nc, family = case
    path = Path(ultralytics.__file__).parent / 'cfg/models' / cfg_file
    with path.open() as handle:
        cfg = yaml.safe_load(handle)
    cfg['scales']['t'] = SCALE
    cfg['scale'] = 't'
    cfg['nc'] = nc
    suffix = {'obb': '-obb', 'classify': '-cls', 'segment': '-seg', 'pose': '-pose', 'detect': ''}[
        task
    ]
    base, p6 = family.removesuffix('-p6'), '-p6' if family.endswith('-p6') else ''
    cfg['yaml_file'] = f'{base}t{suffix}{p6}.yaml'
    extra = {'data_kpt_shape': KPT_SHAPES[family]} if task == 'pose' else {}
    model = kind(copy.deepcopy(cfg), ch=3, nc=nc, verbose=False, **extra)
    model.names = {i: f'class_{i}' for i in range(nc)}
    model.task = task
    randomise(model, gen)
    # Raw angles and logits spread so the angle forms, the score floor and the suppression all matter.
    head = model.model[-1]
    if getattr(head, 'reg_max', 1) > 1:  # the integral weights are the fixed ramp 0..reg_max-1
        head.dfl.conv.weight.data = torch.arange(head.reg_max, dtype=torch.float32).view(
            1, head.reg_max, 1, 1
        )
    if task == 'obb':
        for name in ('cv4', 'one2one_cv4'):
            for seq in getattr(head, name, None) or ():
                seq[-1].bias.data = torch.randn(seq[-1].bias.shape, generator=gen) * 1.5
                seq[-1].weight.data *= 4.0
        for name in ('cv3', 'one2one_cv3'):
            for seq in getattr(head, name, None) or ():
                seq[-1].bias.data = torch.randn(seq[-1].bias.shape, generator=gen) * 0.5 - 0.3
    if task in ('segment', 'pose', 'detect'):
        # Positive side distances (boxes with an inside to crop masks to), scores that cross the floor, raw
        # keypoints and coefficients spread enough for the decode forms and the masks to matter.
        for name in ('cv2', 'one2one_cv2'):
            for seq in getattr(head, name, None) or ():
                seq[-1].bias.data[:] = 3.0 if family == 'yolo26' else 2.0
        for name in ('cv3', 'one2one_cv3'):
            for seq in getattr(head, name, None) or ():
                seq[-1].bias.data = torch.randn(seq[-1].bias.shape, generator=gen) * 0.5 - 0.3
        for name in ('cv4', 'one2one_cv4', 'cv4_kpts', 'one2one_cv4_kpts'):
            for seq in getattr(head, name, None) or ():
                last = seq[-1] if isinstance(seq, torch.nn.Sequential) else seq
                if not isinstance(
                    last, torch.nn.Conv2d
                ):  # Pose26's trunk ends in a Conv, its kpts conv is apart
                    continue
                last.bias.data = torch.randn(last.bias.shape, generator=gen) * 1.0
                last.weight.data *= 2.0
    if family == 'yolo26' and task != 'classify':
        head.end2end = True
    return model.train(False)


def golden_input() -> torch.Tensor:
    g = torch.Generator().manual_seed(SEED + 1)
    return torch.randint(0, 256, (2, 3, SIZE, SIZE), generator=g, dtype=torch.uint8)


def write(out: Path, case: tuple, model) -> None:
    common, yolo, yolo_spec = converter()
    from scripts.native_parity import oracle_yolo_task

    name, task = case[0], case[3]
    out.mkdir(parents=True, exist_ok=True)
    spec, tensors = yolo_spec.describe_model(model, SIZE)
    anchors = sum((SIZE // int(s)) ** 2 for s in model.stride.tolist())
    images = golden_input().float()
    runs = [
        yolo._torch_reference(model, spec, (images[i : i + 1] / 255.0).numpy()) for i in range(2)
    ]
    golden: dict[str, torch.Tensor] = {'small/input': images}
    for key in runs[0]:
        stacked = np.concatenate([r[key] for r in runs], axis=0).astype(np.float32)
        if key == 'output':
            golden['small/rows'] = torch.from_numpy(
                stacked if task == 'classify' else stacked[:, :anchors]
            )
        else:
            golden[f'small/{key.replace("model.", "layer.")}'] = torch.from_numpy(stacked)
    if task == 'segment':
        golden['small/masks'] = torch.from_numpy(
            np.concatenate(
                [
                    oracle_yolo_task.task_arrays(
                        model, spec, (images[i : i + 1] / 255.0).numpy(), MASK_ROWS
                    )['masks']
                    for i in range(2)
                ]
            ).astype(np.float32)
        )
    save_file({k: v.contiguous() for k, v in golden.items()}, str(out / 'golden.safetensors'))
    src = yolo.Loaded(
        spec=spec,
        tensors=tensors,
        class_names=yolo_spec.class_names(model),
        source=common.SourceEntry(
            name='synthetic fixture, random weights',
            url='https://example.invalid/none',
            sha256='0' * 64,
        ),
        imgsz=SIZE,
        scale=spec['scale'],
        family=spec['family'],
        task=task,
        model=model,
    )
    yolo.convert(src, out, name)
    lit = {f'synthetic{i}': (images[i : i + 1] / 255.0).numpy() for i in range(2)}
    yolo.verify(out, src, name, 1, lit)
    rows = golden['small/rows']
    detections = 0 if task == 'classify' else int((rows[..., 4] > 0).sum(dim=1).min())
    meta = {
        'task': task,
        'family': case[5],
        'scale': 't',
        'classes': case[4],
        'min_rows_with_detections': detections,
    }
    (out / 'meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')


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
    for n, case in enumerate(CASES):
        if args.only and case[0] not in args.only:
            continue
        gen = torch.Generator().manual_seed(SEED + 100 * n)
        torch.manual_seed(SEED + n)
        write(args.out / case[0], case, build(case, gen))


if __name__ == '__main__':
    main()
