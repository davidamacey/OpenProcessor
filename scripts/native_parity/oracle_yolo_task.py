#!/usr/bin/env python3
"""The Ultralytics oracle of the models beside detection: segmentation, pose, oriented boxes and classify (plan
section 7).

    oracle_yolo_task.py --model models/yolo26n-seg.pt --inputs ref/coco_va_200.npz --input-name images \\
        --max-masks 16 --out golden/yolo26n-seg.npz

The model is read through the converter's restricted loader (``export/weights/yolo.py``, ``load_pt``), so the
graph is the one the converter verified; the run is FP32 on the CPU, one image at a time. Per task the file
holds, for ``N`` images of the input array (float32, ``[N, 3, H, W]``, 0 to 1):

- ``rows`` ``[N, K, 6 + extra]``: what the served model answers (``[x1, y1, x2, y2, score, class, extras..]``,
  boxes in input pixels), zero padded for the one-to-many head;
- segment: ``protos`` ``[N, nm, h, w]`` and ``masks`` ``uint8`` ``[N, max_masks, H, W]``, Ultralytics'
  ``utils.ops.process_mask(protos, coefficients, boxes, (H, W), upsample=True)`` of the leading rows whose score
  is above zero (the rest zero), the masks the predictor builds;
- pose: ``keypoints`` ``[N, K, count, dims]``, the decoded keypoints of every row (``Pose.kpts_decode``), with
  visibility last when ``dims`` is 3;
- obb: ``rows`` only, ``[N, K, 7]`` (``[x, y, w, h, score, class, angle]``, the angle in radians as the head gives
  it);
- classify: ``rows`` only, ``[N, classes]``, the softmax probabilities.

torch and ultralytics are imported only when a run starts. Owed to wave 1: the runs on the real
models.
"""

from __future__ import annotations

import argparse
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
for _dir in (_REPO_ROOT, _REPO_ROOT / 'export'):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from scripts.native_parity._common import GateInputError, load_npz, save_npz, write_json
from src.utils.http_download import sha256_file


TASKS = ('segment', 'pose', 'obb', 'classify')


def task_arrays(
    model: Any, spec: dict[str, Any], image: np.ndarray, max_masks: int
) -> dict[str, np.ndarray]:
    """The oracle arrays of one image (``[1, 3, H, W]``, 0 to 1) of a loaded model of one of ``TASKS``."""
    import torch
    from ultralytics.utils.ops import process_mask
    from weights import yolo

    head = spec['layers'][-1]
    ref = yolo._torch_reference(model, spec, image)
    rows = ref['output']
    out = {'rows': rows}
    if head['type'] in ('Segment', 'Segment26'):
        protos = ref['head.protos']
        size = image.shape[2:]
        count = min(max_masks, int((rows[0, :, 4] > 0).sum()))
        masks = np.zeros((1, max_masks, *size), dtype=np.uint8)
        if count:
            masks[0, :count] = process_mask(
                torch.from_numpy(protos[0]),
                torch.from_numpy(rows[0, :count, 6:].copy()),
                torch.from_numpy(rows[0, :count, :4].copy()),
                size,
                upsample=True,
            ).numpy()
        out.update(protos=protos, masks=masks)
    elif head['type'] in ('Pose', 'Pose26'):
        kpts, dims = head['attrs']['kpt_shape']
        out['keypoints'] = rows[..., 6:].reshape(*rows.shape[:2], kpts, dims)
    elif head['type'] not in ('OBB', 'OBB26', 'Classify'):  # their rows are the whole answer
        raise GateInputError(f'the head {head["type"]} belongs to none of {", ".join(TASKS)}')
    return out


def run_oracle(model_path: Path, images: np.ndarray, max_masks: int) -> dict[str, np.ndarray]:
    """The oracle arrays of ``images`` (``[N, 3, H, W]``) under the model at ``model_path``."""
    import torch
    from weights import yolo

    torch.set_num_threads(1)
    src = yolo.load_pt(model_path, 'unknown:oracle')
    if src.task not in TASKS:
        raise GateInputError(
            f'{model_path}: a {src.task} model; the oracle serves {", ".join(TASKS)}'
        )
    per_image = [
        task_arrays(src.model, src.spec, images[i : i + 1].astype(np.float32), max_masks)
        for i in range(len(images))
    ]
    return {key: np.concatenate([a[key] for a in per_image]) for key in per_image[0]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', required=True, type=Path, help='an Ultralytics .pt checkpoint')
    parser.add_argument('--inputs', required=True, type=Path, help='.npz with the images')
    parser.add_argument('--input-name', default='images', help='array of --inputs (default images)')
    parser.add_argument(
        '--max-masks', type=int, default=16, help='masks kept per image (default 16)'
    )
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        arrays = load_npz(args.inputs)
        if args.input_name not in arrays:
            raise GateInputError(f'{args.inputs} has no array {args.input_name!r}')
        images = arrays[args.input_name]
        if images.ndim != 4 or images.shape[1] != 3:
            raise GateInputError(f'{args.input_name} must be [N, 3, H, W], got {images.shape}')
        if args.max_masks < 1:
            raise GateInputError('--max-masks must be at least 1')
        outputs = run_oracle(args.model, images, args.max_masks)
    except GateInputError as exc:
        print(f'INPUT ERROR: {exc}', file=sys.stderr)
        return 2
    save_npz(args.out, outputs)
    write_json(
        args.out.with_name(args.out.name + '.run.json'),
        {
            'oracle': 'ultralytics-task-fp32',
            'ultralytics': metadata.version('ultralytics'),
            'threads': 1,
            'model_sha256': sha256_file(args.model),
            'inputs_sha256': sha256_file(args.inputs),
            'max_masks': args.max_masks,
            'output_names': sorted(outputs),
        },
    )
    print(f'wrote {len(outputs)} outputs to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
