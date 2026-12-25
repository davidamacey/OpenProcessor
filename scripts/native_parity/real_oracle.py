#!/usr/bin/env python3
"""The FP32 references of the real-weights parity runs, over the files ``real_inputs.py`` writes (plan section 7, rung 3).

    real_oracle.py yolo --model yolo26s-seg.pt --input letterbox640 --out ref/yolo26s-seg.npz
    real_oracle.py onnx --model mobileclip2_s2_image_encoder.onnx --input squares256 \\
        --mean 0 0 0 --std 1 1 1 --out ref/mci.npz         # float graph: the uint8 prefix is added in front
    real_oracle.py onnx --model ppocrv6_det_medium.u8.onnx --input ocr_det_640x640 --out ref/det.npz
    real_oracle.py onnx --model cct_s_v2_global.onnx --input cropped_plates --nhwc --out ref/plate.npz   # uint8 NHWC graph
    real_oracle.py ids  --model pe_text_encoder.onnx --ids ids.npy --out ref/pe_text.npz

``--input`` is the base name of a ``<name>.u8`` and ``<name>.json`` pair (``real_inputs.py``). ``yolo`` reads the
checkpoint through the converter's restricted loader and writes, per image, ``rows`` ``[N, K, 6 + extra]``
(``x1 y1 x2 y2 score class ..``, input pixels, what the served model answers) plus ``masks`` (segmentation, the
first 16 rows) or ``keypoints`` (pose); an oriented-box model's rows are ``x y w h score class angle``, and a
classifier's ``rows`` are its probabilities ``[N, classes]``. ``onnx`` runs ONNX Runtime CPU FP32 under the rung-3 session policy of
``oracle_ort.py`` (one thread, no graph optimisation); a graph with a float input gets the same in-graph uint8
prefix the engine builds are made from (``src/utils/uint8_input.py``), so the engine and the oracle read the
same bytes. Outputs are written as ``out0``, ``out1`` .. in graph order.

torch, ultralytics and onnxruntime are imported only when a run starts.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
for _dir in (_REPO_ROOT, _REPO_ROOT / 'export'):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from scripts.native_parity._common import GateInputError, save_npz
from scripts.native_parity.oracle_ort import run_model


def read_planes(base: Path) -> np.ndarray:
    """``[N, 3, H, W]`` ``uint8`` of a ``real_inputs.py`` pair."""
    meta = json.loads(base.with_suffix('.json').read_text())
    raw = np.fromfile(base.with_suffix('.u8'), dtype=np.uint8)
    return raw.reshape(meta['n'], 3, meta['h'], meta['w'])


def yolo_arrays(model_path: Path, planes: np.ndarray, max_masks: int) -> dict[str, np.ndarray]:
    import torch
    from weights import yolo

    from scripts.native_parity import oracle_yolo_task

    torch.set_num_threads(1)
    src = yolo.load_pt(model_path, 'unknown:oracle')
    per_image = []
    for i in range(len(planes)):
        image = (planes[i : i + 1].astype(np.float32) / 255.0).astype(np.float32)
        if src.task in oracle_yolo_task.TASKS:
            per_image.append(oracle_yolo_task.task_arrays(src.model, src.spec, image, max_masks))
        elif src.task == 'detect':
            reference = (
                src.torch_reference(image)  # an original YOLOv5 checkpoint: its own forward
                if src.torch_reference is not None
                else yolo._torch_reference(src.model, src.spec, image)
            )
            per_image.append({'rows': reference['output']})
        else:
            raise GateInputError(
                f'{model_path}: a {src.task} model; the oracle serves detect, '
                f'{", ".join(oracle_yolo_task.TASKS)}'
            )
    return {key: np.concatenate([a[key] for a in per_image]) for key in per_image[0]}


def onnx_arrays(
    model_path: Path,
    planes: np.ndarray,
    mean: list[float] | None,
    std: list[float] | None,
    batch: int,
    nhwc: bool = False,
) -> dict[str, np.ndarray]:
    import onnx

    graph_input = onnx.load(str(model_path), load_external_data=False).graph.input[0]
    with tempfile.TemporaryDirectory() as tmp:
        path = model_path
        if graph_input.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
            from src.utils.uint8_input import add_uint8_input

            path = add_uint8_input(
                model_path,
                Path(tmp) / 'prefixed.onnx',
                mean=(mean[0], mean[1], mean[2]) if mean else None,
                std=(std[0], std[1], std[2]) if std else None,
            )
            graph_input = onnx.load(str(path), load_external_data=False).graph.input[0]
        fed = np.ascontiguousarray(planes.transpose(0, 2, 3, 1)) if nhwc else planes
        out = run_model(path, {graph_input.name: fed}, [], batch)
    return {f'out{i}': v for i, v in enumerate(out.values())}


def ids_arrays(model_path: Path, ids: np.ndarray, batch: int) -> dict[str, np.ndarray]:
    import onnx

    graph_input = onnx.load(str(model_path), load_external_data=False).graph.input[0]
    out = run_model(model_path, {graph_input.name: ids.astype(np.int64)}, [], batch)
    return {f'out{i}': v for i, v in enumerate(out.values())}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('yolo', 'onnx', 'ids'):
        p = sub.add_parser(name)
        p.add_argument('--model', required=True, type=Path)
        p.add_argument('--out', required=True, type=Path)
        if name == 'ids':
            p.add_argument('--ids', required=True, type=Path, help='a .npy of token ids [N, L]')
        else:
            p.add_argument(
                '--input', required=True, type=Path, help='base name of a real_inputs.py pair'
            )
        if name == 'yolo':
            p.add_argument('--max-masks', type=int, default=16)
        if name == 'onnx':
            p.add_argument('--mean', type=float, nargs=3)
            p.add_argument('--std', type=float, nargs=3)
            p.add_argument(
                '--nhwc',
                action='store_true',
                help='the graph takes rows of height, width, channels (the plate reader), the planes are turned',
            )
        if name != 'yolo':
            p.add_argument('--batch', type=int, default=8, help='rows per ORT call')
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == 'yolo':
            arrays = yolo_arrays(args.model, read_planes(args.input), args.max_masks)
        elif args.command == 'onnx':
            arrays = onnx_arrays(
                args.model, read_planes(args.input), args.mean, args.std, args.batch, args.nhwc
            )
        else:
            arrays = ids_arrays(args.model, np.load(args.ids), args.batch)
    except (GateInputError, OSError, KeyError) as exc:
        print(f'INPUT ERROR: {exc}', file=sys.stderr)
        return 2
    save_npz(args.out, arrays)
    print(f'wrote {sorted(arrays)} to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
