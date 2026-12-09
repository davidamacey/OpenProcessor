#!/usr/bin/env python3
"""The frozen FP32 golden: ONNX Runtime CPU on the exact ONNX a TensorRT plan is built from.

    oracle_ort.py --model models/yolo26n/1/model.onnx --inputs ref/coco_va_200.npz \\
        --input-map images=images --extra-output /model.10/Add_output_0 --out golden/yolo26n.npz

Session policy (plan section 7, rung 3): ``CPUExecutionProvider`` only, ``intra_op_num_threads=1``,
``inter_op_num_threads=1``, sequential execution and ``GraphOptimizationLevel.ORT_DISABLE_ALL``, so
the run does not depend on the host's core count or on fusions. ``--extra-output`` (repeatable)
adds a tensor name as a graph output, the module cut points of the per-stage comparison. The output
file is written byte-deterministically; ``<out>.run.json`` records versions, the policy and the
sha256 of model and inputs (the timing-free run record).

onnxruntime and onnx are imported only when a run starts, so ``--help`` and the unit tests do not
need them. Owed to wave 1: the real run on the export image's ONNX files.
"""

from __future__ import annotations

import argparse
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.native_parity._common import GateInputError, load_npz, save_npz, write_json
from src.utils.http_download import sha256_file


def make_session_options() -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return opts


def model_with_extra_outputs(model_path: Path, extra: list[str]) -> bytes:
    """The model bytes with each ``extra`` tensor name added as a graph output."""
    import onnx

    model = onnx.load(str(model_path))
    have = {o.name for o in model.graph.output}
    known = {out for node in model.graph.node for out in node.output}
    for name in extra:
        if name not in known:
            raise GateInputError(f'--extra-output {name!r} is not a node output of the model')
        if name not in have:
            model.graph.output.append(onnx.helper.make_empty_tensor_value_info(name))
    return model.SerializeToString()


def run_model(
    model_path: Path,
    feeds: dict[str, np.ndarray],
    extra_outputs: list[str],
    batch: int | None = None,
) -> dict[str, np.ndarray]:
    """Run ``feeds`` (first axis = rows) through the model; ``batch`` rows at a time (None = all)."""
    import onnxruntime as ort

    if not feeds:
        raise GateInputError('no inputs to feed')
    rows = {len(v) for v in feeds.values()}
    if len(rows) != 1:
        raise GateInputError(f'inputs disagree on the row count: {sorted(rows)}')
    total = rows.pop()
    step = batch or total
    payload = (
        model_with_extra_outputs(model_path, extra_outputs) if extra_outputs else str(model_path)
    )
    session = ort.InferenceSession(
        payload, make_session_options(), providers=['CPUExecutionProvider']
    )
    names = [o.name for o in session.get_outputs()]
    chunks: dict[str, list[np.ndarray]] = {n: [] for n in names}
    for start in range(0, total, step):
        got = session.run(names, {k: v[start : start + step] for k, v in feeds.items()})
        for name, value in zip(names, got, strict=True):
            chunks[name].append(np.asarray(value))
    return {n: np.concatenate(parts) for n, parts in chunks.items()}


def family_cut_points(family: str, model_path: Path) -> dict[str, str]:
    """``{cut name: graph tensor}`` of a model family's modules (``yolo``: ``model.<i>`` per layer)."""
    if family != 'yolo':
        raise GateInputError(f'unknown --family {family!r} (yolo)')
    export_dir = str(_REPO_ROOT / 'export')
    if export_dir not in sys.path:
        sys.path.insert(0, export_dir)
    import onnx
    from weights import yolo_onnx
    from weights.common import ConversionError

    model = onnx.load(str(model_path), load_external_data=False)
    try:
        return yolo_onnx.cut_points(model, yolo_onnx.layers_before_head(model))
    except ConversionError as exc:
        raise GateInputError(str(exc)) from exc


def parse_input_map(items: list[str]) -> dict[str, str]:
    mapping = {}
    for item in items:
        graph_name, sep, array_name = item.partition('=')
        if not sep or not graph_name or not array_name:
            raise GateInputError(f'--input-map wants GRAPH_INPUT=ARRAY_NAME, got {item!r}')
        mapping[graph_name] = array_name
    return mapping


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--inputs', required=True, type=Path, help='.npz of captured inputs')
    parser.add_argument(
        '--input-map',
        action='append',
        default=[],
        metavar='GRAPH_INPUT=ARRAY',
        help='repeatable; required unless --family names the input',
    )
    parser.add_argument('--extra-output', action='append', default=[], metavar='TENSOR')
    parser.add_argument(
        '--family',
        choices=('yolo',),
        help="add the family's module cut points as outputs named model.<i> (yolo reads images=images)",
    )
    parser.add_argument('--batch', type=int, help='rows per call (the BI-1 batch run); default all')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        arrays = load_npz(args.inputs)
        feeds = {}
        cuts = family_cut_points(args.family, args.model) if args.family else {}
        input_map = args.input_map or (['images=images'] if args.family else [])
        if not input_map:
            raise GateInputError('--input-map is required without --family')
        extra = [*args.extra_output, *cuts.values()]
        for graph_name, array_name in parse_input_map(input_map).items():
            if array_name not in arrays:
                raise GateInputError(f'{args.inputs} has no array {array_name!r}')
            feeds[graph_name] = arrays[array_name]
        outputs = run_model(args.model, feeds, extra, args.batch)
    except GateInputError as exc:
        print(f'INPUT ERROR: {exc}', file=sys.stderr)
        return 2
    names = {tensor: cut for cut, tensor in cuts.items()}
    outputs = {names.get(k, k): v for k, v in outputs.items()}
    save_npz(args.out, outputs)
    write_json(
        args.out.with_name(args.out.name + '.run.json'),
        {
            'oracle': 'onnxruntime-cpu-fp32',
            'onnxruntime': metadata.version('onnxruntime'),
            'onnx': metadata.version('onnx'),
            'intra_op_num_threads': 1,
            'graph_optimization_level': 'ORT_DISABLE_ALL',
            'model_sha256': sha256_file(args.model),
            'inputs_sha256': sha256_file(args.inputs),
            'family': args.family,
            'extra_outputs': extra,
            'batch': args.batch,
            'output_names': sorted(outputs),
        },
    )
    print(f'wrote {len(outputs)} outputs to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
