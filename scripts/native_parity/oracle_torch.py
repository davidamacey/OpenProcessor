#!/usr/bin/env python3
"""PyTorch FP32 check of an export, where a checkpoint exists (plan section 7, rung 3).

    oracle_torch.py --factory export.pe_image_onnx_export:build_reference \\
        --inputs ref/coco_va_200.npz --input-map x=images --out golden/pe_torch.npz

``--factory`` is ``package.module:callable``; the callable takes no argument and returns a
``torch.nn.Module`` with its checkpoint loaded (the model card owns that code). The run is FP32 on
the CPU with one thread, TF32 off, evaluation mode and ``torch.inference_mode()``. A model returning a
tuple or dict writes one array per element (``out0``, ``out1``, ... or the dict keys).

torch is imported only when a run starts, so ``--help`` and the unit tests need no torch. Owed to
wave 1: the real runs, one per model that has a checkpoint.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.native_parity._common import GateInputError, load_npz, save_npz, write_json
from scripts.native_parity.oracle_ort import parse_input_map
from src.utils.http_download import sha256_file


def load_factory(spec: str) -> Any:
    module_name, sep, attr = spec.partition(':')
    if not sep or not module_name or not attr:
        raise GateInputError(f'--factory wants package.module:callable, got {spec!r}')
    try:
        return getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise GateInputError(f'--factory {spec!r} cannot be loaded: {exc}') from exc


def flatten_outputs(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return {str(k): v for k, v in result.items()}
    if isinstance(result, tuple | list):
        return {f'out{i}': v for i, v in enumerate(result)}
    return {'out0': result}


def run_module(
    module: Any, feeds: dict[str, np.ndarray], batch: int | None = None
) -> dict[str, np.ndarray]:
    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    module = module.float().cpu().train(False)
    total = {len(v) for v in feeds.values()}
    if len(total) != 1:
        raise GateInputError(f'inputs disagree on the row count: {sorted(total)}')
    n = total.pop()
    step = batch or n
    chunks: dict[str, list[np.ndarray]] = {}
    with torch.inference_mode():
        for start in range(0, n, step):
            kwargs = {k: torch.from_numpy(v[start : start + step]) for k, v in feeds.items()}
            kwargs = {k: (t.float() if t.is_floating_point() else t) for k, t in kwargs.items()}
            for name, value in flatten_outputs(module(**kwargs)).items():
                chunks.setdefault(name, []).append(value.detach().cpu().numpy())
    return {k: np.concatenate(v) for k, v in chunks.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--factory', required=True)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument(
        '--input-map',
        action='append',
        default=[],
        required=True,
        metavar='FORWARD_ARG=ARRAY',
        help='repeatable',
    )
    parser.add_argument('--batch', type=int)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        module = load_factory(args.factory)()
        arrays = load_npz(args.inputs)
        feeds = {}
        for arg_name, array_name in parse_input_map(args.input_map).items():
            if array_name not in arrays:
                raise GateInputError(f'{args.inputs} has no array {array_name!r}')
            feeds[arg_name] = arrays[array_name]
        outputs = run_module(module, feeds, args.batch)
    except GateInputError as exc:
        print(f'INPUT ERROR: {exc}', file=sys.stderr)
        return 2
    import torch

    save_npz(args.out, outputs)
    write_json(
        args.out.with_name(args.out.name + '.run.json'),
        {
            'oracle': 'torch-cpu-fp32',
            'torch': torch.__version__,
            'threads': 1,
            'tf32': False,
            'factory': args.factory,
            'inputs_sha256': sha256_file(args.inputs),
            'output_names': sorted(outputs),
        },
    )
    print(f'wrote {len(outputs)} outputs to {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
