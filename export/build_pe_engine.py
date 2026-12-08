"""Build one dynamic-shape TensorRT plan from an ONNX graph, in the export image.

The installer's PE steps call this with the profile and workspace the engine is stamped with; the bench
stand-in tool leaves the workspace to ``trt_build_settings``. TensorRT's pip wheels carry no ``trtexec`` ("Pip wheels do not include
trtexec", TensorRT 11.5 installation page), so the build goes through Polygraphy 0.53.6's Python
API (``NetworkFromOnnxPath``, ``CreateConfig(profiles, memory_pool_limits)``,
``EngineBytesFromNetwork``) and the plan is installed by ``trt_utils.atomic_write_plan`` (validated,
then an atomic replace), so a failed build never leaves a half-written or missing ``model.plan``.

TF32 stays on, as it is in ``trtexec``: Polygraphy clears the flag unless ``tf32=True``. No FP16
flag exists in TensorRT 11; the precision is whatever the ONNX holds (``trt_utils.bake_fp16_onnx``).

    python /app/export/build_pe_engine.py --onnx /app/models/x.onnx --plan /app/models/m/1/model.plan \\
        --min-shapes images:1x3x336x336 --opt-shapes images:8x3x336x336 --max-shapes images:32x3x336x336 \\
        --workspace-gb 8

Run on the card the plan is for: the process sees the card the container reserved.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import trt_build_settings
import trt_utils


if TYPE_CHECKING:
    from collections.abc import Sequence

    from polygraphy.backend.trt import Profile

_GB = 1 << 30
_SHAPE = re.compile(r'(?P<name>[^:\s]+):(?P<dims>[1-9][0-9]*(?:x[1-9][0-9]*)*)')


def parse_shapes(spec: str) -> tuple[str, tuple[int, ...]]:
    """``images:8x3x336x336`` -> ``('images', (8, 3, 336, 336))`` (the ``trtexec`` shape syntax)."""
    match = _SHAPE.fullmatch(spec)
    if match is None:
        raise ValueError(f'shape must be <input>:<d0>x<d1>x... with positive dims, got {spec!r}')
    return match['name'], tuple(int(d) for d in match['dims'].split('x'))


def profile_from_shapes(min_spec: str, opt_spec: str, max_spec: str) -> Profile:
    """The one optimization profile; the three specs must name the same input and be ordered."""
    (name, low), (opt_name, opt), (max_name, high) = (
        parse_shapes(min_spec),
        parse_shapes(opt_spec),
        parse_shapes(max_spec),
    )
    if not name == opt_name == max_name:
        raise ValueError(
            f'min, opt and max shapes name different inputs: {name}, {opt_name}, {max_name}'
        )
    if not len(low) == len(opt) == len(high) or not all(
        lo <= mid <= hi for lo, mid, hi in zip(low, opt, high, strict=True)
    ):
        raise ValueError(
            f'input {name}: min <= opt <= max must hold per axis ({low}, {opt}, {high})'
        )
    from polygraphy.backend.trt import Profile

    return Profile().add(name, min=low, opt=opt, max=high)


def build_plan_bytes(onnx_path: Path, profile: Profile, workspace_bytes: int) -> bytes:
    """Parse ``onnx_path`` and build the serialized engine; empty bytes mean the build failed."""
    import tensorrt as trt
    from polygraphy.backend.trt import CreateConfig, EngineBytesFromNetwork, NetworkFromOnnxPath

    config = CreateConfig(
        profiles=[profile],
        memory_pool_limits={trt.MemoryPoolType.WORKSPACE: workspace_bytes},
        tf32=True,
    )
    serialized = EngineBytesFromNetwork(NetworkFromOnnxPath(str(onnx_path)), config=config)()
    # TensorRT's IHostMemory has the buffer protocol and ``nbytes`` but no ``len()``: copy it out.
    return b'' if serialized is None else bytes(serialized)


def _workspace_gb(raw: str) -> int:
    if not re.fullmatch(r'[0-9]+', raw) or int(raw) < 1:
        raise argparse.ArgumentTypeError(f'must be a whole number of GB >= 1, got {raw!r}')
    return int(raw)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').split('\n\n')[0])
    ap.add_argument('--onnx', type=Path, required=True)
    ap.add_argument(
        '--plan', type=Path, required=True, help='where the validated plan is installed'
    )
    ap.add_argument('--min-shapes', required=True, metavar='INPUT:BxCxHxW')
    ap.add_argument('--opt-shapes', required=True, metavar='INPUT:BxCxHxW')
    ap.add_argument('--max-shapes', required=True, metavar='INPUT:BxCxHxW')
    ap.add_argument(
        '--workspace-gb',
        type=_workspace_gb,
        help='the workspace pool limit; left out, trt_build_settings decides for the model '
        '(the folder two levels above --plan) and OP_TRT_WORKSPACE_GB overrides it',
    )
    args = ap.parse_args(argv)

    profile = profile_from_shapes(args.min_shapes, args.opt_shapes, args.max_shapes)
    workspace_gb = args.workspace_gb or trt_build_settings.workspace_gb(
        args.plan.parent.parent.name
    )
    engine = build_plan_bytes(args.onnx, profile, workspace_gb * _GB)
    if not engine:
        print(f'build_pe_engine: TensorRT built no engine from {args.onnx}', file=sys.stderr)
        return 1
    try:
        trt_utils.atomic_write_plan(engine, args.plan)
    except ValueError as exc:
        print(f'build_pe_engine: {exc}', file=sys.stderr)
        return 1
    print(f'build_pe_engine: wrote {args.plan} ({len(engine)} bytes)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
