"""The ``promote`` job on the ``gpu_export`` consumer: the export image builds the promoted engine.

The Triton image serves TensorRT plans only (``Dockerfile.triton``), and only this image carries
TensorRT and ModelOpt, so a promote runs here (``src/config/job_kinds/promote.py``). The handler is
``src/services/training/promote_handler.py``; this module gives it the engine builder: the trained
run's ONNX is copied next to the plan (the run directory is mounted read-only, and the FP16 bake
writes beside its input) and ``yolo_trt_build.py`` builds it in its own process, like the
``model_export`` build (``export_tasks.py``), so TensorRT and Ultralytics never touch the worker's
process state.

For a family the frame engine runs natively the handler is given a converter instead of a plan:
``weights.yolo convert`` (``export/weights/yolo.py``) reads the run's ``best.pt`` and writes the
verified ``model.json`` and ``model.safetensors`` the engine loads, in its own process for the same reason.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
from collections import deque
from pathlib import Path

from src.services.training.promote_errors import EngineBuildError
from src.services.training.promote_handler import make_promote_handler
from src.tasks.runtime.register import register_job


EXPORT_DIR = Path(__file__).resolve().parent
APP_DIR = EXPORT_DIR.parent
BUILD_SCRIPT = EXPORT_DIR / 'yolo_trt_build.py'
TAIL_LINES = 20
READ_LIMIT = 16 * 1024 * 1024  # a build prints progress bars as one very long "line"


def build_command(
    onnx: Path, plan: Path, *, max_batch: int, input_size: int, fp16: bool
) -> list[str]:
    """The build subprocess of one promoted engine."""
    cmd = [
        sys.executable,
        str(BUILD_SCRIPT),
        '--onnx',
        str(onnx),
        '--plan',
        str(plan),
        '--max-batch',
        str(max_batch),
        '--input-size',
        str(input_size),
    ]
    return [*cmd, '--fp32'] if not fp16 else cmd


def convert_command(checkpoint: Path, out_dir: Path, *, name: str, version: int) -> list[str]:
    """The conversion subprocess of one promoted model (convert, then verify against the checkpoint)."""
    return [
        sys.executable,
        '-m',
        'weights.yolo',
        'convert',
        str(checkpoint),
        '--out',
        str(out_dir),
        '--name',
        name,
        '--version',
        str(version),
        '--source-url',
        f'training-run:{checkpoint.parent.name}',
    ]


async def build_engine(
    onnx: Path, plan: Path, *, max_batch: int, input_size: int, fp16: bool
) -> None:
    """Build the plan of ``onnx`` at ``plan``; :class:`EngineBuildError` with the output's tail."""
    source = plan.parent / 'model.onnx'
    await asyncio.to_thread(shutil.copyfile, onnx, source)
    cmd = build_command(source, plan, max_batch=max_batch, input_size=input_size, fp16=fp16)
    await _run(cmd, cwd=APP_DIR, what=f'TensorRT build of {onnx.name}')


async def convert_native(checkpoint: Path, out_dir: Path, *, name: str, version: int) -> None:
    """Convert ``checkpoint`` to the engine's model folder at ``out_dir``, verified;
    :class:`EngineBuildError` with the output's tail. ``weights`` is run from ``export/`` with the
    repository root on ``PYTHONPATH``, as its own docstring says."""
    cmd = convert_command(checkpoint, out_dir, name=name, version=version)
    await _run(cmd, cwd=EXPORT_DIR, what=f'conversion of {checkpoint.name}')


async def _run(cmd: list[str], *, cwd: Path, what: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=cwd,
        env={**os.environ, 'PYTHONPATH': str(APP_DIR)},
        limit=READ_LIMIT,
    )
    assert proc.stdout is not None  # PIPE was requested above
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    try:
        async for raw in proc.stdout:
            tail.append(raw.decode(errors='replace').rstrip())
        returncode = await proc.wait()
    finally:
        # A cancelled job (the kind's time limit) must not leave the build running.
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if returncode != 0:
        raise EngineBuildError(f'{what} failed (exit {returncode}):\n' + '\n'.join(tail))


register_job('promote', make_promote_handler(build_engine, convert_native))
