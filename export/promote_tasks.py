"""The ``promote`` job on the ``gpu_export`` consumer: the export image converts the promoted model.

Only the export image carries PyTorch and Ultralytics, so a promote runs here
(``src/config/job_kinds/promote.py``). The handler is ``src/services/training/promote_handler.py``;
this module gives it the converter: ``weights.yolo convert`` (``export/weights/yolo.py``) reads the
run's ``best.pt`` and writes the verified ``model.json`` and ``model.safetensors`` the frame engine
loads, in its own process like the ``model_export`` work (``export_tasks.py``), so PyTorch and
Ultralytics never touch the worker's process state; ``engine_card.engine_builder`` then builds the
model's TensorRT engines with the script that builds the product's engines, holding the worker's card.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from src.services.models import convert_run, model_folder
from src.services.models.engine_card import engine_builder
from src.services.training.promote_errors import EngineBuildError
from src.services.training.promote_handler import make_promote_handler
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from pathlib import Path


def convert_command(checkpoint: Path, out_dir: Path, *, name: str, version: int) -> list[str]:
    """The conversion subprocess of one promoted model (convert, then verify against the checkpoint)."""
    return convert_run.convert_command(
        checkpoint,
        out_dir,
        name=name,
        version=version,
        source_url=f'training-run:{checkpoint.parent.name}',
    )


async def convert_native(checkpoint: Path, out_dir: Path, *, name: str, version: int) -> None:
    """Convert ``checkpoint`` to the engine's model folder at ``out_dir``, verified, and keep the checkpoint
    there (the model's TensorRT engine is built from it); :class:`EngineBuildError` with the output's tail."""
    cmd = convert_command(checkpoint, out_dir, name=name, version=version)
    result = await convert_run.run_convert(cmd)
    if result.returncode != 0:
        raise EngineBuildError(
            f'conversion of {checkpoint.name} failed (exit {result.returncode}):\n'
            + '\n'.join(result.tail)
        )
    await asyncio.to_thread(model_folder.keep_source, checkpoint, out_dir)


register_job('promote', make_promote_handler(convert_native, engine_builder))
