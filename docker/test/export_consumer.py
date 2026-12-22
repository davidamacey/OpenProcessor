"""The harness's ``gpu_export`` consumer: the export image on the CPU, as ``model-export-worker`` runs it.

``model_export`` is the product's handler, whole (``export/export_tasks.py``): the restricted load of an
uploaded ``.pt``, the native conversion verified against PyTorch, the placement in the model repository,
the class names on the ``models`` row and the load into the engine (here the engine's stub). It needs
PyTorch and Ultralytics, which only the export image carries, and no card. ``promote`` runs its real
handler too (head check, placement, rows, config, the TensorRT engine step, engine load, warm-up); only its
conversion is replaced, because the harness's trainer is a fake and its checkpoint is not a model. The engine's
stub runs no network (``OP_FRAME_ENGINE_EXECUTOR=rust`` in ``compose.yml``), so the engine step builds nothing::

    celery -A export_consumer:app worker -Q gpu_export -c 1 --max-tasks-per-child=1

The app is this module's own: the product's app also includes ``export/promote_tasks.py``, which would
register the promote with the real conversion.

Docs: https://docs.celeryq.dev/en/stable/userguide/tasks.html (``shared_task``: a task registered by an
imported module belongs to every app), https://docs.python.org/3/library/importlib.html#importlib.import_module.
"""

from __future__ import annotations

import importlib
import json
from typing import TYPE_CHECKING

from src.domain.suppression import MAX_DET
from src.services.models import model_folder
from src.services.models.engine_card import engine_builder
from src.services.training.promote_handler import make_promote_handler
from src.tasks.runtime.gpu_app import make_app
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from pathlib import Path

# Registers the product's ``model_export`` task and connects its worker-start checks (retired settings, schema).
importlib.import_module('export.export_tasks')

app = make_app(include=['export_consumer'])


async def _fake_convert(checkpoint: Path, out_dir: Path, *, name: str, version: int) -> None:
    """The conversion replaced: the trained checkpoint must be readable, the model folder is a marker
    pair the engine's stub loads from the config alone. The manifest carries what the converter records
    for the fake trainer's detector (``fake_onnx.py``: YOLO26's NMS-free ``[N, 300, 6]`` head, so the
    ``topk`` recipe of ``export/weights/yolo_spec.py``), which is what the detector catalogue and the
    suppression settings read."""
    out_dir.mkdir(parents=True)
    (out_dir / 'model.safetensors').write_bytes(b'fake-weights:' + checkpoint.read_bytes()[:16])
    manifest = {
        'architecture': 'yolo26',
        'name': name,
        'version': version,
        'task': 'detect',
        'spec': {'postprocess': {'kind': 'topk', 'max_det': MAX_DET, 'agnostic': False}},
    }
    (out_dir / 'model.json').write_text(json.dumps(manifest), encoding='utf-8')
    model_folder.keep_source(checkpoint, out_dir)


register_job('promote', make_promote_handler(_fake_convert, engine_builder))
