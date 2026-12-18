"""Fake consumers for the queues whose real handlers need a GPU, a model or a Docker socket.

One module, one Celery app, five fake job kinds: each handler is the production worker shape
(``src/tasks/runtime``: claim, heartbeat, fenced progress, terminal state) with the work replaced
by a result that names the queue and the worker host, so a live check can prove which worker
claimed which job. The ``promote`` kind, which shares ``gpu_export`` with ``model_export``, runs
its real handler with only the conversion faked::

    celery -A fake_consumers:app worker -Q open_vocab    # also autolabel, gpu_export, gpu_eval, gpu_probe

Docs: https://docs.celeryq.dev/en/stable/reference/cli.html#celery-worker (``-Q``).
"""

from __future__ import annotations

import json
import socket
from typing import TYPE_CHECKING, Any

from src.config.job_kinds import KINDS
from src.domain.suppression import MAX_DET
from src.services.training.promote_handler import make_promote_handler
from src.tasks.runtime.gpu_app import make_app
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from pathlib import Path

    from src.tasks.runtime.context import JobContext

app = make_app(include=['fake_consumers'])

FAKE_KINDS = ('autolabel', 'open_vocab_drain', 'model_export', 'bakeoff', 'probe')


def _handler(kind: str) -> Any:
    queue = KINDS[kind].queue

    async def fake(ctx: JobContext) -> dict[str, Any]:
        await ctx.progress(1, 1, 'fake')
        return {'fake': kind, 'queue': queue, 'host': socket.gethostname()}

    return fake


for _kind in FAKE_KINDS:
    register_job(_kind, _handler(_kind))


async def _fake_convert(checkpoint: Path, out_dir: Path, *, name: str, version: int) -> None:
    """The conversion replaced (it needs PyTorch): the trained checkpoint must be readable, the
    model folder is a marker pair the engine's stub loads from the config alone. The manifest carries
    what the converter records for the fake trainer's detector (``fake_onnx.py``: YOLO26's NMS-free
    ``[N, 300, 6]`` head, so the ``topk`` recipe of ``export/weights/yolo_spec.py``), which is what the
    detector catalogue and the suppression settings read."""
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


# The promote runs its real handler (head check, placement, rows, config, engine load, warm-up
# against the engine's stub); only the conversion, which needs PyTorch, is replaced.
register_job('promote', make_promote_handler(_fake_convert))
