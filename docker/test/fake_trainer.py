"""Fake trainer for the live verification harness: a real ``gpu_train`` consumer, no GPU.

It is the production worker shape (``src/tasks/runtime``: claim, heartbeat, fenced progress,
terminal state) with the Ultralytics fit replaced by a few fake epochs, so the training write
endpoints can be exercised against a real counterparty instead of a mock::

    celery -A fake_trainer:app worker -Q gpu_train --pool=prefork --concurrency=1

Per run: the real trainer's dataset step first (``docker/trainer``: ``prepare_dataset`` on the
run's stored spec, which writes the run's ``class_remap.json`` from the export), then ``running``
for ``FAKE_TRAINER_EPOCHS`` epochs (one per ``FAKE_TRAINER_EPOCH_S`` seconds), then ``completed``
with a manifest stored in ``training_runs`` (its ``lineage.class_remap`` read back as the real
trainer reads it) and a run log under the run's artifact prefix. A cancel request is seen at the
next epoch boundary. On a finished run it also writes ``best.pt`` (placeholder bytes) with the
remap beside it and a real tiny ``best.onnx`` (``fake_onnx.py``) so a promote succeeds: promote
refuses a run with no class remap, because class identity is the name. It never touches a GPU,
never loads a model.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dataset_prep import copy_class_remap_to_weights_dir, prepare_dataset, read_class_remap
from fake_onnx import build_detector_onnx
from job_spec import JobSpec, parse_and_validate_spec

from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.db.repos import training_runs as runs_repo
from src.domain.training_keys import RUN_LOG_NAME, run_object_key
from src.tasks.runtime.gpu_app import make_app
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext

TOTAL_EPOCHS = int(os.environ.get('FAKE_TRAINER_EPOCHS', '3'))
EPOCH_S = float(os.environ.get('FAKE_TRAINER_EPOCH_S', '1'))
# best.pt and its best.onnx sibling (what a promote reads) live under the harness data mount.
RUNS_DIR = Path(os.environ.get('FAKE_TRAINER_RUNS_DIR', '/verify-data/fake_runs'))
EVAL = {'map50': 0.5, 'map50_95': 0.25}

app = make_app(include=['fake_trainer'])


async def fake_train(ctx: JobContext) -> dict[str, Any]:
    async with ctx.session() as session:
        run = await session.run_sync(lambda sync: runs_repo.get(sync, ctx.job_id))
    if run is None:
        raise LookupError(f'job {ctx.job_id} has no training_runs row')
    spec = parse_and_validate_spec(str(ctx.job_id), {**run.spec, 'job_id': str(ctx.job_id)})
    try:
        await asyncio.to_thread(prepare_dataset, spec)
        class_remap = await asyncio.to_thread(read_class_remap, spec)
        return await _fake_fit(ctx, run, spec, class_remap)
    finally:
        await asyncio.to_thread(shutil.rmtree, spec.tmp_root, True)


async def _fake_fit(
    ctx: JobContext, run: runs_repo.RunRow, spec: JobSpec, class_remap: dict[str, Any] | None
) -> dict[str, Any]:
    store = build_rooted_store(storage_root_paths())
    log_key = run_object_key(run.artifact_prefix, RUN_LOG_NAME)
    log = [f'{ctx.job_id} fake trainer started']
    epoch = 0
    while epoch < TOTAL_EPOCHS and not ctx.cancelled():
        await asyncio.sleep(EPOCH_S)
        epoch += 1
        log.append(f'{ctx.job_id} epoch {epoch}/{TOTAL_EPOCHS}')
        await ctx.progress(epoch, TOTAL_EPOCHS, 'running')
    cancelled = epoch < TOTAL_EPOCHS
    checkpoint = RUNS_DIR / str(ctx.job_id) / 'weights' / 'best.pt'
    if not cancelled:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b'fake checkpoint')
        build_detector_onnx(checkpoint.with_suffix('.onnx'))
        if not copy_class_remap_to_weights_dir(spec, checkpoint.parent.parent):
            raise RuntimeError(f'job {ctx.job_id}: class_remap.json was not written beside best.pt')
    log.append(f'{ctx.job_id} {"cancelled" if cancelled else "finished"}')
    store.write_atomic(log_key, ('\n'.join(log) + '\n').encode())
    manifest: dict[str, Any] = {
        'kind': 'train',
        'job_id': str(ctx.job_id),
        'trainer': 'fake',
        'lineage': {'dataset_sha': None, 'class_remap': class_remap},
        'results': {
            'final_state': 'cancelled' if cancelled else 'finished',
            'eval': None if cancelled else EVAL,
            'checkpoint_path': None if cancelled else str(checkpoint),
        },
        'promoted_to': None,
    }
    async with ctx.session() as session:
        await session.run_sync(
            lambda sync: runs_repo.set_manifest(sync, ctx.job_id, manifest, None)
        )
    return {'state': 'cancelled' if cancelled else 'finished'}


register_job('train', fake_train)
