"""The ``gpu_export`` consumer: the export image's Celery app and the ``model_export`` handler.

The same consumer runs the ``promote`` job (``export/promote_tasks.py``).

    celery -A export.export_tasks worker -Q gpu_export -c 1 --max-tasks-per-child=1

``POST /models/upload`` and ``POST /models/{name}/export`` start a ``model_export`` job
(``src/services/models/model_export_jobs.py``). This handler converts the weights with the native
converter of the family and places the verified result in the model repository
(``export/export_worker.py``), records the class names and the task on the ``models`` row, and
loads the model into the frame engine when asked. The phases are the job's ``progress.stage`` (``validating``, which
runs the restricted load of a ``.pt``, ``exporting``, ``building``: the model's TensorRT engines, built
on the frame engine's card by the script that builds the product's engines, ``loading``); a cancel is
honoured between phases and while the conversion or the engine build runs. The kind's time limit (4 h) replaces the old watchdog: when
the wrapper cancels the handler at the soft limit, the conversion subprocess is killed there.

Celery: https://docs.celeryq.dev/en/stable/userguide/workers.html (``-c 1`` with
``--max-tasks-per-child=1`` gives every conversion a fresh process that releases its memory).
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import socket
import sys
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

from celery.signals import worker_init
from sqlalchemy.exc import SQLAlchemyError

from src.config.footprint import sequencer_enabled
from src.config.model_repo import model_repo_dir
from src.config.retired_env import reject_retired_env
from src.db.repos import gpu_devices, jobs as jobs_repo, model_uploads
from src.services.models import engine_build
from src.services.models.model_control import ModelControlService
from src.tasks.runtime.gpu_app import make_app
from src.tasks.runtime.gpu_claim import claim_cards, release_cards
from src.tasks.runtime.log_context import install_log_context
from src.tasks.runtime.register import register_job


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.services.models.native_export import ConvertedModel
    from src.tasks.runtime.context import JobContext

# The export scripts import their siblings by bare name (they run as scripts), so this module
# does the same instead of a second, package-qualified module object for each of them.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_worker import build_model, sweep_staged_uploads


logger = logging.getLogger('export_tasks')

# The promote converts its model here too (export/promote_tasks.py).
app = make_app(include=['export.export_tasks', 'export.promote_tasks'])
install_log_context()

_PROGRESS = {'validating': 5, 'exporting': 20, 'building': 40, 'loading': 90}
_STEPS = {
    'validating': 'Validating the export request',
    'exporting': 'Converting and verifying the weights',
    'building': 'Building the TensorRT engines on the frame engine card',
    'loading': 'Loading into the frame engine',
}


@worker_init.connect(weak=False)
def _on_worker_init(**_: Any) -> None:
    """Refuse to serve on a retired setting, an unreachable database or another schema revision.

    Celery logs an ``Exception`` raised by a signal receiver and carries on, so the refusal is
    a ``SystemExit`` (https://docs.celeryq.dev/en/stable/userguide/signals.html).
    """
    from src.db import schema_check

    reject_retired_env()
    schema_check.require_current_schema()


async def _stage(ctx: JobContext, stage: str, **counters: Any) -> None:
    await ctx.progress(
        _PROGRESS[stage], 100, stage, {'step': _STEPS[stage], **counters}, force=True
    )


@contextlib.asynccontextmanager
async def _card_held(ctx: JobContext) -> AsyncIterator[None]:
    """This worker's card, held around one engine build on a home footprint: the sequencer takes the served models
    off it and they come back on their next call. The build runs in this process's child, which no eviction reaches.
    Elsewhere nothing is claimed: the Docker arbiter would stop every service it lists for a claim naming no card."""
    if not sequencer_enabled():
        yield
        return
    try:
        await claim_cards(ctx, lambda session: gpu_devices.on_host(session, socket.gethostname()))
        yield
    finally:
        try:
            await release_cards(ctx)
        except SQLAlchemyError as exc:
            logger.error('[%s] could not release the card: %s', ctx.job_id, exc)


def engine_builder(ctx: JobContext) -> engine_build.EngineBuilder:
    """The product's engine builder, holding the card of the export worker."""
    return functools.partial(
        engine_build.build_model_engines, card=functools.partial(_card_held, ctx)
    )


async def _set_model_facts(ctx: JobContext, converted: ConvertedModel) -> None:
    """The class names and the task read from the converted weights, on the version this job builds."""
    base = str(ctx.params['triton_name'])

    def write(sync: Any) -> None:
        model = model_uploads.latest_model_version(sync, base)
        if model is None:
            raise LookupError(f'no models row for {base}: start the export through the API')
        model_uploads.set_model_facts(
            sync, model.id, labels=converted.class_names, task=converted.task
        )

    async with ctx.session() as session:
        await session.run_sync(write)


async def _drop_unbuilt_version(ctx: JobContext) -> None:
    """A refused or failed upload's empty ``models`` version goes; a version with labels stays."""
    base = str(ctx.params['triton_name'])

    def write(sync: Any) -> None:
        model = model_uploads.latest_model_version(sync, base)
        if model is not None:
            model_uploads.delete_unbuilt_version(sync, model.id)

    async with ctx.session() as session:
        await session.run_sync(write)


async def _sweep_staged_uploads(ctx: JobContext) -> None:
    """Remove the ``.upload-*`` files a cancelled, failed or lost export left beside the weights."""

    def active(sync: Any) -> set[str]:
        return jobs_repo.active_param_values(sync, 'model_export', 'staged_file')

    async with ctx.session() as session:
        in_use = await session.run_sync(active)
    directory = Path(str(ctx.params['source_file'])).parent
    for path in await asyncio.to_thread(sweep_staged_uploads, directory, in_use):
        logger.info('[%s] removed the leftover staged upload %s', ctx.job_id, path.name)


async def _load(name: str) -> tuple[bool, str]:
    """Load ``name`` into the engine (a loaded model is unloaded first): whether it loaded, and the
    engine's sentence. A refusal or an unreachable engine leaves the placed model in the repository; the
    sentence is kept in the job's result for the page (``load_message``)."""
    ok, message = await ModelControlService().load_model(name)
    if not ok:
        logger.warning('could not load %s into the frame engine: %s', name, message)
    return ok, message


async def export_model(ctx: JobContext) -> dict[str, Any]:
    """Run one export to ``completed``, ``failed`` (an exception) or ``cancelled``."""
    started = perf_counter()
    step_times: dict[str, float] = {}
    job = dict(ctx.params)
    name = str(job['triton_name'])
    await _stage(ctx, 'validating')
    await _sweep_staged_uploads(ctx)

    async def on_stage(stage: str) -> None:
        await _stage(ctx, stage, step_times=step_times)

    try:
        models_dir = model_repo_dir()
        built = await build_model(
            job,
            models_dir,
            cancelled=ctx.cancelled,
            on_stage=on_stage,
            build_engines=engine_builder(ctx),
        )
    except BaseException:
        await asyncio.shield(_drop_unbuilt_version(ctx))
        raise
    if built is None:
        await asyncio.shield(_drop_unbuilt_version(ctx))
        return {'cancelled': True}
    step_times['convert'] = round(perf_counter() - started, 2)
    await _set_model_facts(ctx, built.converted)
    loaded = False
    load_message: str | None = None
    if job.get('auto_load'):
        await _stage(ctx, 'loading', step_times=step_times)
        t0 = perf_counter()
        loaded, message = await _load(name)
        load_message = None if loaded else message
        step_times['engine_load'] = round(perf_counter() - t0, 2)
    total = round(perf_counter() - started, 2)
    logger.info('[%s] export completed in %.1fs; step times: %s', ctx.job_id, total, step_times)
    return {
        'triton_loaded': loaded,
        'load_message': load_message,
        'export_duration_seconds': total,
        'step_times': step_times,
        'version': built.version,
        'num_classes': len(built.converted.class_names),
        'class_names': list(built.converted.class_names),
        'task': built.converted.task,
        'engines': list(built.engines.statuses),
        'engine_message': built.engines.message,
    }


register_job('model_export', export_model)
