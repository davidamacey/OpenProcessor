"""The reprocess job's run never overrides a person's decision (4A-1, slice S8d).

On a real record (the ingest test's world): a photo with two detected cars, a person labels one, and
the job entry point re-detects the photo. The engine and the write path's input are the only seams:
the engine finds nothing, so the machine item goes and the labelled one stays with its class, box and
region set, no claim is written for it, and the run counts it ``locked_skipped``. Pending the wave run.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest

from curation.jobs_a.ctx import FakeCtx
from src.db.session import async_session_factory
from src.services.curation import reprocess_detect, reprocess_job
from src.services.curation.ingest_index import commit_group


sys.path.append(str(Path(__file__).resolve().parents[2] / 'db'))  # the record world of the db tests
ingest = importlib.import_module('test_ingest_record')
restores = importlib.import_module('test_rerun_restores_state')

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

world = ingest.world  # the project and its record, as the ingest tests make them


def _claims(pg_env: Any, project: Any) -> int:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT count(*) FROM claims WHERE project_id = %s', (project,)
        ).fetchone()
        assert row is not None
        return int(row[0])


@pytest.mark.asyncio
async def test_the_job_entry_point_never_writes_a_locked_item_either(
    world: Any, pg_env: Any, monkeypatch: pytest.MonkeyPatch, producer: Any, wakes: Any
) -> None:
    photo = ingest._prepared('locked', world.dims)
    [stored] = await commit_group(ingest._service(), [photo])
    assert stored.result.status == 'success', stored.result
    restores._registry(pg_env, world.record.id)
    kept, machine = stored.crop_ids
    await asyncio.to_thread(restores._label, kept)
    before = restores._state(pg_env, world.record.id)
    claims_before = _claims(pg_env, world.record.id)

    async def file(_path: str) -> object:
        return object()

    async def nothing_found(_service: Any, _file: Any) -> Any:
        return SimpleNamespace(items=[], width=400, height=300, decode_route='gpu')

    async def context(_service: Any, *_a: Any, **_k: Any) -> Any:
        return dataclasses.replace(photo.ctx, created=False)

    async def frame(*_a: Any, **_k: Any) -> Any:
        return photo.ctx.gpu_frame

    async def index(service: Any, ctx: Any, items: Any, *, replaces: Any) -> Any:
        empty = dataclasses.replace(
            photo, ctx=ctx, items=[], cids=[], bnorms=[], box_vars=[], replaces=replaces
        )
        [outcome] = await commit_group(service, [empty])
        return outcome

    monkeypatch.setattr(reprocess_detect.photo_path_keys, 'key_path', lambda key: f'/lib/{key}')
    monkeypatch.setattr(reprocess_detect, 'photo_file_for_key', file)
    monkeypatch.setattr(reprocess_detect, 'detect_file', nothing_found)
    monkeypatch.setattr(reprocess_detect, 'reprocess_context', context)
    monkeypatch.setattr(reprocess_detect, 'frame_for_items', frame)
    monkeypatch.setattr(reprocess_detect, 'index_items', index)
    async with async_session_factory()() as session:
        job = await reprocess_job.start(
            session,
            world.record.id,
            request={},
            scopes=['detect'],
            image_ids=[photo.ctx.image_id],
        )

    result, with_errors = await reprocess_job.run_reprocess(
        FakeCtx(world.record.id, job.id, job.params), ingest._service()
    )

    assert with_errors is False
    assert result['results'][0]['locked_skipped'] == 1
    after = restores._state(pg_env, world.record.id)
    assert after[kept] == before[kept], 'a labelled item keeps its class and box'
    assert machine not in after, 'the machine item the detector no longer finds goes'
    assert _claims(pg_env, world.record.id) == claims_before
