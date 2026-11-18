"""The reprocess job's run never writes a locked item (4A-1)."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np
import pytest

from curation.engine_fakes import Engine
from curation.jobs_a.ctx import FakeCtx
from curation.reprocess_fixtures import FakeTriton, docs, jpeg_bytes, make_fake, servable_root
from src.db.session import async_session_factory
from src.services.curation import engine_detect, reprocess_job


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.db


@pytest.mark.asyncio
async def test_the_job_entry_point_never_writes_a_locked_item_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg, job_env, producer, wakes, photo_front
) -> None:
    from types import SimpleNamespace

    from fixtures.job_rows import make_project, seed_default_spaces

    from curation.reprocess_fixtures import make_service as make

    project = make_project(pg, 'default')  # the ingest below publishes events to it
    seed_default_spaces(pg, project)
    root = servable_root(photo_front.root, monkeypatch)
    path = root / 'a.jpg'
    photo = photo_front.file('a.jpg', jpeg_bytes())
    fake = make_fake([])
    triton = FakeTriton([(0.05, 0.05, 0.6, 0.6, 0.9, 1)])
    service = make(fake, triton)
    res = await service.ingest_one(photo, str(path))
    engine = Engine('ok', {})
    engine.read_sizes = True
    engine.detections = np.zeros((0, 6), np.float32)  # nothing found: a stale-removal pass
    service.frame_engine = engine

    async def ready(_service: object) -> bool:
        return True

    monkeypatch.setattr(engine_detect, 'engine_ready', ready)
    crop_id = next(iter(docs(fake)))
    docs(fake)[crop_id].update(
        {'class_source': 'human', 'label_source': 'human', 'class_id': 0, 'class_name': 'gadget',
         'class_validated': True}
    )  # fmt: skip
    before = copy.deepcopy(docs(fake)[crop_id])

    monkeypatch.setattr(
        reprocess_job,
        'get_curation_config',
        lambda: SimpleNamespace(items_index='i', images_index='m'),
    )
    async with async_session_factory()() as session:
        job = await reprocess_job.start(
            session, project, request={}, scopes=['detect'], image_ids=[res.image_id]
        )
    result, with_errors = await reprocess_job.run_reprocess(
        FakeCtx(project, job.id, job.params), fake, service
    )

    assert with_errors is False
    assert result['results'][0]['locked_skipped'] == 1
    after = docs(fake)[crop_id]
    assert {k for k in after if after[k] != before.get(k)} == set()
