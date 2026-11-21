"""A reprocess job that changes a vector queues the changed items and images for near-duplicate
rescoring: one ``near_dup_pending`` row per level, reason ``vector_changed``."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _records_world import make_project_row
from fixtures.job_rows import seed_default_spaces

from curation.jobs_a.ctx import FakeCtx
from curation.reprocess_fixtures import (
    FakePE,
    FakeTriton,
    item,
    jpeg_bytes,
    make_fake,
    make_service,
    servable_root,
)
from src.config.project_context import current_project
from src.db.session import async_session_factory
from src.services.config_store import bound_project
from src.services.curation import reprocess_images, reprocess_job
from src.services.curation.reprocess_embed import EmbedTarget
from src.services.curation.reprocess_embed_spec import EmbedSpec
from src.services.embedding_spaces import resolve


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.db


def _key(cursor: psycopg.Cursor[Any]) -> int:
    row = cursor.fetchone()
    assert row is not None
    return int(row[0])


@pytest.mark.asyncio
async def test_a_reprocess_that_changes_a_vector_adds_one_pending_row_per_level(
    job_env: Any,
    producer: Any,
    wakes: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bound_project, '_IDS', {})  # a slug's id is cached per process
    project = make_project_row(job_env, current_project().record.slug)
    seed_default_spaces(job_env, project)  # the reprocess reads the project's item space
    resolve.clear_cache()
    monkeypatch.setattr(current_project().record, 'id', project, raising=False)
    image_id, crop_id = uuid.uuid4().hex, uuid.uuid4().hex
    with psycopg.connect(job_env.conninfo('super'), autocommit=True) as conn:
        photo_key = _key(
            conn.execute(
                'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
                "height, frame, decode_route, source) VALUES (%s, %s, %s, 'source/a.jpg', 10, 640, "
                "480, 1, 'gpu', 'test') RETURNING photo_key",
                (project, image_id, bytes(16)),
            )
        )
        item_key = _key(
            conn.execute(
                'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s) '
                'RETURNING item_key',
                (project, photo_key, crop_id),
            )
        )
    root = servable_root(tmp_path, monkeypatch)
    path = root / 'a.jpg'
    path.write_bytes(jpeg_bytes())
    fake = make_fake(
        [item(crop_id, image_id=image_id, image_path=str(path), bbox_norm=(0.1, 0.1, 0.5, 0.5))],
        [{'image_id': image_id, 'image_path': str(path), 'pe_embedding': [0.5, 0.5, 0.5]}],
    )
    service = make_service(fake, FakeTriton([]), FakePE())
    async with async_session_factory()() as session:
        job = await reprocess_job.start(
            session,
            project,
            request={},
            scopes=['embed'],
            image_ids=[image_id],
            embed=EmbedSpec(crop_ids=None, only_missing=False, parts=['crop', 'frame']),
        )
    ctx = FakeCtx(project, job.id, job.params)

    async def photos(ids: list[str]) -> list[Any]:
        return [SimpleNamespace(image_id=i, photo_key=photo_key) for i in ids]

    async def targets(_photos: Any, _spec: Any) -> list[EmbedTarget]:
        return [
            EmbedTarget(
                image_id=image_id,
                image_path=str(path),
                items=[(crop_id, {'bbox_norm': [0.1, 0.1, 0.5, 0.5]})],
            )
        ]

    monkeypatch.setattr(reprocess_images, 'photos_for_image_ids', photos)
    monkeypatch.setattr(reprocess_images, 'embed_targets', targets)
    await reprocess_job.run_reprocess(ctx, service)

    with psycopg.connect(job_env.conninfo('super')) as conn:
        rows = conn.execute(
            'SELECT level, member_id, reason FROM near_dup_pending WHERE project_id = %s '
            'ORDER BY level',
            (project,),
        ).fetchall()
    assert rows == [
        ('image', photo_key, 'vector_changed'),
        ('item', item_key, 'vector_changed'),
    ]
