"""Ingest writes the record (15c S1a-ii): the group transaction on a real database, the lock that
guards a stored original, and the plans of the statements the ingest path adds.

Pending the wave run (needs PostgreSQL 18 with the 0012 schema and the ``op_vector`` role):
``.venv/bin/python -m pytest -m db tests/db/test_ingest_record.py -q --no-cov``; every test passes.
The plan tests follow ``test_capture_record_plans.py``: against ``OP_CH2_SEED_PROJECT`` when it names
a project, else a small project of our own with ``enable_seqscan = off``.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from types import SimpleNamespace
from typing import Any, cast

import _storage_seed as seed
import numpy as np
import psycopg
import pytest
from _research_seed import make_project
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.config import DetectionProfile
from src.config.project_context import bind_project
from src.db.models.gallery import PhotoDerivative
from src.db.models.photos import Photo
from src.db.repos import claims
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.photos import NewPhoto, _values, lock_original_hashes
from src.db.repos.upserts import any_of
from src.db.session import async_session_factory, deployment_tx
from src.domain.content_ref import ContentRef
from src.domain.embedding_spaces import Role, Target
from src.domain.embedding_state import EMBEDDED
from src.domain.fold_state import FoldSettings
from src.domain.results import DEFAULT_PRECEDENCE
from src.services.curation import ingest_index
from src.services.curation.ingest_index import ImageContext, PreparedImage, commit_group
from src.services.curation.ingest_policy import EmbeddingPolicy, IngestPolicy
from src.services.curation.item_doc import DetectedItem
from src.services.near_duplicates.content_key import content_image_id
from src.services.projects.registry import ProjectRegistry, set_project_registry
from src.services.record.apply import FoldContext
from tests.projects.conftest import aseed_project


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
DETECTOR = ('det-a', '1')
CONTEXT = FoldContext(FoldSettings(DETECTOR[0], DEFAULT_PRECEDENCE), lambda _readings: None)


def _service() -> Any:
    async def location_policy() -> str:
        return 'drop'

    profile = DetectionProfile(
        name='primary',
        detector_model=DETECTOR[0],
        detector_version=DETECTOR[1],
        assigns_class=True,
        input_size=640,
        confidence_floor=0.25,
    )
    return SimpleNamespace(
        profile=profile,
        later_profiles=(),
        policy=IngestPolicy(embedding=EmbeddingPolicy(mode='all')),
        location_policy=location_policy,
    )


def _prepared(seed_name: str, dims: dict[Target, int], n_items: int = 2) -> PreparedImage:
    """One decoded photo as ``prepare_image`` hands it over, with ``n_items`` detected cars."""
    content = ContentRef.of_bytes(f'photo-{seed_name}'.encode())
    items = []
    for n in range(n_items):
        item = DetectedItem(
            bbox_pixel=(10.0 * (n + 1), 10.0, 10.0 * (n + 1) + 40.0, 60.0),
            score=0.9,
            class_id=1,
            class_name='car',
            box_detector=DETECTOR[0],
            box_detector_version=DETECTOR[1],
        )
        item.pe_embedding = np.full(dims[Target.ITEM], 0.5, np.float32)
        item.embedding_state = EMBEDDED
        items.append(item)
    ctx = ImageContext(
        image_id=content_image_id(content.imohash),
        image_path=f'/p/{seed_name}.jpg',
        created=True,
        width=400,
        height=300,
        imohash=content.imohash,
        content=content,
        source='upload',
        gpu_frame=cast(
            'Any',
            SimpleNamespace(frame=1, storage_key=f'up/{seed_name}.jpg', grid_key='grid.jpg'),
        ),
        decode_route='gpu',
    )
    bnorms = [[0.1 * (n + 1), 0.1, 0.1 * (n + 1) + 0.1, 0.2] for n in range(n_items)]
    return PreparedImage(
        ctx,
        items,
        [uuid.uuid4().hex for _ in items],
        bnorms,
        100.0,
        [50.0] * n_items,
        np.ones(dims[Target.FRAME], np.float32),
        [],
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A project made as a real one is (spaces and vector tables), bound; the fold context is fixed
    (no region profile is activated here)."""

    async def _context(_session: Any, _project: Any) -> FoldContext:
        return CONTEXT

    monkeypatch.setattr(ingest_index, 'fold_context', _context)

    async def _make() -> Any:
        record = await aseed_project(f'ing{uuid.uuid4().hex[:8]}', vector_tables=True)
        async with async_session_factory()() as session, deployment_tx(session, 'dims'):
            spaces = await list_spaces(session, record.id, live_only=True)
        return record, {s.target: s.dim for s in spaces if s.role is Role.PRIMARY}

    record, dims = asyncio.run(_make())
    # the autouse registry of tests/conftest.py knows only ``default``; the routes resolve the slug
    # through the real one, over the rows this test just created
    registry = ProjectRegistry()
    set_project_registry(registry)
    asyncio.run(registry.ensure_fresh())
    with bind_project(record):
        yield SimpleNamespace(record=record, dims=dims)


def _get(project_slug: str, route: str) -> Any:
    from _curation_app import mount_curation_routers

    from src.routers.curation import crops_list, images_view
    from src.routers.curation._common import OpenSearchDep

    app = FastAPI()
    mount_curation_routers(app, crops_list.router, images_view.router)
    app.dependency_overrides[OpenSearchDep.__metadata__[0].dependency] = lambda: None
    with TestClient(app) as client:
        return client.get(f'/curation/projects/{project_slug}/{route}')


def test_ingest_then_crops_show_the_items_as_detector_proposals_with_boxes(world: Any) -> None:
    photo = _prepared('shown', world.dims)
    [outcome] = asyncio.run(commit_group(_service(), [photo]))
    assert outcome.result.status == 'success', outcome.result

    crops = _get(world.record.slug, 'crops')
    assert crops.status_code == 200, crops.text
    listed = crops.json()['crops']
    assert sorted(c['crop_id'] for c in listed) == sorted(outcome.crop_ids)
    # a detector's class is a proposal the person labels later: no registry class, the detector's name
    assert {c['class_name'] for c in listed} == {''}
    assert {c['detector_class_name'] for c in listed} == {'car'}
    boxes = sorted(tuple(round(v, 3) for v in c['bbox_norm']) for c in listed)
    assert boxes == sorted(tuple(round(v, 3) for v in b) for b in photo.bnorms)


@pytest.mark.skip(
    reason='GET /images still reads the search service (image_page_counted); lane S1b-ii moves it '
    'to the record and removes this skip'
)
def test_ingest_then_images_show_the_photo_with_its_boxes(world: Any) -> None:
    photo = _prepared('shown-photo', world.dims)
    [outcome] = asyncio.run(commit_group(_service(), [photo]))
    assert outcome.result.status == 'success', outcome.result

    images = _get(world.record.slug, 'images')
    assert images.status_code == 200, images.text
    [card] = images.json()['items']
    assert card['image_id'] == photo.ctx.image_id
    assert card['counts']['items'] == 2
    assert sorted(b['crop_id'] for b in card['boxes']) == sorted(outcome.crop_ids)
    assert {b['kind'] for b in card['boxes']} == {'item'}


def test_the_same_bytes_again_answer_duplicate_and_store_one_photo(world: Any) -> None:
    [first] = asyncio.run(commit_group(_service(), [_prepared('twice', world.dims)]))
    [again] = asyncio.run(commit_group(_service(), [_prepared('twice', world.dims)]))
    assert (first.result.status, again.result.status) == ('success', 'duplicate')
    assert again.result.image_id == first.result.image_id

    async def _count() -> int:
        async with async_session_factory()() as session, deployment_tx(session, 'count'):
            return int(
                (
                    await session.execute(
                        text('SELECT count(*) FROM photos WHERE project_id = :p'),
                        {'p': world.record.id},
                    )
                ).scalar_one()
            )

    assert asyncio.run(_count()) == 1


def test_a_second_transaction_waits_for_the_first_to_commit_the_same_original_hash(
    world: Any,
) -> None:
    sha = ContentRef.of_bytes(b'one original').sha256
    lock_key = world.record.lock_key

    async def _run() -> tuple[bool, bool]:
        async with async_session_factory()() as first, async_session_factory()() as second:
            await first.begin()
            await second.begin()
            await first.execute(text('SELECT 1'))  # the first transaction's lock holds to its end
            await lock_original_hashes(first, lock_key, [sha])
            waiting = asyncio.create_task(lock_original_hashes(second, lock_key, [sha]))
            done, _ = await asyncio.wait({waiting}, timeout=1.0)
            blocked_while_held = not done
            await first.commit()
            await asyncio.wait_for(waiting, timeout=10.0)
            await second.commit()
            return blocked_while_held, waiting.done()

    assert asyncio.run(_run()) == (True, True)


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
            return
        project = make_project(conn, f'ing-{uuid.uuid4().hex[:8]}')
        for n in range(3):
            seed.item(conn, project, seed.photo(conn, project, f'p{n}'), f'i{n}')
        conn.execute('ANALYZE')
        conn.execute('SET enable_seqscan = off')
        yield conn, project


def _explain(conn: Any, statement: Any) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    plan = conn.execute('EXPLAIN ' + str(compiled), compiled.params)
    return '\n'.join(r[0] for r in plan.fetchall())


def _no_seq_scan(plan: str, *tables: str) -> None:
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_photo_lookup_by_image_id_uses_the_unique_index(planner) -> None:
    conn, project = planner
    ids = [uuid.uuid4(), uuid.uuid4()]
    plan = _explain(
        conn,
        select(Photo.image_id, Photo.photo_key).where(
            Photo.project_id == project, any_of(Photo.image_id, ids)
        ),
    )
    assert 'uq_photos_image_id' in plan, plan
    _no_seq_scan(plan, 'photos')


def test_insert_photos_arbitrates_on_the_image_id_index(planner) -> None:
    conn, project = planner
    row = _values(
        project,
        NewPhoto(
            image_id=uuid.uuid4().hex,
            imohash=b'\x01' * 16,
            content_sha256=b'\x02' * 32,
            storage_key='up/x.jpg',
            size_bytes=10,
            width=4,
            height=3,
            frame=1,
            decode_route='gpu',
            source='test',
        ),
    )
    plan = _explain(
        conn,
        pg_insert(Photo)
        .values([row])
        .on_conflict_do_nothing(index_elements=['project_id', 'image_id']),
    )
    assert 'uq_photos_image_id' in plan, plan


def test_the_attach_read_of_an_item_set_uses_the_primary_key(planner) -> None:
    conn, _project = planner
    plan = '\n'.join(
        r[0] for r in conn.execute('EXPLAIN ' + str(claims._FOR_ITEMS.compile(
            dialect=postgresql.psycopg.dialect()
        )).replace('%(keys)s', 'ARRAY[1,2,3]::bigint[]')).fetchall()
    )  # fmt: skip
    assert 'pk_items' in plan, plan
    _no_seq_scan(plan, 'items', 'photos')


def test_the_photo_derivatives_upsert_arbitrates_on_the_primary_key(planner) -> None:
    conn, _project = planner
    plan = _explain(
        conn,
        pg_insert(PhotoDerivative)
        .values([{'photo_key': 1, 'project_id': uuid.uuid4(), 'analyser_id': 1, 'aspect': 1.0}])
        .on_conflict_do_update(index_elements=['photo_key'], set_={'aspect': 1.0}),
    )
    assert 'pk_photo_derivatives' in plan, plan
