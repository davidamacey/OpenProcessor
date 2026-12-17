"""Ingest writes the record (15c S1a-ii): the group transaction on a real database and the lock that
guards a stored original. The plans of the statements the ingest path adds are in
``test_ingest_record_plans.py``.

Pending the wave run (needs PostgreSQL 18 with the 0012 schema and the ``op_vector`` role):
``.venv/bin/python -m pytest -m db tests/db/test_ingest_record.py -q --no-cov``; every test passes.
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from curation.ingest_fakes import bound_recipe
from fastapi.testclient import TestClient
from sqlalchemy import text

from src.config import DetectionProfile
from src.config.project_context import bind_project
from src.db.repos.classes import ensure_class
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.photos import lock_original_hashes
from src.db.session import async_session_factory, deployment_tx, project_tx
from src.domain.content_ref import ContentRef
from src.domain.embedding_spaces import Role, Target
from src.domain.embedding_state import EMBEDDED
from src.domain.fold_state import FoldSettings
from src.domain.ingest_class_sources import DETECTOR_CLASS_SOURCE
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
        suppression={},
        policy=IngestPolicy(embedding=EmbeddingPolicy(mode='all')),
        location_policy=location_policy,
        recipe=bound_recipe(),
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
            SimpleNamespace(
                frame=1,
                storage_key=f'up/{seed_name}.jpg',
                photo_size=(400, 300),
                grid_key='grid.jpg',
                thumbhash=b'th',
            ),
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
    from _curation_app import shared_curation_app

    from src.routers.curation import crops_list, images_view

    app = shared_curation_app(crops_list.router, images_view.router)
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


def _proposed(seed_name: str, dims: dict[Target, int]) -> PreparedImage:
    """One photo with one detection the proposer labelled ``traffic light`` and nobody classed
    (``class_resolution`` ``proposal``)."""
    photo = _prepared(seed_name, dims, n_items=1)
    [item] = photo.items
    item.class_id = item.class_name = None
    item.class_source = 'primary_proposal'
    item.proposal_name = 'traffic light'
    item.detector_class_name = 'traffic_light'
    return photo


def test_a_proposal_resolution_item_keeps_the_detectors_label_and_has_no_class(world: Any) -> None:
    [outcome] = asyncio.run(commit_group(_service(), [_proposed('proposal', world.dims)]))
    assert outcome.result.status == 'success', outcome.result

    [crop] = _get(world.record.slug, 'crops').json()['crops']
    assert (crop['class_name'], crop['detector_class_name']) == ('', 'traffic_light')
    assert crop['proposal_name'] == 'traffic light'


def test_a_by_name_item_shows_the_registry_class_as_the_detectors_machine_label(
    world: Any,
) -> None:
    async def _class() -> int:
        async with async_session_factory()() as session, project_tx(session, world.record.id):
            return (await ensure_class(session, world.record.id, 'traffic_light'))[0].class_id

    class_id = asyncio.run(_class())
    photo = _proposed('by-name', world.dims)
    [item] = photo.items
    item.class_id, item.class_name = class_id, 'traffic_light'
    item.detector_class_id = class_id
    item.class_source = DETECTOR_CLASS_SOURCE
    [outcome] = asyncio.run(commit_group(_service(), [photo]))
    assert outcome.result.status == 'success', outcome.result

    [crop] = _get(world.record.slug, 'crops').json()['crops']
    assert (crop['class_name'], crop['class_id']) == ('traffic_light', class_id)
    assert (crop['class_source'], crop['class_validated']) == (DETECTOR_CLASS_SOURCE, False)
    assert crop['detector_class_name'] == 'traffic_light'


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


def _profile(parent_classes: frozenset[str]) -> DetectionProfile:
    return DetectionProfile(
        name='plates',
        detector_model=DETECTOR[0],
        detector_version=DETECTOR[1],
        assigns_class=True,
        input_size=640,
        confidence_floor=0.25,
        parent_classes=parent_classes,
    )


def _region_rows(project: uuid.UUID) -> list[tuple[str, str | None]]:
    """``(item_region_results.status, item_state.region_status)`` of every item of the project."""

    async def _read() -> list[tuple[str, str | None]]:
        async with async_session_factory()() as session, deployment_tx(session, 'read'):
            rows = await session.execute(
                text(
                    'SELECT r.status, s.region_status FROM item_region_results r '
                    'JOIN item_state s USING (item_key) WHERE r.project_id = :p ORDER BY r.item_key'
                ),
                {'p': project},
            )
            return [(r[0], r[1]) for r in rows]

    return asyncio.run(_read())


def test_ingest_with_a_region_profile_seeds_the_new_items_pending(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The region worker polls ``item_region_results`` for a pending status; an ingest under an
    active profile writes one for each new item in its scope, so the stage has work."""
    from src.services.curation import item_doc

    monkeypatch.setattr(item_doc, 'get_active_region_profile', lambda: _profile(frozenset()))
    [outcome] = asyncio.run(commit_group(_service(), [_prepared('seeded', world.dims)]))
    assert outcome.result.status == 'success', outcome.result

    assert _region_rows(world.record.id) == [('pending_detection', 'pending_detection')] * 2


def test_ingest_without_a_region_profile_or_outside_its_scope_seeds_nothing(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.curation import item_doc

    [first] = asyncio.run(commit_group(_service(), [_prepared('no-profile', world.dims)]))
    assert first.result.status == 'success', first.result
    assert _region_rows(world.record.id) == []

    # the detected cars are outside a profile whose parents name only buses
    monkeypatch.setattr(item_doc, 'get_active_region_profile', lambda: _profile(frozenset({'bus'})))
    [second] = asyncio.run(commit_group(_service(), [_prepared('out-of-scope', world.dims)]))
    assert second.result.status == 'success', second.result
    assert _region_rows(world.record.id) == []
