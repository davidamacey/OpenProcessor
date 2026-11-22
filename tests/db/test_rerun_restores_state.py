"""A re-detect keeps what a person decided and leaves no stale vector (15a section 4.5, slice S8d).

On a real record: a photo is ingested with two detected cars, a person labels one and moves the
other, and the photo is detected again with every box jittered (``index_items``'s group path with a
``Replaces`` of the detectors, as ``redetect_image`` calls it). The claimed items keep their class,
their box and their wire id; the unclaimed ones are replaced by the new detections; every item's vector
stands against the token of the box the item has now; a detector outside the run's list keeps its
detection. Pending the wave run (PostgreSQL 18 with the 0017e schema and the ``op_vector`` role).
"""

from __future__ import annotations

import asyncio
import dataclasses
import uuid
from typing import Any

import numpy as np
import psycopg
import pytest
import test_ingest_record as ingest

from src.db.repos.embedding_spaces import list_spaces
from src.db.session import async_session_factory, deployment_tx
from src.db.vector_ddl import qualified_of
from src.domain.embedding_spaces import Target
from src.domain.item_geometry import crop_revision
from src.services.curation.ingest_index import commit_group
from src.services.curation.ingest_rerun import Replaces
from src.services.curation.item_geometry import edit_geometry
from src.services.curation.label_ops.record import builder_for, write_recorded
from src.services.curation.label_ops.store import NewLabelOp
from src.services.record.human import HUMAN_LABEL_WRITER


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

CAR = {'class_id': 0, 'class_name': 'car'}
JITTER = 0.01


def _registry(pg_env: Any, project: uuid.UUID) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 1) '
            'ON CONFLICT DO NOTHING',
            (project,),
        )
        conn.execute(
            'INSERT INTO project_classes (project_id, class_id, name, name_key) '
            "VALUES (%s, 0, 'car', 'car') ON CONFLICT DO NOTHING",
            (project,),
        )


def _label(crop_id: str) -> None:
    spec = {
        'kind': 'label',
        'class_id': CAR['class_id'],
        'class_name': CAR['class_name'],
        'label_source': 'human',
        'writer': HUMAN_LABEL_WRITER,
    }
    op = NewLabelOp(
        kind='label',
        writer=HUMAN_LABEL_WRITER,
        class_name='car',
        class_id=0,
        label_source='human',
        target='crop_ids',
        selected=1,
    )
    asyncio.run(write_recorded([crop_id], op=op, build_for=builder_for(spec), job_id=None))


def _rerun_of(photo: Any, *, detector: tuple[str, str] | None = None) -> Any:
    """The same stored photo detected again: every box jittered, ids new, the detectors replaced."""
    items = []
    for item in photo.items:
        moved = dataclasses.replace(item)
        moved.pe_embedding = np.full_like(item.pe_embedding, 0.25)
        moved.embedding_state = item.embedding_state
        if detector is not None:
            moved.box_detector, moved.box_detector_version = detector
        items.append(moved)
    bnorms = [[b[0] + JITTER, b[1] + JITTER, b[2] + JITTER, b[3] + JITTER] for b in photo.bnorms]
    return dataclasses.replace(
        photo,
        ctx=dataclasses.replace(photo.ctx, created=False),
        items=items,
        cids=[uuid.uuid4().hex for _ in items],
        bnorms=bnorms,
        replaces=Replaces(detectors=True),
    )


def _state(pg_env: Any, project: uuid.UUID) -> dict[str, dict[str, Any]]:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT replace(s.crop_id::text, %s, %s), s.class_id, s.class_source, s.bbox, '
            's.item_key FROM item_state s WHERE s.project_id = %s',
            ('-', '', project),
        ).fetchall()
    return {
        r[0]: {'class_id': r[1], 'source': r[2], 'bbox': [float(v) for v in r[3]], 'key': r[4]}
        for r in rows
    }


def _vectors(world: Any, pg_env: Any) -> dict[int, int]:
    async def table() -> str:
        async with async_session_factory()() as session, deployment_tx(session, 'spaces'):
            spaces = await list_spaces(session, world.record.id, live_only=True)
        space = next(s for s in spaces if s.target is Target.ITEM)
        return qualified_of(world.record.lock_key, space)

    name = asyncio.run(table())
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        return dict(conn.execute(f'SELECT subject_key, input_rev FROM {name}').fetchall())


world = ingest.world  # the project and its record, as the ingest tests make them


@pytest.fixture
def stored(world: Any, pg_env: Any) -> Any:
    photo = ingest._prepared('rerun', world.dims)
    [first] = asyncio.run(commit_group(ingest._service(), [photo]))
    assert first.result.status == 'success', first.result
    _registry(pg_env, world.record.id)
    return photo, first.crop_ids


def test_a_redetect_keeps_a_labelled_item_and_replaces_the_unclaimed_one(
    world: Any, pg_env: Any, stored: Any
) -> None:
    photo, (kept, unclaimed) = stored
    _label(kept)

    [again] = asyncio.run(commit_group(ingest._service(), [_rerun_of(photo)]))

    assert again.result.status == 'success', again.result
    state = _state(pg_env, world.record.id)
    assert kept in state, 'the labelled item keeps its wire id'
    assert (state[kept]['class_id'], state[kept]['source']) == (0, 'human')
    assert unclaimed not in state, 'an item no claim holds is replaced by the new detection'
    assert len(state) == 2


def test_a_labelled_item_keeps_its_box_and_every_vector_stands_against_the_box_of_its_item(
    world: Any, pg_env: Any, stored: Any
) -> None:
    photo, (kept, _unclaimed) = stored
    _label(kept)
    before = _state(pg_env, world.record.id)[kept]['bbox']

    asyncio.run(commit_group(ingest._service(), [_rerun_of(photo)]))

    state = _state(pg_env, world.record.id)
    assert state[kept]['bbox'] == pytest.approx(before), 'a person decided the box: it stays'
    vectors = _vectors(world, pg_env)
    for crop, row in state.items():
        assert vectors[row['key']] == crop_revision(row['bbox']), crop


def test_a_person_moved_item_keeps_its_box_and_its_vector(
    world: Any, pg_env: Any, stored: Any
) -> None:
    photo, (kept, _unclaimed) = stored
    moved = asyncio.run(
        edit_geometry(kept, bbox=[0.5, 0.5, 0.7, 0.7], expected_revision=0, drop_region_box_ids=[])
    )
    assert moved.item['geometry_revision'] == 1
    key = _state(pg_env, world.record.id)[kept]['key']
    vector_before = _vectors(world, pg_env).get(key)

    asyncio.run(commit_group(ingest._service(), [_rerun_of(photo)]))

    state = _state(pg_env, world.record.id)
    assert state[kept]['bbox'] == pytest.approx([0.5, 0.5, 0.7, 0.7])
    assert _vectors(world, pg_env).get(key) == vector_before


def test_a_detection_of_a_detector_outside_the_runs_list_is_kept(
    world: Any, pg_env: Any, stored: Any
) -> None:
    """A re-run replaces the detections of the service's own detectors only: with a list that names
    another detector and nothing found, the photo's items of the first one stay."""
    photo, ids = stored
    other = ingest._service()
    other.profile = dataclasses.replace(other.profile, detector_model='det-b', detector_version='2')
    nothing = dataclasses.replace(_rerun_of(photo), items=[], cids=[], bnorms=[], box_vars=[])

    [again] = asyncio.run(commit_group(other, [nothing]))

    assert again.result.status == 'success', again.result
    assert set(ids) <= set(_state(pg_env, world.record.id))
