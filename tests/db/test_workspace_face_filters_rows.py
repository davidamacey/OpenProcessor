"""The face filters of a labeling project answer on seeded rows, and a workspace's faces stay free of people (card F7a).

Pending the wave run: needs PostgreSQL 18. Plan tests prove the indexes; this proves membership. Six items of one
workspace, one photo and one detection box each (the box is the left half of the photo, ``x`` 0 to 0.5):

* ``closed``: a closed-eyes face whose centre lies inside the box;
* ``outside``: a closed-eyes, blurry face whose centre lies outside the box (it does not count for the item);
* ``smiling``: a sharp, open-eyed, smiling face inside the box;
* ``soft``: a blurry, open-eyed face inside the box;
* ``bare``: no face; ``unjudged``: a face inside the box with no scores (``NULL``), as a photo read with expressions off.

The filters run as the training export selects (``export_reads.export_cohort``), so a filter that drops an item also
drops its crop from the export.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _item_read_support import new_project, seed_items
from _site_plan import connect, undone_session
from _storage_seed import analyser
from sqlalchemy import text

from src.db.repos import export_reads
from src.db.session import async_session_factory, project_tx
from src.domain.item_filter import ItemFilter
from src.services.curation.ingest_library import LibraryAnswer, LibraryPhoto
from src.services.curation.ingest_workspace_faces import store_workspace_faces


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

INSIDE = '{0.1,0.1,0.3,0.3}'
OUTSIDE = '{0.6,0.1,0.9,0.3}'
BOX = '{0.0,0.0,0.5,1.0}'
NAMES = ('closed', 'outside', 'smiling', 'soft', 'bare', 'unjudged')


@pytest.fixture(scope='module')
def world(pg: Any) -> tuple[uuid.UUID, dict[str, int]]:
    """``(project, item key by case name)``: six validated items, the detection boxes and the faces above."""
    with connect(pg) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=len(NAMES))
        conn.execute(
            'UPDATE item_state SET class_validated = true WHERE project_id = %s', (project,)
        )
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM items WHERE project_id = %s ORDER BY item_key', (project,)
            )
        ]
        detector = analyser(conn, 'detector', 'rows.faces', '1')
        face_detector = analyser(conn, 'face_detector', 'rows.faces', '1')
        conn.execute(
            'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox) '
            'SELECT project_id, photo_key, item_key, %s, %s::real[] FROM items WHERE project_id = %s',
            (detector, BOX, project),
        )
        faces = {
            'closed': (INSIDE, 90.0, 0.9, 0.1),
            'outside': (OUTSIDE, 1.0, 0.9, 0.9),
            'smiling': (INSIDE, 120.0, 0.0, 0.9),
            'soft': (INSIDE, 5.0, 0.0, 0.0),
            'unjudged': (INSIDE, None, None, None),
        }
        for name, key in zip(NAMES, keys, strict=True):
            if name not in faces:
                continue
            bbox, sharpness, eyes, smile = faces[name]
            conn.execute(
                'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, sharpness, eyes_closed, '
                'smile) SELECT project_id, photo_key, gen_random_uuid(), %s, %s::real[], %s, %s, %s '
                'FROM items WHERE item_key = %s',
                (face_detector, bbox, sharpness, eyes, smile, key),
            )
    return project, dict(zip(NAMES, keys, strict=True))


async def _exported(project: uuid.UUID, **fields: object) -> set[int]:
    async with async_session_factory()() as session, project_tx(session, project):
        statement = await export_reads.export_cohort(
            session, project, ItemFilter(**fields), excluded_detector_ids=()
        )
        return {r.item_key for r in await session.execute(statement)}


def _names(world: tuple[uuid.UUID, dict[str, int]], keys: set[int]) -> set[str]:
    by_key = {key: name for name, key in world[1].items()}
    return {by_key[k] for k in keys}


async def test_no_filter_exports_every_validated_item(world: Any) -> None:
    assert _names(world, await _exported(world[0])) == set(NAMES)


async def test_closed_eyes_keep_only_the_item_whose_face_inside_the_box_is_closed(
    world: Any,
) -> None:
    assert _names(world, await _exported(world[0], face_eyes='closed')) == {'closed'}


async def test_open_eyes_drop_the_closed_item_and_keep_an_item_with_no_face(world: Any) -> None:
    assert _names(world, await _exported(world[0], face_eyes='open')) == set(NAMES) - {'closed'}


async def test_a_closed_face_outside_the_box_does_not_count(world: Any) -> None:
    kept = _names(world, await _exported(world[0], face_eyes='closed'))
    assert 'outside' not in kept
    assert 'outside' in _names(world, await _exported(world[0], face_eyes='open'))


async def test_smiling_true_keeps_the_smiling_item_and_false_every_other(world: Any) -> None:
    assert _names(world, await _exported(world[0], face_smiling=True)) == {'smiling'}
    assert _names(world, await _exported(world[0], face_smiling=False)) == set(NAMES) - {'smiling'}


async def test_a_sharpness_floor_drops_the_soft_face_inside_the_box_only(world: Any) -> None:
    kept = _names(world, await _exported(world[0], min_face_sharpness=50.0))
    assert kept == set(NAMES) - {
        'soft'
    }  # the blurry face outside the box and an unmeasured face stay


async def test_the_filters_combine_as_an_and(world: Any) -> None:
    kept = await _exported(world[0], face_eyes='open', face_smiling=True, min_face_sharpness=50.0)
    assert _names(world, kept) == {'smiling'}


async def test_a_workspace_write_makes_faces_and_no_person_or_identity_row(world: Any) -> None:
    project, keys = world
    async with undone_session(project) as session:
        photo_key = (
            await session.execute(
                text('SELECT photo_key FROM items WHERE item_key = :k'), {'k': keys['bare']}
            )
        ).scalar_one()
        answer = LibraryAnswer(
            faces={
                'face_boxes': [[0.1, 0.1, 0.3, 0.4]],
                'face_landmarks': [[0.15, 0.2, 0.25, 0.2, 0.2, 0.28, 0.16, 0.35, 0.24, 0.35]],
                'face_scores': [0.97],
                'face_quality': [0.8],
                'face_sharpness': [55.0],
                'face_eyes_closed': [0.9],
                'face_smile': [0.1],
            },
            text=None,
            faces_status='done',
            expressions='done',
        )
        await store_workspace_faces(
            session, project, [LibraryPhoto(photo_key, 'b' * 32, 1000, 800, answer)]
        )
        counted = {
            table: (
                await session.execute(
                    text(f'SELECT count(*) FROM {table} WHERE project_id = :p'),
                    {'p': project},
                )
            ).scalar_one()
            for table in ('face_state', 'entities', 'photo_face_traits')
        }
        written = (
            await session.execute(
                text('SELECT count(*) FROM faces WHERE photo_key = :k'), {'k': photo_key}
            )
        ).scalar_one()
    assert written == 1
    assert counted == {'face_state': 0, 'entities': 0, 'photo_face_traits': 0}
