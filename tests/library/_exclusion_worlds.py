"""The libraries the exclusion tests share: the eight-photo library of the surface tests (``world``,
``make_world``, the rule and the SQL helpers around it) and the people world's two rule helpers
(``_hide_june_first``, ``_shown``) that the core tests use. Every test imports them from here, never
from another test module."""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg

from src.db.repos.photo_state import store_photo_states
from src.db.repos.sum_compact import rebuild_tallies
from src.db.session import async_session_factory, project_tx
from src.domain.tallies import KIND_TIMELINE
from src.schemas.curation.library_curate import ExclusionRuleCreate
from src.services.library import exclusions


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_gf_seed import library_photos, library_project


if TYPE_CHECKING:
    from db._library_people_seed import PeopleWorld


PHOTOS = 8
BUCKET = '2019-06'


def _sql(pg: Any, statement: str, *args: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        cur = conn.execute(statement, args)
        return cur.fetchall() if cur.description else []


def _analyser(pg: Any, kind: str) -> int:
    _sql(
        pg,
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s) '
        'ON CONFLICT DO NOTHING',
        kind, f'excl-{kind}', '1', 'a' * 64,
    )  # fmt: skip
    return int(_sql(pg, 'SELECT analyser_id FROM analysers WHERE name = %s', f'excl-{kind}')[0][0])


def _person(pg: Any, project: uuid.UUID, grouping: int, name: str) -> tuple[int, str]:
    key, entity_id = _sql(
        pg,
        "INSERT INTO entities (project_id, kind, analyser_id) VALUES (%s, 'person', %s) "
        'RETURNING entity_key, entity_id',
        project, grouping,
    )[0]  # fmt: skip
    _sql(
        pg,
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'person', %s, 'active', 1, now())",
        key, project, name,
    )  # fmt: skip
    return int(key), str(entity_id)


def _face(pg: Any, project: uuid.UUID, photo: int, detector: int, person: int, state: str) -> None:
    (face,) = _sql(
        pg,
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
        "det_score, side_px) VALUES (%s, %s, gen_random_uuid(), %s, '{0.1,0.1,0.3,0.3}', "
        'array_fill(0.5::real, ARRAY[10]), 0.9, 80) RETURNING face_key',
        project, photo, detector,
    )[0]  # fmt: skip
    _sql(
        pg,
        'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
        'VALUES (%s, %s, %s, %s)',
        face, project, person, state,
    )  # fmt: skip


async def _refold(project: uuid.UUID, keys: list[int]) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await store_photo_states(session, project, keys)


def make_world(pg: Any) -> dict[str, Any]:
    """Eight photos of June 2019, all checked for faces; the person Ana holds a face on the first
    (assigned) and on the second (in the question band), Bo a face on the third."""
    project = library_project(pg, 'excl')
    keys = asyncio.run(library_photos(project, PHOTOS))
    detector, grouping = _analyser(pg, 'face_detector'), _analyser(pg, 'face_grouping')
    parser = _analyser(pg, 'capture_parser')
    for i, k in enumerate(keys):
        _sql(
            pg,
            'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, taken_local, '
            'taken_utc, offset_minutes, has_location, lat, lon) '
            "VALUES (%s, %s, %s, 'ok', %s, %s, 0, true, 38.7, -9.1)",
            k, project, parser, dt.datetime.combine(dt.date(2019, 6, 1 + i), dt.time(12)),
            dt.datetime.combine(dt.date(2019, 6, 1 + i), dt.time(12)),
        )  # fmt: skip
    asyncio.run(_refold(project, keys))
    ana, ana_id = _person(pg, project, grouping, 'Ana')
    bo, bo_id = _person(pg, project, grouping, 'Bo')
    _face(pg, project, keys[0], detector, ana, 'assigned')
    _face(pg, project, keys[1], detector, ana, 'suggested')
    _face(pg, project, keys[2], detector, bo, 'confirmed')
    for kind, analyser in (('face_detector', detector), ('face_grouping', grouping)):
        _sql(
            pg,
            'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
            "SELECT photo_key, project_id, %s, %s, 'done' FROM photos WHERE project_id = %s",
            kind, analyser, project,
        )  # fmt: skip
    ids = dict(
        _sql(
            pg,
            "SELECT photo_key, encode(uuid_send(image_id), 'hex') FROM photos WHERE project_id = %s",
            project,
        )
    )
    asyncio.run(rebuild_tallies(async_session_factory(), project, kinds=(KIND_TIMELINE,)))
    return {'project': project, 'keys': keys, 'ids': ids, 'ana': ana_id, 'bo': bo_id, 'pg': pg}


async def add_june_photo(world: dict[str, Any], day: int, at: dt.time = dt.time(12)) -> int:
    """One more photo of June 2019 (``day``), added the way every library write path adds one
    (``store_new_photos``: its two face ledger rows ``pending``, INTERFACE section 7), so it is not yet
    checked for faces. Its wire id joins ``world['ids']``. ``at`` is its time of day: the world's photos
    are taken at noon, and a memory keeps one photo of a burst (within seconds), so a photo meant to be a
    moment of its own is taken at another time."""
    import os

    from src.config.project_context import bind_project
    from src.db.repos.photos import NewPhoto
    from src.services.curation.ingest_index import store_new_photos
    from src.services.projects.records import record_from_row
    from src.services.projects.store import get_row

    pg, project = world['pg'], world['project']
    ((slug,),) = _sql(pg, 'SELECT slug FROM projects WHERE id = %s', project)
    record = record_from_row(await get_row(slug))
    image_id = uuid.uuid4().hex
    photo = NewPhoto(image_id, os.urandom(16), os.urandom(32), f'source/p/june-{day}.jpg', 10, 4, 3, 1, 'gpu', 'upload')  # fmt: skip
    with bind_project(record):
        async with async_session_factory()() as session, project_tx(session, project):
            answer = await store_new_photos(session, project, record.lock_key or 0, [photo])
    key = answer.stored[image_id]
    taken = dt.datetime.combine(dt.date(2019, 6, day), at)
    _sql(
        pg,
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, taken_local, '
        "taken_utc, offset_minutes, has_location, lat, lon) VALUES (%s, %s, %s, 'ok', %s, %s, 0, "
        'true, 38.7, -9.1)',
        key, project, _analyser(pg, 'capture_parser'), taken, taken,
    )  # fmt: skip
    await _refold(project, [key])
    await rebuild_tallies(async_session_factory(), project, kinds=(KIND_TIMELINE,))
    world['ids'][key] = image_id
    return key


async def create_person_rule(world: dict[str, Any], level: str, person: str = 'ana') -> Any:
    request = ExclusionRuleCreate.model_validate(
        {'subject_kind': 'person', 'subject': {'person_id': world[person]}, 'level': level}
    )
    async with async_session_factory()() as session:
        return (await exclusions.create_rule(session, world['project'], request)).rule


def _listed(world: dict[str, Any]) -> None:
    """Each person's stored photo count (the fixture writes the faces past the folds): the list
    shows a person with a photo only."""
    _sql(
        world['pg'],
        "UPDATE entity_state SET member_count = 1 WHERE project_id = %s AND kind = 'person'",
        world['project'],
    )


async def _june_first(world: dict[str, Any]) -> Any:
    """A hide rule over the first of June 2019: the first photo, Ana's assigned face."""
    request = ExclusionRuleCreate.model_validate(
        {
            'subject_kind': 'date_range',
            'subject': {'from': '2019-06-01', 'to': '2019-06-01'},
            'level': 'hide',
        }
    )
    async with async_session_factory()() as session:
        return (await exclusions.create_rule(session, world['project'], request)).rule


def _shown(world: PeopleWorld, photo_key: int, words: str) -> None:
    world.sql(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
        'VALUES (%s, %s, 1, now()) ON CONFLICT DO NOTHING',
        photo_key,
        world.project,
    )
    world.sql(
        'INSERT INTO photo_search (photo_key, project_id, doc) '
        "VALUES (%s, %s, to_tsvector('simple', %s)) "
        'ON CONFLICT (photo_key) DO UPDATE SET doc = EXCLUDED.doc',
        photo_key,
        world.project,
        words,
    )


async def _hide_june_first(world: PeopleWorld) -> None:
    request = ExclusionRuleCreate.model_validate(
        {
            'subject_kind': 'date_range',
            'subject': {'from': '2019-06-01', 'to': '2019-06-01'},
            'level': 'hide',
        }
    )
    async with async_session_factory()() as session:
        await exclusions.create_rule(session, world.project, request)
