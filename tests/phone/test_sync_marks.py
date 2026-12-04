"""The marking triggers on a real PostgreSQL (pending the wave run): each write leaves exactly the marks of
chapter 16 INTERFACE section 4, and a write that changes nothing a phone sees leaves none.

Photos come through the photo catalogue's own writer (``insert_photos``, whose hook writes ``photo_state``)
and are refolded through ``store_photo_states``; the other tables are written with the DML their writers run
(a trigger sees a statement, not its caller), as the superuser, past row-level security. Marks are read
as the superuser, except where a test reads them as the application role.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import uuid
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fixtures.job_rows import make_project, sql

from src.db import phone_marks
from src.db.models.phone import MARK_ALBUM, MARK_ALBUM_MEMBER, MARK_PHOTO
from src.db.repos.photo_state import store_photo_states
from src.db.repos.photos import NewPhoto, insert_photos
from src.db.session import async_session_factory, project_tx


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
_app_plan = __import__('_app_plan')
_storage_seed = __import__('_storage_seed')

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60
_MARKS = (
    'SELECT kind, key1, key2, wire1, wire2, deleted, sync_xid::text::bigint FROM phone_sync_marks '
    'WHERE project_id = %s ORDER BY kind, key1, key2'
)


def _library(pg: Any) -> uuid.UUID:
    project = make_project(pg)
    sql(pg, "UPDATE projects SET kind = 'library' WHERE id = %s", project)
    return project


def _photos(project: uuid.UUID, n: int) -> list[int]:
    new = [
        NewPhoto(uuid.uuid4().hex, uuid.uuid4().bytes, uuid.uuid4().bytes * 2, f'store/p/{i}.jpg',
                 10, 4, 3, 1, 'gpu', 'upload')
        for i in range(n)
    ]  # fmt: skip

    async def run() -> list[int]:
        async with async_session_factory()() as session, project_tx(session, project):
            stored = await insert_photos(session, project, new)
        return sorted(stored.values())

    return asyncio.run(asyncio.wait_for(run(), TIMEOUT_S))


def _refold(project: uuid.UUID, keys: list[int]) -> None:
    async def run() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await store_photo_states(session, project, keys)

    asyncio.run(asyncio.wait_for(run(), TIMEOUT_S))


def _marks(pg: Any, project: uuid.UUID) -> list[tuple[Any, ...]]:
    return sql(pg, _MARKS, project)


def _xids(pg: Any, project: uuid.UUID) -> dict[tuple[int, int, int], int]:
    return {(r[0], r[1], r[2]): r[6] for r in _marks(pg, project)}


def _image_id(pg: Any, photo: int) -> uuid.UUID:
    return sql(pg, 'SELECT image_id FROM photos WHERE photo_key = %s', photo)[0][0]


def _analyser(pg: Any) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return int(_storage_seed.analyser(conn))


def _album(pg: Any, project: uuid.UUID) -> tuple[int, uuid.UUID]:
    key, wire = sql(
        pg,
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'album') RETURNING entity_key, entity_id",
        project,
    )[0]
    sql(
        pg,
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'album', 'Lisbon', 'active', 1, now())",
        key,
        project,
    )
    return key, wire


def _member(pg: Any, project: uuid.UUID, album: int, photo: int) -> None:
    sql(
        pg,
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, position) '
        "VALUES (%s, %s, 'photo', %s, 'human', 1)",
        album,
        project,
        photo,
    )


def _rule(pg: Any, project: uuid.UUID, kind: str, subject: dict[str, Any]) -> None:
    sql(
        pg,
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, revision) '
        "VALUES (%s, %s, %s::jsonb, 'hide', 1)",
        project,
        kind,
        json.dumps(subject),
    )


def _face(pg: Any, project: uuid.UUID, photo: int, analyser: int) -> int:
    return sql(
        pg,
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox) '
        "VALUES (%s, %s, gen_random_uuid(), %s, '{0.1,0.1,0.5,0.5}') RETURNING face_key",
        project,
        photo,
        analyser,
    )[0][0]


# --- T1: photo_state -----------------------------------------------------------------------------


def test_a_new_photo_is_marked_once_with_its_image_id(pg: Any) -> None:
    project = _library(pg)
    photos = _photos(project, 2)
    assert [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in _marks(pg, project)] == [
        (MARK_PHOTO, k, 0, _image_id(pg, k), None, False) for k in photos
    ]


def test_a_refold_that_changes_nothing_leaves_no_mark(pg: Any) -> None:
    project = _library(pg)
    photos = _photos(project, 2)
    before = _xids(pg, project)
    _refold(project, photos)
    assert _xids(pg, project) == before


def test_a_served_column_marks_the_photo_and_its_album_members_and_another_does_not(
    pg: Any,
) -> None:
    project = _library(pg)
    first, second = _photos(project, 2)
    album, _ = _album(pg, project)
    _member(pg, project, album, first)
    before = _xids(pg, project)
    sql(
        pg,
        'UPDATE photo_state SET utility_by_metadata = NOT utility_by_metadata WHERE photo_key = %s',
        first,
    )
    assert _xids(pg, project) == before
    sql(pg, 'UPDATE photo_state SET favourite = true WHERE photo_key = %s', first)
    after = _xids(pg, project)
    moved = {k for k in after if after[k] != before[k]}
    assert moved == {(MARK_PHOTO, first, 0), (MARK_ALBUM_MEMBER, album, first)}
    assert after[(MARK_PHOTO, second, 0)] == before[(MARK_PHOTO, second, 0)]


def test_a_copy_of_photo_rows_marks_them(pg: Any) -> None:
    project = _library(pg)
    (photo,) = _photos(project, 1)
    sql(pg, 'DELETE FROM phone_sync_marks WHERE project_id = %s', project)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        buffer = io.BytesIO()
        with conn.cursor().copy(
            'COPY (SELECT * FROM photo_state WHERE photo_key = %s) TO STDOUT', (photo,)
        ) as out:
            for chunk in out:
                buffer.write(chunk)
        conn.execute('DELETE FROM photo_state WHERE photo_key = %s', (photo,))
        with conn.cursor().copy('COPY photo_state FROM STDIN') as copy:
            copy.write(buffer.getvalue())
    assert [(r[0], r[1], r[5]) for r in _marks(pg, project)] == [(MARK_PHOTO, photo, False)]


# --- T2: photos DELETE -----------------------------------------------------------------------------


def test_an_erased_photo_leaves_a_tombstone_with_its_image_id_and_its_memberships_go(
    pg: Any,
) -> None:
    project = _library(pg)
    photo, kept = _photos(project, 2)
    image_id = _image_id(pg, photo)
    album, album_id = _album(pg, project)
    _member(pg, project, album, photo)
    sql(pg, 'DELETE FROM photos WHERE photo_key = %s', photo)
    marks = {(r[0], r[1], r[2]): (r[3], r[4], r[5]) for r in _marks(pg, project)}
    assert marks[(MARK_PHOTO, photo, 0)] == (image_id, None, True)
    assert marks[(MARK_ALBUM_MEMBER, album, photo)] == (album_id, image_id, True)
    assert marks[(MARK_PHOTO, kept, 0)][2] is False


def test_a_workspace_photo_is_never_marked(pg: Any) -> None:
    project = make_project(pg)
    _photos(project, 1)
    sql(pg, 'DELETE FROM photos WHERE project_id = %s', project)
    assert _marks(pg, project) == []


# --- T5, T6: albums and their members ---------------------------------------------------------------


def test_an_album_and_a_member_are_marked_with_their_wire_ids_and_a_deleted_album_leaves_tombstones(
    pg: Any,
) -> None:
    project = _library(pg)
    (photo,) = _photos(project, 1)
    album, album_id = _album(pg, project)
    _member(pg, project, album, photo)
    marks = {(r[0], r[1], r[2]): (r[3], r[4], r[5]) for r in _marks(pg, project)}
    assert marks[(MARK_ALBUM, album, 0)] == (album_id, None, False)
    assert marks[(MARK_ALBUM_MEMBER, album, photo)] == (album_id, _image_id(pg, photo), False)
    sql(pg, 'DELETE FROM entities WHERE entity_key = %s', album)
    deleted = {(r[0], r[1], r[2]): r[5] for r in _marks(pg, project)}
    assert deleted[(MARK_ALBUM, album, 0)] is True
    assert deleted[(MARK_ALBUM_MEMBER, album, photo)] is True
    assert deleted[(MARK_PHOTO, photo, 0)] is False


def test_a_member_of_an_album_a_hide_rule_names_marks_the_photo_too(pg: Any) -> None:
    project = _library(pg)
    photo, other = _photos(project, 2)
    album, _ = _album(pg, project)
    _rule(pg, project, 'album', {'entity_key': album})
    before = _xids(pg, project)
    _member(pg, project, album, photo)
    after = _xids(pg, project)
    assert after[(MARK_PHOTO, photo, 0)] != before[(MARK_PHOTO, photo, 0)]
    assert after[(MARK_PHOTO, other, 0)] == before[(MARK_PHOTO, other, 0)]


# --- T4, T9: faces and the face work, only under a person rule ------------------------------------


def test_faces_and_their_ledger_mark_nothing_without_a_person_rule_and_mark_the_photo_with_one(
    pg: Any,
) -> None:
    project = _library(pg)
    photo, quiet = _photos(project, 2)
    analyser = _analyser(pg)
    face = _face(pg, project, photo, analyser)
    sql(
        pg,
        "INSERT INTO face_state (face_key, project_id, person_state) VALUES (%s, %s, 'unassigned')",
        face,
        project,
    )
    ledger = (
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "VALUES (%s, %s, 'face_detector', %s, %s) "
        'ON CONFLICT (photo_key, kind) DO UPDATE SET state = EXCLUDED.state'
    )
    sql(pg, ledger, photo, project, analyser, 'pending')
    before = _xids(pg, project)
    sql(pg, ledger, photo, project, analyser, 'done')
    sql(pg, "UPDATE face_state SET person_state = 'suggested' WHERE face_key = %s", face)
    assert _xids(pg, project) == before

    _rule(pg, project, 'person', {'entity_key': 1})
    sql(pg, ledger, photo, project, analyser, 'pending')
    after_ledger = _xids(pg, project)
    assert after_ledger[(MARK_PHOTO, photo, 0)] != before[(MARK_PHOTO, photo, 0)]
    sql(pg, "UPDATE face_state SET person_state = 'confirmed' WHERE face_key = %s", face)
    after_face = _xids(pg, project)
    assert after_face[(MARK_PHOTO, photo, 0)] != after_ledger[(MARK_PHOTO, photo, 0)]
    sql(pg, 'UPDATE face_state SET assign_score = 0.5 WHERE face_key = %s', face)
    assert _xids(pg, project) == after_face
    sql(pg, 'DELETE FROM faces WHERE face_key = %s', face)
    after_delete = _xids(pg, project)
    assert after_delete[(MARK_PHOTO, photo, 0)] != after_face[(MARK_PHOTO, photo, 0)]
    assert after_delete[(MARK_PHOTO, quiet, 0)] == before[(MARK_PHOTO, quiet, 0)]


# --- T7, T8: what a photo row reads besides photo_state --------------------------------------------


def test_a_thumbnail_written_after_the_photo_marks_it_and_an_unchanged_rewrite_does_not(
    pg: Any,
) -> None:
    project = _library(pg)
    (photo,) = _photos(project, 1)
    analyser = _analyser(pg)
    before = _xids(pg, project)
    sql(
        pg,
        'INSERT INTO photo_derivatives (photo_key, project_id, analyser_id, thumbhash, aspect) '
        "VALUES (%s, %s, %s, '\\x0102', 1.5)",
        photo,
        project,
        analyser,
    )
    after = _xids(pg, project)
    assert after[(MARK_PHOTO, photo, 0)] != before[(MARK_PHOTO, photo, 0)]
    sql(pg, "UPDATE photo_derivatives SET grid_key = 'g' WHERE photo_key = %s", photo)
    assert _xids(pg, project) == after


def test_a_videos_length_marks_its_photo_and_a_rescan_that_keeps_it_does_not(pg: Any) -> None:
    """T7 for chapter 14's ``library_videos``: the tile serves ``duration_s``, which a changed file's
    rescan replaces without touching ``photo_state``."""
    project = _library(pg)
    (photo,) = _photos(project, 1)
    before = _xids(pg, project)
    sql(
        pg,
        'INSERT INTO library_videos (project_id, content_key, path, size_bytes, duration_s, photo_key) '
        "VALUES (%s, 'c-video', 'clips/a.mp4', 10, 4.5, %s)",
        project,
        photo,
    )
    inserted = _xids(pg, project)
    assert inserted[(MARK_PHOTO, photo, 0)] != before[(MARK_PHOTO, photo, 0)]
    sql(pg, 'UPDATE library_videos SET scanned_at = now() WHERE photo_key = %s', photo)
    assert _xids(pg, project) == inserted
    sql(pg, 'UPDATE library_videos SET duration_s = 6.0 WHERE photo_key = %s', photo)
    assert _xids(pg, project)[(MARK_PHOTO, photo, 0)] != inserted[(MARK_PHOTO, photo, 0)]


def test_a_place_and_a_file_of_the_photo_mark_it(pg: Any) -> None:
    project = _library(pg)
    (photo,) = _photos(project, 1)
    analyser = _analyser(pg)
    before = _xids(pg, project)
    sql(
        pg,
        'INSERT INTO photo_places (photo_key, project_id, analyser_id, country_code, locality) '
        "VALUES (%s, %s, %s, 'PT', 'Lisbon')",
        photo,
        project,
        analyser,
    )
    placed = _xids(pg, project)
    assert placed[(MARK_PHOTO, photo, 0)] != before[(MARK_PHOTO, photo, 0)]
    sql(
        pg,
        'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes) '
        "VALUES (%s, %s, 'raw', 'p/0.dng', 10)",
        photo,
        project,
    )
    assert _xids(pg, project)[(MARK_PHOTO, photo, 0)] != placed[(MARK_PHOTO, photo, 0)]


# --- T3, T10: decisions and the rule sources ------------------------------------------------------


def test_a_text_rule_source_marks_only_while_a_text_rule_hides(pg: Any) -> None:
    project = _library(pg)
    (photo,) = _photos(project, 1)
    write = "UPDATE photo_search SET doc = to_tsvector('simple', %s) WHERE photo_key = %s"
    before = _xids(pg, project)
    sql(pg, write, 'beach', photo)
    assert _xids(pg, project) == before
    _rule(pg, project, 'text', {'text': 'beach'})
    sql(pg, write, 'beach sunset', photo)
    assert _xids(pg, project)[(MARK_PHOTO, photo, 0)] != before[(MARK_PHOTO, photo, 0)]


# --- isolation and the backfill ---------------------------------------------------------------------


def test_marks_of_another_library_are_invisible_as_the_application_role(pg: Any) -> None:
    mine, theirs = _library(pg), _library(pg)
    _photos(mine, 1)
    _photos(theirs, 1)
    with psycopg.connect(pg.conninfo('super')) as conn, _app_plan.as_app(conn, mine) as app:
        seen = {r[0] for r in app.execute('SELECT DISTINCT project_id FROM phone_sync_marks')}
    assert seen == {mine}


def test_the_backfill_marks_every_existing_subject_once(pg: Any) -> None:
    project = _library(pg)
    photos = _photos(project, 3)
    album, _ = _album(pg, project)
    _member(pg, project, album, photos[0])
    _member(pg, project, album, photos[1])
    expected = [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in _marks(pg, project)]
    with psycopg.connect(pg.conninfo('super')) as conn, conn.transaction(force_rollback=True):
        conn.execute('DELETE FROM phone_sync_marks')
        for statement in phone_marks.BACKFILL:
            conn.execute(statement)
        rows = conn.execute(_MARKS, (project,)).fetchall()
    assert [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows] == expected
    assert len(expected) == 3 + 1 + 2


# --- the photos UPDATE trigger: a changed content marks the photo (0046) --------------------------


def test_a_changed_content_marks_the_photo_and_a_bookkeeping_update_does_not(pg: Any) -> None:
    project = _library(pg)
    first, _ = _photos(project, 2)
    before = _xids(pg, project)
    sql(pg, 'UPDATE photos SET checked_at = now() WHERE project_id = %s', project)
    sql(pg, "UPDATE photos SET source_state = 'present' WHERE project_id = %s", project)
    sql(
        pg,
        'UPDATE photos SET imohash = imohash, content_sha256 = content_sha256 WHERE photo_key = %s',
        first,
    )
    assert _xids(pg, project) == before
    sql(
        pg,
        "UPDATE photos SET content_sha256 = decode(repeat('ab', 32), 'hex') WHERE photo_key = %s",
        first,
    )
    after = _xids(pg, project)
    assert {k for k in after if after[k] != before[k]} == {(MARK_PHOTO, first, 0)}
    assert _image_id(pg, first) == _marks(pg, project)[0][3]  # the id did not change


def test_one_bulk_update_marks_only_the_rows_whose_content_changed_in_one_transaction(
    pg: Any,
) -> None:
    project = _library(pg)
    photos = _photos(project, 5)
    changed = photos[:3]
    before = _xids(pg, project)
    sql(
        pg,
        'UPDATE photos SET content_sha256 = CASE WHEN photo_key = ANY(%s) '
        "THEN decode(lpad(to_hex(photo_key), 64, 'c'), 'hex') ELSE content_sha256 END, checked_at = now() "
        'WHERE project_id = %s',
        changed,
        project,
    )
    after = _xids(pg, project)
    moved = {k for k in after if after[k] != before[k]}
    assert moved == {(MARK_PHOTO, k, 0) for k in changed}
    assert len({after[k] for k in moved}) == 1  # one statement, one transaction id for all of them
