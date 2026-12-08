"""What a phone may see, on a real PostgreSQL (pending the wave run): the view rule itself, and every way a
photo leaves or re-enters the view reaching the phone as a line at the next stream (chapter 16 INTERFACE
sections 5 and 6, the gate row "Nothing hidden reaches a phone").

Photos come through the catalogue's own writer (``insert_photos``); state, faces, rules and the ledger are
written with the DML their writers run, as the superuser (a trigger sees a statement, not its caller). The
stream is read through the service the route calls (``feed.open_stream`` and ``feed.lines``).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from fixtures.job_rows import sql

from src.db.session import async_session_factory, project_tx
from src.services.library import query
from src.services.phone import view


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

TIMEOUT_S = 60


def _marks_helpers() -> Any:
    from tests.phone import test_sync_marks

    return test_sync_marks


def _in_view(project: uuid.UUID, keys: list[int]) -> set[int]:
    async def run() -> set[int]:
        async with async_session_factory()() as session, project_tx(session, project):
            scope = await query.library_scope(session, project)
            return await view.phone_view_keys(session, scope, keys)

    return asyncio.run(asyncio.wait_for(run(), TIMEOUT_S))


def test_shown_and_archived_are_in_view_and_hidden_and_trashed_are_not(pg: Any) -> None:
    helpers = _marks_helpers()
    project = helpers._library(pg)
    shown, archived, hidden, trashed = helpers._photos(project, 4)
    sql(pg, 'UPDATE photo_state SET archived = true WHERE photo_key = %s', archived)
    sql(pg, 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', hidden)
    sql(pg, 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', trashed)
    assert _in_view(project, [shown, archived, hidden, trashed]) == {shown, archived}


def test_a_person_rule_keeps_out_the_photos_not_yet_checked_for_faces(pg: Any) -> None:
    helpers = _marks_helpers()
    project = helpers._library(pg)
    checked, waiting = helpers._photos(project, 2)
    analyser = helpers._analyser(pg)
    sql(
        pg,
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "VALUES (%s, %s, 'face_detector', %s, 'done')",
        checked,
        project,
        analyser,
    )
    assert _in_view(project, [checked, waiting]) == {checked, waiting}
    helpers._rule(pg, project, 'person', {'entity_key': 1})
    assert _in_view(project, [checked, waiting]) == {checked}


def test_a_key_of_another_library_is_never_in_view(pg: Any) -> None:
    helpers = _marks_helpers()
    mine, theirs = helpers._library(pg), helpers._library(pg)
    (own,) = helpers._photos(mine, 1)
    (other,) = helpers._photos(theirs, 1)
    assert _in_view(mine, [own, other]) == {own}


# --- every way a photo leaves or re-enters the view reaches the phone at the next stream ----------------


def _feed() -> Any:
    from tests.phone import test_sync_feed

    return test_sync_feed


def _rule_rows(pg: Any, project: uuid.UUID) -> list[dict[str, Any]]:
    from src.db.queries.library_filter.exclusions import RULES_SQL

    rows = sql(pg, RULES_SQL.replace(':project', '%s'), project)
    names = (
        'rule_key', 'rule_id', 'subject_kind', 'subject', 'level', 'enabled', 'note', 'revision',
        'created_at', 'updated_at', 'entity_id',
    )  # fmt: skip
    return [dict(zip(names, r, strict=True)) for r in rows]


def _job(project: uuid.UUID, changes: list[dict[str, Any]]) -> int:
    """The marking job as the rule write starts it, run in place."""
    from src.services.phone import marks_job

    return asyncio.run(asyncio.wait_for(marks_job.mark_covered(project, changes), TIMEOUT_S))


def _person(pg: Any, project: uuid.UUID) -> tuple[int, uuid.UUID]:
    key, wire = sql(
        pg,
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'person') RETURNING entity_key, entity_id",
        project,
    )[0]
    sql(
        pg,
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'person', 'Ana', 'active', 1, now())",
        key,
        project,
    )
    return key, wire


def _processed(pg: Any, project: uuid.UUID, photos: list[int], analyser: int) -> None:
    for photo in photos:
        for kind in ('face_detector', 'face_grouping'):
            sql(
                pg,
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
                "VALUES (%s, %s, %s, %s, 'done')",
                photo,
                project,
                kind,
                analyser,
            )


def test_a_person_rule_its_faces_hidden_and_trashed_photos_all_become_delete_lines_and_the_rule_deleted_brings_them_back(
    pg: Any,
) -> None:
    from src.services.phone import marks_job

    helpers, feed = _marks_helpers(), _feed()
    project = helpers._library(pg)
    photos = helpers._photos(project, 6)
    analyser = helpers._analyser(pg)
    _processed(pg, project, photos, analyser)
    person, _wire = _person(pg, project)
    with_face, later_face, hidden, trashed, plain, other = photos
    face = helpers._face(pg, project, with_face, analyser)
    sql(
        pg,
        'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
        "VALUES (%s, %s, %s, 'confirmed')",
        face,
        project,
        person,
    )
    device_id = feed._device(pg, project)
    feed.ack_complete(project, device_id, feed.stream(project, device_id))

    helpers._rule(pg, project, 'person', {'entity_key': person})
    (rule,) = _rule_rows(pg, project)
    _job(project, [marks_job.change(rule['rule_id'], None)])
    late = helpers._face(pg, project, later_face, analyser)
    sql(
        pg,
        'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
        "VALUES (%s, %s, %s, 'assigned')",
        late,
        project,
        person,
    )
    sql(pg, 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', hidden)
    sql(pg, 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', trashed)
    lines = feed.stream(project, device_id)
    gone = {feed._image(pg, p) for p in (with_face, later_face, hidden, trashed)}
    assert feed._seen(lines) == dict.fromkeys(gone, 'photo.delete.v2')
    feed.ack_complete(project, device_id, lines)

    sql(pg, 'DELETE FROM exclusion_rules WHERE rule_key = %s', rule['rule_key'])
    _job(project, [marks_job.change(rule['rule_id'], rule)])
    back = feed._seen(feed.stream(project, device_id))
    assert back == {feed._image(pg, p): 'photo.v2' for p in (with_face, later_face)}
    assert feed._image(pg, plain) not in back
    assert feed._image(pg, other) not in back


def test_an_album_member_whose_photo_is_hidden_is_a_member_delete_line(pg: Any) -> None:
    helpers, feed = _marks_helpers(), _feed()
    project = helpers._library(pg)
    shown, hidden = helpers._photos(project, 2)
    album, album_id = helpers._album(pg, project)
    helpers._member(pg, project, album, shown)
    helpers._member(pg, project, album, hidden)
    device_id = feed._device(pg, project)
    kinds = ['photo.v2', 'album.v1', 'album_member.v1']
    first = feed.stream(project, device_id, kinds)
    members = {x.data.image_id: x.type for x in first if x.type.startswith('album_member')}
    assert set(members.values()) == {'album_member.v1'}
    feed.ack_complete(project, device_id, first)
    sql(pg, 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', hidden)
    lines = feed.stream(project, device_id, kinds)
    by_type = {(x.type, x.data.image_id) for x in lines if x.type.startswith('album_member')}
    assert by_type == {('album_member.delete.v1', feed._image(pg, hidden))}
    albums = [x for x in first if x.type == 'album.v1']
    assert [(a.data.album_id, a.data.count) for a in albums] == [(str(album_id), 2)]


def test_an_album_a_hide_rule_names_leaves_the_phone_with_its_members(pg: Any) -> None:
    from src.services.phone import marks_job

    helpers, feed = _marks_helpers(), _feed()
    project = helpers._library(pg)
    (photo,) = helpers._photos(project, 1)
    album, _album_id = helpers._album(pg, project)
    helpers._member(pg, project, album, photo)
    device_id = feed._device(pg, project)
    kinds = ['photo.v2', 'album.v1', 'album_member.v1']
    feed.ack_complete(project, device_id, feed.stream(project, device_id, kinds))
    helpers._rule(pg, project, 'album', {'entity_key': album})
    (rule,) = _rule_rows(pg, project)
    _job(project, [marks_job.change(rule['rule_id'], None)])
    types = {x.type for x in feed.stream(project, device_id, kinds)[:-1]}
    assert types == {'photo.delete.v2', 'album.delete.v1', 'album_member.delete.v1'}
