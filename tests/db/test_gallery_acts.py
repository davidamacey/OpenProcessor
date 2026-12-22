"""Gallery acts against a real PostgreSQL (pending the wave run).

Two sessions hearting one photo both land and fold once; a replayed operation folds to the same row;
row-level security keeps every writer inside its project; an act and an erasure chunk on the same photo
end without a deadlock in either order, and the month counts still match the rows.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any

import psycopg
import pytest
from _library_gf_seed import (
    TIMELINE_NOW,
    builder_for,
    library_photos,
    library_project,
    timeline_of_rows,
)
from _storage_seed import analyser
from sqlalchemy import select

from src.db.models.photos import Photo
from src.db.repos import photo_state
from src.db.repos.state import store_states
from src.db.repos.upserts import any_of
from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import Empty, FlagSet
from src.services.record import human


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

HEART = builder_for(ClaimKind.FAVOURITE_SET, FlagSet(value=True))
UNHEART = builder_for(ClaimKind.FAVOURITE_SET, FlagSet(value=False))
TIMEOUT_S = 60


def _row(pg: Any, photo_key: int) -> tuple[Any, ...] | None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            'SELECT favourite, hidden, trashed_at IS NOT NULL, revision FROM photo_state '
            'WHERE photo_key = %s',
            (photo_key,),
        ).fetchone()


def _claims(pg: Any, photo_key: int) -> int:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            "SELECT count(*) FROM claims WHERE photo_key = %s AND subject_kind = 'photo'",
            (photo_key,),
        ).fetchone()
    assert row is not None
    return int(row[0])


def _heart_one(project: Any, photo_key: int) -> Any:
    return human.run_gallery_one(
        project,
        kind='annotate',
        params={},
        subjects=human.GallerySubjects(photo_keys=(photo_key,)),
        build_for=HEART,
    )


def test_two_sessions_hearting_one_photo_end_with_both_claims_and_one_fold(pg) -> None:
    project = library_project(pg, 'two-hearts')

    async def scenario() -> list[Any]:
        (key,) = await library_photos(project, 1)
        async with asyncio.timeout(TIMEOUT_S), asyncio.TaskGroup() as group:
            tasks = [group.create_task(_heart_one(project, key)) for _ in range(2)]
        return [key, *(t.result() for t in tasks)]

    key, *results = asyncio.run(scenario())
    assert {r.status for r in results} == {'written'}
    assert _claims(pg, key) == 2
    assert _row(pg, key) == (True, False, False, 2)


def test_a_replayed_operation_folds_to_the_same_row_and_appends_nothing(pg) -> None:
    project = library_project(pg, 'replay')

    async def scenario() -> tuple[list[int], Any, Any]:
        keys = await library_photos(project, 5)
        first = await human.run_gallery_act(
            project, kind='annotate', params={}, photo_keys=keys, build_for=HEART
        )
        again = await human.write_gallery_act(
            project, first.op_id, params={}, photo_keys=keys, build_for=HEART
        )
        return keys, first, again

    keys, first, again = asyncio.run(scenario())
    assert (first.appended, again.appended, again.written) == (5, 0, 5)
    assert [_row(pg, k) for k in keys] == [(True, False, False, 1)] * 5


def test_row_security_keeps_every_writer_inside_its_project(pg) -> None:
    mine, theirs = library_project(pg, 'mine'), library_project(pg, 'theirs')

    async def scenario() -> tuple[int, Any, int, Any]:
        (other,) = await library_photos(theirs, 1)
        refused = await _heart_one(mine, other)
        async with async_session_factory()() as session, project_tx(session, mine):
            seen = await human.lock_gallery(
                session, mine, human.GallerySubjects(photo_keys=(other,))
            )
        bulk = await human.run_gallery_act(
            mine, kind='annotate', params={}, photo_keys=[other], build_for=HEART
        )
        return other, refused, len(seen.photos), bulk

    other, refused, locked, bulk = asyncio.run(scenario())
    assert refused == human.GalleryOneResult(None, 'missing')
    assert locked == 0
    assert (bulk.written, bulk.missing.photo_keys) == (0, (other,))
    assert _claims(pg, other) == 0
    assert _row(pg, other) == (False, False, False, 0)


def _queued_job(pg: Any, project: Any) -> uuid.UUID:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, 'library_bulk_op', 'interactive', 'queued', interval '1 day', 'test') "
            'RETURNING id',
            (project,),
        ).fetchone()
    assert row is not None
    return row[0]


async def _queued_act(pg: Any, project: Any) -> uuid.UUID:
    job = _queued_job(pg, project)
    async with async_session_factory()() as session, project_tx(session, project):
        return await human.open_operation(
            session,
            project,
            kind='annotate',
            created_by=human.LIBRARY_WRITER,
            params={},
            job_id=job,
        )


def _write(project: Any, op: uuid.UUID, keys: list[int], build_for: Any) -> Any:
    return human.write_gallery_act(project, op, params={}, photo_keys=keys, build_for=build_for)


def test_a_queued_act_leaves_what_the_person_changed_after_asking_for_it(pg) -> None:
    project = library_project(pg, 'queued-later')

    async def scenario() -> tuple[list[int], Any]:
        changed, untouched = await library_photos(project, 2)
        op = await _queued_act(pg, project)
        await human.run_gallery_one(
            project,
            kind='annotate',
            params={},
            subjects=human.GallerySubjects(photo_keys=(changed,)),
            build_for=UNHEART,
        )
        result = await _write(project, op, [changed, untouched], HEART)
        return [changed, untouched], result

    (changed, untouched), result = asyncio.run(scenario())
    assert result.written == 1
    assert _row(pg, changed) == (False, False, False, 1)
    assert _row(pg, untouched) == (True, False, False, 1)


def test_an_earlier_queued_act_that_ran_late_does_not_stop_a_newer_one(pg) -> None:
    project = library_project(pg, 'queued-order')

    async def scenario() -> tuple[int, Any]:
        (key,) = await library_photos(project, 1)
        older = await _queued_act(pg, project)
        newer = await _queued_act(pg, project)
        await _write(project, older, [key], HEART)
        return key, await _write(project, newer, [key], UNHEART)

    key, result = asyncio.run(scenario())
    assert result.written == 1
    assert _row(pg, key) == (False, False, False, 2)


async def _erase_chunk(project: Any, photo_key: int) -> None:
    """What an erasure chunk does to the record of a photo: the photos ``FOR UPDATE`` (rank 5), then
    ``store_states(delete_photos=...)``, which reverses the month counts first."""
    async with async_session_factory()() as session, project_tx(session, project):
        await session.execute(
            select(Photo.photo_key)
            .where(any_of(Photo.photo_key, [photo_key]))
            .order_by(Photo.photo_key)
            .with_for_update()
        )
        await store_states(session, project, delete_photos=[photo_key])


def _trash_one(project: Any, photo_key: int) -> Any:
    return human.run_gallery_one(
        project,
        kind='trash',
        params={},
        subjects=human.GallerySubjects(photo_keys=(photo_key,)),
        build_for=builder_for(ClaimKind.TRASHED, Empty()),
    )


@pytest.mark.parametrize('act_first', [True, False])
def test_an_act_and_an_erasure_chunk_on_one_photo_end_without_a_deadlock(pg, act_first) -> None:
    project = library_project(pg, 'erase-race')

    async def scenario() -> None:
        keys = await library_photos(project, 20)
        for key in keys:
            steps = [_trash_one(project, key), _erase_chunk(project, key)]
            if not act_first:
                steps.reverse()
            async with asyncio.timeout(TIMEOUT_S), asyncio.TaskGroup() as group:
                for step in steps:
                    group.create_task(step)

    asyncio.run(scenario())
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(TIMELINE_NOW, (project,)).fetchall() == timeline_of_rows(conn, project)


PAUSED = 'paused-writer'


def _pause_after(monkeypatch: pytest.MonkeyPatch, name: str, gate: asyncio.Event) -> None:
    """The writer task named :data:`PAUSED` waits on ``gate`` right after ``photo_state.<name>`` has
    read: the window in which a second writer can commit before the first one upserts."""
    real = getattr(photo_state, name)

    async def paused(*args: Any, **kwargs: Any) -> Any:
        found = await real(*args, **kwargs)
        task = asyncio.current_task()
        if task is not None and task.get_name() == PAUSED:
            await gate.wait()
        return found

    monkeypatch.setattr(photo_state, name, paused)


async def _capture(project: Any, photo_key: int, parser: int, lat: float) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await store_states(
            session,
            project,
            capture=[
                {'photo_key': photo_key, 'analyser_id': parser, 'exif_status': 'ok', 'lat': lat,
                 'lon': lat, 'has_location': True}
            ],
        )  # fmt: skip


def _hide_one(project: Any, photo_key: int) -> Any:
    return human.run_gallery_one(
        project,
        kind='annotate',
        params={},
        subjects=human.GallerySubjects(photo_keys=(photo_key,)),
        build_for=builder_for(ClaimKind.HIDDEN_SET, FlagSet(value=True)),
    )


async def _race(first: Any, second: Any, gate: asyncio.Event) -> None:
    """``first`` runs as the paused writer; ``second`` gets two seconds to commit (it may instead wait
    on a lock ``first`` holds), then ``first`` goes on."""
    async with asyncio.timeout(TIMEOUT_S), asyncio.TaskGroup() as group:
        group.create_task(first, name=PAUSED)
        await asyncio.sleep(0.2)
        other = group.create_task(second)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(other), 2)
        gate.set()


@pytest.mark.parametrize('capture_first', [True, False])
def test_a_capture_write_racing_an_act_loses_neither(pg, monkeypatch, capture_first) -> None:
    """A re-read (or a purge) that read the claims before a hide committed must not unhide the photo,
    and an act that read the capture before a purge committed must not write the old position back:
    the end row is the fold of the committed record."""
    project = library_project(pg, 'capture-race')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        parser = analyser(conn, kind='capture_parser', name='capture', version='2')
    gate = asyncio.Event()
    _pause_after(monkeypatch, 'load_photo_claims' if capture_first else '_inputs', gate)

    async def scenario() -> int:
        (key,) = await library_photos(project, 1)
        await _capture(project, key, parser, 10.0)
        capture, hide = _capture(project, key, parser, 20.0), _hide_one(project, key)
        await (_race(capture, hide, gate) if capture_first else _race(hide, capture, gate))
        return key

    key = asyncio.run(scenario())
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT hidden, lat FROM photo_state WHERE photo_key = %s', (key,)
        ).fetchone()
    assert row == (True, 20.0)


def test_a_title_read_from_the_file_reaches_word_search_in_the_same_write(pg) -> None:
    """The photo_state writer refreshes ``photo_search`` for a new photo and a changed title, so the
    metadata re-read keeps word search current with no call of its own."""
    project = library_project(pg, 'search-copy')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        parser = analyser(conn, kind='capture_parser', name='capture', version='3')

    async def scenario() -> int:
        (key,) = await library_photos(project, 1)
        async with async_session_factory()() as session, project_tx(session, project):
            await store_states(
                session,
                project,
                capture=[
                    {'photo_key': key, 'analyser_id': parser, 'exif_status': 'ok',
                     'title': 'Lisbon tram'}
                ],
            )  # fmt: skip
        return key

    key = asyncio.run(scenario())
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            "SELECT doc @@ to_tsquery('simple', 'tram') FROM photo_search WHERE photo_key = %s",
            (key,),
        ).fetchone()
    assert row == (True,)


def test_erasing_a_photo_takes_it_out_of_its_albums_and_their_member_count(pg) -> None:
    """The erasure path drops the photo's ``membership_state`` rows through the one membership writer,
    which moves ``member_count`` with them; the album is made once by a creating builder."""
    from src.db.repos.entities import create_entity
    from src.domain import claim_builders_entity as entity

    project = library_project(pg, 'erase-member')

    async def new_album_for(session: Any, op_id: str) -> Any:
        album = await create_entity(session, project, 'album', op_id=op_id)
        return lambda seen: [
            entity.entity_created(album.entity_key, kind='album', name='Trip', op_id=op_id),
            *(
                entity.member_added(album.entity_key, photo_key=k, photo_id='ab' * 16, op_id=op_id)
                for k in sorted(seen.photos)
            ),
        ]

    async def scenario() -> list[int]:
        keys = await library_photos(project, 2)
        await human.run_gallery_act(
            project, kind='album_add', params={}, photo_keys=keys, build_for=new_album_for
        )
        await _erase_chunk(project, keys[0])
        return keys

    keys = asyncio.run(scenario())
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        counts = conn.execute(
            "SELECT member_count FROM entity_state WHERE project_id = %s AND kind = 'album'",
            (project,),
        ).fetchall()
        members = conn.execute(
            'SELECT subject_key FROM membership_state WHERE project_id = %s ORDER BY subject_key',
            (project,),
        ).fetchall()
    assert counts == [(1,)]
    assert members == [(keys[1],)]
