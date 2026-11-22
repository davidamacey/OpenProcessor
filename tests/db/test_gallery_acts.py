"""Gallery acts against a real PostgreSQL (pending the wave run).

Two sessions hearting one photo both land and fold once; a replayed operation folds to the same row;
row-level security keeps every writer inside its project; an act and an erasure chunk on the same photo
end without a deadlock in either order, and the month counts still match the rows.
"""

from __future__ import annotations

import asyncio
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
from sqlalchemy import select

from src.db.models.photos import Photo
from src.db.repos.state import store_states
from src.db.repos.upserts import any_of
from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import Empty, FlagSet
from src.services.record import human


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

HEART = builder_for(ClaimKind.FAVOURITE_SET, FlagSet(value=True))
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
