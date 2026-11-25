"""A person takes a wrong match away: the claim removes it, a rebuilt fold and a re-run of the build
leave it removed, and undo brings it back (database tier, pending the wave run)."""

from __future__ import annotations

import asyncio
from typing import Any

import psycopg
import pytest
from _meanings_world import MeaningWorld, meaning_world

from src.db.repos.gallery_state import store_memberships
from src.services.library import operations
from src.services.library.meanings import remove


pytestmark = pytest.mark.db


@pytest.fixture
def w(pg: Any, bound_async_engine: Any) -> MeaningWorld:
    world = meaning_world(pg)
    world.meaning('beach')
    world.match('beach', [0, 1, 2], 0.4)
    return world


def _members(w: MeaningWorld) -> list[int]:
    with psycopg.connect(w.base.conninfo, autocommit=True) as conn:
        rows = conn.execute(
            "SELECT subject_key FROM membership_state WHERE entity_key = %s AND subject_kind = 'photo' "
            'ORDER BY subject_key',
            (w.keys['beach'],),
        ).fetchall()
        return [r[0] for r in rows]


def _count(w: MeaningWorld) -> int:
    with psycopg.connect(w.base.conninfo, autocommit=True) as conn:
        row = conn.execute(
            'SELECT member_count FROM entity_state WHERE entity_key = %s', (w.keys['beach'],)
        ).fetchone()
        assert row is not None
        return int(row[0])


def _remove(w: MeaningWorld, meaning_id: str, n: int) -> Any:
    return asyncio.run(remove.remove_match(w.project, meaning_id, w.base.ids[w.photo(n)]))


def _meaning_id(w: MeaningWorld) -> str:
    with psycopg.connect(w.base.conninfo, autocommit=True) as conn:
        row = conn.execute(
            'SELECT entity_id FROM entities WHERE entity_key = %s', (w.keys['beach'],)
        ).fetchone()
        assert row is not None
        return str(row[0])


def _refold(w: MeaningWorld) -> None:
    async def go(session: Any) -> None:
        await store_memberships(
            session, w.project, [(w.keys['beach'], w.photo(n)) for n in range(3)]
        )

    w.run(go)


def test_the_claim_removes_the_match_and_a_rebuilt_fold_and_a_rerun_keep_it_removed(
    w: MeaningWorld,
) -> None:
    done = _remove(w, _meaning_id(w), 1)
    assert (done.dry_run, done.n_photos, done.changes, done.job_id) == (
        False,
        1,
        {'removed': 1},
        None,
    )
    assert done.op_id is not None
    assert _members(w) == [w.photo(0), w.photo(2)]
    assert _count(w) == 2
    _refold(w)
    assert _members(w) == [w.photo(0), w.photo(2)], (
        'the machine edge is still there; the claim wins'
    )
    w.match('beach', [1], 0.9)  # the build runs again and finds the photo again
    assert _members(w) == [w.photo(0), w.photo(2)]
    assert _count(w) == 2


def test_undo_withdraws_the_claim_and_the_match_returns(w: MeaningWorld) -> None:
    done = _remove(w, _meaning_id(w), 1)
    asyncio.run(operations.undo_operation(w.project, done.op_id))
    assert _members(w) == [w.photo(0), w.photo(1), w.photo(2)]
    assert _count(w) == 3


def test_a_photo_that_is_not_a_match_is_404_and_writes_nothing(w: MeaningWorld) -> None:
    with pytest.raises(Exception, match=r'not a match|no thing') as caught:
        _remove(w, _meaning_id(w), 5)
    assert getattr(caught.value, 'status_code', None) == 404
    first = _remove(w, _meaning_id(w), 0)
    assert first.op_id is not None
    with pytest.raises(Exception, match=r'not a match|no thing') as again:
        _remove(w, _meaning_id(w), 0)
    assert getattr(again.value, 'status_code', None) == 404
    assert _members(w) == [w.photo(1), w.photo(2)]


@pytest.mark.parametrize('meaning_id', ['not-a-uuid', '3f2b8c1e-0000-4000-8000-000000000001'])
def test_an_unknown_thing_is_404(w: MeaningWorld, meaning_id: str) -> None:
    with pytest.raises(Exception, match=r'no thing') as caught:
        _remove(w, meaning_id, 0)
    assert getattr(caught.value, 'status_code', None) == 404
