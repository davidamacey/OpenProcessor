"""The selection resolver: named photos, a filter with its months and ``undated``, or both in one call,
as ascending chunks of at most 1,000 keys; unknown and foreign ids are ``missing``; the watermark and a
resumed walk (database tests, pending the wave run, except the wire form)."""

from __future__ import annotations

import datetime as dt
import sys
import uuid
from pathlib import Path
from typing import Any

import psycopg
import pytest
from pydantic import ValidationError

from src.db.repos.sum_compact import rebuild_tallies
from src.db.session import async_session_factory, project_tx
from src.domain.tallies import KIND_TIMELINE
from src.schemas.curation.library_organise import LibraryFilter, LibrarySelection
from src.services.library import query


# the library seed of tests/db (as tests/config_store/conftest.py reaches it)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_gf_seed import library_photos, library_project


PHOTOS = 2_400
# photo i (1-based, key order): January 2019 when i % 3 == 0, February when 1, no date when 2


def _month_of(i: int) -> dt.datetime | None:
    return {
        0: dt.datetime.fromisoformat(f'2019-01-{1 + i % 28:02d}T00:00'),
        1: dt.datetime.fromisoformat(f'2019-02-{1 + i % 28:02d}T00:00'),
    }.get(i % 3)


def test_ids_and_a_filter_may_come_together() -> None:
    both = LibrarySelection(image_ids=['a' * 32], filter=LibraryFilter(), buckets=['2019-06'])
    assert both.image_ids == ['a' * 32]


def test_a_selection_needs_ids_or_a_filter_and_buckets_need_a_filter() -> None:
    with pytest.raises(ValidationError, match='image_ids, a filter or both'):
        LibrarySelection()
    with pytest.raises(ValidationError, match='buckets narrow a filter'):
        LibrarySelection(image_ids=['a' * 32], buckets=['2019-06'])


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> dict[str, Any]:
    import asyncio

    project = library_project(pg, 'sel')
    other = library_project(pg, 'sel-other')
    keys = asyncio.run(library_photos(project, PHOTOS))
    foreign = asyncio.run(library_photos(other, 3))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE photo_state s SET taken_local = v.t FROM unnest(%s::bigint[], %s::timestamp[]) '
            'AS v(k, t) WHERE s.photo_key = v.k',
            (keys, [_month_of(i) for i in range(1, len(keys) + 1)]),
        )
        ids: dict[int, str] = dict(
            conn.execute(
                'SELECT photo_key, encode(uuid_send(image_id), %s) FROM photos '
                'WHERE photo_key = ANY(%s)',
                ('hex', keys + foreign),
            ).fetchall()
        )
    # the dates were written beside the one photo_state writer: correct the month counts it keeps
    asyncio.run(rebuild_tallies(async_session_factory(), project, kinds=(KIND_TIMELINE,)))
    return {'project': project, 'keys': keys, 'foreign': foreign, 'ids': ids}


def _months(world: dict[str, Any], *wanted: int) -> list[int]:
    return [k for i, k in enumerate(world['keys'], start=1) if i % 3 in wanted]


async def _resolve(world: dict[str, Any], selection: LibrarySelection, **kw: Any) -> list[Any]:
    async with async_session_factory()() as session, project_tx(session, world['project']):
        scope = await query.library_scope(session, world['project'])
        return [c async for c in query.resolve_selection(session, scope, selection, **kw)]


async def _count(world: dict[str, Any], selection: LibrarySelection, cap: int | None) -> Any:
    async with async_session_factory()() as session, project_tx(session, world['project']):
        scope = await query.library_scope(session, world['project'])
        return await query.count_selection(session, scope, selection, cap=cap)


def _flat(chunks: list[Any]) -> list[int]:
    return [k for c in chunks for k in c.photo_keys]


def _ascending_bounded(chunks: list[Any]) -> None:
    for chunk in chunks:
        assert list(chunk.photo_keys) == sorted(chunk.photo_keys)
        assert len(chunk.photo_keys) <= query.SELECTION_CHUNK


@pytest.mark.db
@pytest.mark.asyncio
async def test_named_ids_resolve_in_ascending_chunks(world: dict[str, Any]) -> None:
    named = world['keys'][:1500]
    selection = LibrarySelection(image_ids=[world['ids'][k] for k in named])
    chunks = await _resolve(world, selection)
    _ascending_bounded(chunks)
    assert [len(c.photo_keys) for c in chunks] == [1000, 500]
    assert _flat(chunks) == sorted(named)
    assert chunks[-1].after is None
    assert (await _count(world, selection, None)).n == 1500


@pytest.mark.db
@pytest.mark.asyncio
async def test_unknown_and_foreign_ids_are_missing(world: dict[str, Any]) -> None:
    own = world['keys'][0]
    selection = LibrarySelection(
        image_ids=[world['ids'][own], world['ids'][world['foreign'][0]], uuid.uuid4().hex, 'nope']
    )
    (chunk,) = await _resolve(world, selection)
    assert chunk.photo_keys == (own,)
    assert chunk.missing == 3


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_month_and_undated(world: dict[str, Any]) -> None:
    january = LibrarySelection(filter=LibraryFilter(), buckets=['2019-01'])
    chunks = await _resolve(world, january)
    _ascending_bounded(chunks)
    assert sorted(_flat(chunks)) == _months(world, 0)
    undated = LibrarySelection(filter=LibraryFilter(), buckets=['undated'])
    assert sorted(_flat(await _resolve(world, undated))) == _months(world, 2)
    everything = LibrarySelection(filter=LibraryFilter())
    flat = _flat(await _resolve(world, everything))
    assert sorted(flat) == sorted(world['keys'])
    assert len(flat) == len(set(flat))
    assert (await _count(world, january, None)).n == len(_months(world, 0))


@pytest.mark.db
@pytest.mark.asyncio
async def test_ids_plus_months_give_their_union_once(world: dict[str, Any]) -> None:
    february = _months(world, 1)
    named = [*february[:10], *_months(world, 2)[:5]]
    selection = LibrarySelection(
        image_ids=[world['ids'][k] for k in named], filter=LibraryFilter(), buckets=['2019-02']
    )
    chunks = await _resolve(world, selection)
    _ascending_bounded(chunks)
    flat = _flat(chunks)
    assert len(flat) == len(set(flat))
    assert sorted(flat) == sorted({*february, *named})
    assert (await _count(world, selection, None)).n == len(flat)
    capped = await _count(world, selection, 201)
    assert (capped.n, capped.capped) == (201, True)


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_watermark_leaves_out_later_photos(world: dict[str, Any]) -> None:
    mark = world['keys'][999]
    chunks = await _resolve(world, LibrarySelection(filter=LibraryFilter()), watermark=mark)
    assert sorted(_flat(chunks)) == world['keys'][:1000]


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_resumed_walk_yields_only_the_rest(world: dict[str, Any]) -> None:
    named = world['keys'][:1200]
    selection = LibrarySelection(
        image_ids=[world['ids'][k] for k in named], filter=LibraryFilter(), buckets=['undated']
    )
    whole = await _resolve(world, selection)
    expected = sorted({*named, *_months(world, 2)})
    assert sorted(_flat(whole)) == expected
    for i, chunk in enumerate(whole[:-1]):
        rest = await _resolve(world, selection, after=chunk.after)
        assert _flat(rest) == _flat(whole[i + 1 :])
