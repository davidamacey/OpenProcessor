"""The timeline reads: a bucket read page by page to its end, a cursor of one order refused by
another, ``taken_to`` as a date including that day, the locate of a date and of a photo, and a
photo's neighbours across the dated and undated segments (database tests, pending the wave run,
except the pure parts)."""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
from pathlib import Path
from typing import Any

import psycopg
import pytest

from src.db.repos.sum_compact import rebuild_tallies
from src.db.session import async_session_factory
from src.domain.tallies import KIND_TIMELINE
from src.schemas.curation.library_organise import (
    NeighboursQuery,
    TimelineBucketsQuery,
    TimelineLocateQuery,
    TimelinePhotosQuery,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import timeline


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_gf_seed import library_photos, library_project


PHOTOS = 600
# photo i (1-based, key order): March 2020 when i % 4 == 0, 31 May 2020 when 1, June when 2,
# no date when 3; several photos share one time, so the key breaks the tie


def _taken(i: int) -> dt.datetime | None:
    return {
        0: dt.datetime.combine(dt.date(2020, 3, 1 + i % 28), dt.time(12)),
        1: dt.datetime.combine(dt.date(2020, 5, 31), dt.time(8 + i % 12)),
        2: dt.datetime.combine(dt.date(2020, 6, 1 + i % 20), dt.time(9)),
    }.get(i % 4)


def test_bucket_keys() -> None:
    stamp = dt.datetime.combine(dt.date(2019, 6, 14), dt.time(10))
    assert timeline.bucket_key(stamp, 'month') == '2019-06'
    assert timeline.bucket_key(stamp, 'year') == '2019'
    assert timeline.bucket_key(stamp, 'day') == '2019-06-14'
    assert timeline.bucket_key(None, 'month') == 'undated'


def test_an_unknown_context_is_refused() -> None:
    f = timeline.filter_of(NeighboursQuery())
    assert timeline.context_spec('timeline', f).filter == f
    with pytest.raises(ValueError, match='is not one of'):
        timeline.context_spec('nowhere:1', f)
    with pytest.raises(ValueError, match='takes no id'):
        timeline.context_spec('timeline:7', f)


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> dict[str, Any]:
    project = library_project(pg, 'tl')
    keys = asyncio.run(library_photos(project, PHOTOS))
    taken = {k: _taken(i) for i, k in enumerate(keys, start=1)}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE photo_state s SET taken_local = v.t FROM unnest(%s::bigint[], %s::timestamp[]) '
            'AS v(k, t) WHERE s.photo_key = v.k',
            (keys, [taken[k] for k in keys]),
        )
        ids: dict[int, str] = dict(
            conn.execute(
                'SELECT photo_key, encode(uuid_send(image_id), %s) FROM photos '
                'WHERE photo_key = ANY(%s)',
                ('hex', keys),
            ).fetchall()
        )
    asyncio.run(rebuild_tallies(async_session_factory(), project, kinds=(KIND_TIMELINE,)))

    # the taken order: dated newest first, then undated; the key breaks every tie, descending
    def rank(k: int) -> tuple[bool, float, int]:
        t = taken[k]
        return (t is None, -t.timestamp() if t else 0.0, -k)

    order = sorted(keys, key=rank)
    return {'project': project, 'keys': keys, 'taken': taken, 'ids': ids, 'order': order}


async def _pages(world: dict[str, Any], **q: Any) -> tuple[list[str], list[Any]]:
    ids: list[str] = []
    answers = []
    cursor = None
    while True:
        async with async_session_factory()() as session:
            page = await timeline.timeline_photos(
                session, world['project'], TimelinePhotosQuery(cursor=cursor, **q)
            )
        answers.append(page)
        ids.extend(t.image_id for t in page.photos)
        cursor = page.next_cursor
        if cursor is None:
            return ids, answers


def _in(world: dict[str, Any], test: Any) -> list[str]:
    return [world['ids'][k] for k in world['order'] if test(world['taken'][k])]


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_month_and_undated_read_to_their_end_in_order(world: dict[str, Any]) -> None:
    june = _in(world, lambda t: t is not None and (t.year, t.month) == (2020, 6))
    ids, answers = await _pages(world, bucket='2020-06', limit=40)
    assert ids == june
    assert len(answers) == -(-len(june) // 40)
    assert {(a.total, a.total_capped, a.total_unknown) for a in answers} == {
        (len(june), False, False)
    }
    undated = _in(world, lambda t: t is None)
    ids, answers = await _pages(world, bucket='undated', limit=50)
    assert ids == undated
    assert answers[0].total == len(undated)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_cursor_of_the_taken_order_is_refused_by_added(world: dict[str, Any]) -> None:
    async with async_session_factory()() as session:
        page = await timeline.timeline_photos(
            session, world['project'], TimelinePhotosQuery(bucket='2020-03', limit=10)
        )
    assert page.next_cursor is not None
    async with async_session_factory()() as session:
        with pytest.raises(CursorError):
            await timeline.timeline_photos(
                session,
                world['project'],
                TimelinePhotosQuery(bucket='2020-03', order='added', cursor=page.next_cursor),
            )


@pytest.mark.db
@pytest.mark.asyncio
async def test_taken_to_as_a_date_includes_that_day(world: dict[str, Any]) -> None:
    ids, _ = await _pages(world, bucket='2020-05', taken_to='2020-05-31', limit=500)
    assert ids == _in(world, lambda t: t is not None and (t.year, t.month) == (2020, 5))
    assert ids
    ids, _ = await _pages(world, bucket='2020-05', taken_to='2020-05-30', limit=500)
    assert ids == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_locate_a_date_and_a_photo(world: dict[str, Any]) -> None:
    march = [k for k in world['order'] if (t := world['taken'][k]) and t.month == 3]
    async with async_session_factory()() as session:
        at = await timeline.locate(
            session, world['project'], TimelineLocateQuery(date='2020-03-10')
        )
    newer = [
        k
        for k in march
        if world['taken'][k] >= dt.datetime.combine(dt.date(2020, 3, 11), dt.time())
    ]
    assert (at.bucket, at.index) == ('2020-03', len(newer))
    target = march[7]
    async with async_session_factory()() as session:
        at = await timeline.locate(
            session, world['project'], TimelineLocateQuery(image_id=world['ids'][target])
        )
    assert (at.bucket, at.index) == ('2020-03', 7)
    undated = [k for k in world['order'] if world['taken'][k] is None]
    async with async_session_factory()() as session:
        at = await timeline.locate(
            session, world['project'], TimelineLocateQuery(image_id=world['ids'][undated[3]])
        )
    assert (at.bucket, at.index) == ('undated', 3)


@pytest.mark.db
@pytest.mark.asyncio
async def test_neighbours_cross_from_the_dated_to_the_undated_photos(world: dict[str, Any]) -> None:
    order = world['order']
    first_undated = next(i for i, k in enumerate(order) if world['taken'][k] is None)
    for i in (0, 5, first_undated - 1, first_undated, len(order) - 1):
        async with async_session_factory()() as session:
            n = await timeline.neighbours(
                session, world['project'], world['ids'][order[i]], NeighboursQuery()
            )
        assert n.before == ([world['ids'][order[i - 1]]] if i > 0 else [])
        assert n.after == ([world['ids'][order[i + 1]]] if i + 1 < len(order) else [])
        assert (n.position, n.total, n.total_capped) == (i, len(order), False)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_reach_reads_the_window_across_the_dated_and_undated_photos(
    world: dict[str, Any],
) -> None:
    order = world['order']
    reach = 4
    first_undated = next(i for i, k in enumerate(order) if world['taken'][k] is None)
    for i in (0, 2, first_undated - 1, first_undated, first_undated + 1, len(order) - 1):
        async with async_session_factory()() as session:
            n = await timeline.neighbours(
                session, world['project'], world['ids'][order[i]], NeighboursQuery(reach=reach)
            )
        assert n.before == [world['ids'][k] for k in order[max(0, i - reach) : i][::-1]]
        assert n.after == [world['ids'][k] for k in order[i + 1 : i + 1 + reach]]
        assert n.position == i


@pytest.mark.db
@pytest.mark.asyncio
async def test_neighbours_in_the_added_order_walk_the_keys_newest_first(
    world: dict[str, Any],
) -> None:
    newest_first = sorted(world['keys'], reverse=True)
    for i in (0, 7, len(newest_first) - 1):
        async with async_session_factory()() as session:
            n = await timeline.neighbours(
                session,
                world['project'],
                world['ids'][newest_first[i]],
                NeighboursQuery(order='added'),
            )
        assert n.before == ([world['ids'][newest_first[i - 1]]] if i > 0 else [])
        assert n.after == ([world['ids'][newest_first[i + 1]]] if i + 1 < len(newest_first) else [])
        assert (n.position, n.total) == (i, len(newest_first))


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_the_context_leaves_out_has_no_neighbours(world: dict[str, Any]) -> None:
    dated = next(k for k in world['order'] if world['taken'][k] is not None)
    async with async_session_factory()() as session:
        n = await timeline.neighbours(
            session,
            world['project'],
            world['ids'][dated],
            NeighboursQuery(visibility='favourites'),
        )
    assert (n.before, n.after, n.position, n.total) == ([], [], None, 0)
    async with async_session_factory()() as session:
        with pytest.raises(timeline.PhotoNotInLibraryError):
            await timeline.neighbours(session, world['project'], 'f' * 32, NeighboursQuery())


def test_the_bucket_noun_follows_the_kind_the_list_holds() -> None:
    assert timeline.bucket_noun('video') == 'video'
    assert timeline.bucket_noun('photo') == 'photo'
    assert timeline.bucket_noun(None) == 'photo'


def test_bucket_labels_and_the_revision() -> None:
    assert timeline.bucket_label('2019') == '2019'
    assert timeline.bucket_label('2019-06') == 'June 2019'
    assert timeline.bucket_label('2019-06-04') == 'June 4, 2019'
    assert timeline.bucket_label('undated') == 'No date'
    assert timeline.bucket_short_label('2019') == '2019'
    assert timeline.bucket_short_label('2019-06') == 'Jun'
    assert timeline.bucket_short_label('2019-06-04') == 'Jun 4'
    assert timeline.bucket_short_label('undated') == 'No date'
    served = [('2020-06', 3), ('undated', 2)]
    assert timeline.buckets_revision(served) == timeline.buckets_revision(list(served))
    assert timeline.buckets_revision(served) != timeline.buckets_revision(
        [('2020-06', 4), ('undated', 2)]
    )
    assert 0 <= timeline.buckets_revision(served) < 2**53


async def _buckets(world: dict[str, Any], **q: Any) -> Any:
    async with async_session_factory()() as session:
        return await timeline.timeline_buckets(session, world['project'], TimelineBucketsQuery(**q))


def _counted(world: dict[str, Any], key: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in world['taken'].values():
        k = 'undated' if t is None else key(t)
        out[k] = out.get(k, 0) + 1
    return out


@pytest.mark.db
@pytest.mark.asyncio
async def test_month_buckets_newest_first_and_undated_last(world: dict[str, Any]) -> None:
    got = await _buckets(world)
    assert [b.key for b in got.buckets] == ['2020-06', '2020-05', '2020-03', 'undated']
    assert {b.key: b.count for b in got.buckets} == _counted(world, lambda t: f'{t:%Y-%m}')
    assert (got.total, got.undated_count) == (PHOTOS, got.buckets[-1].count)
    assert {b.noun for b in got.buckets} == {'photo'}
    may = got.buckets[1]
    assert (may.label, may.first_taken_local, may.last_taken_local) == (
        'May 2020',
        '2020-05-31T09:00:00',
        '2020-05-31T17:00:00',
    )
    assert got.buckets[-1].first_taken_local is None
    dated_only = await _buckets(world, taken_from='2020-01-01')
    assert 'undated' not in [b.key for b in dated_only.buckets]
    assert dated_only.undated_count == 0


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_summary_and_the_grouped_path_agree(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    for granularity in ('month', 'year'):
        summary = await _buckets(world, granularity=granularity)
        monkeypatch.setattr(timeline.query, 'summary_vis_of', lambda _scope, _spec: None)
        grouped = await _buckets(world, granularity=granularity)
        monkeypatch.undo()
        assert summary == grouped
    year = await _buckets(world, granularity='year')
    assert next((b.key, b.count) for b in year.buckets) == ('2020', PHOTOS - year.undated_count)
    day = await _buckets(world, granularity='day')
    assert {b.key: b.count for b in day.buckets} == _counted(world, lambda t: f'{t:%Y-%m-%d}')


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_revision_moves_only_with_a_count(world: dict[str, Any], pg: Any) -> None:
    before = await _buckets(world)
    assert (await _buckets(world)).revision == before.revision
    key = next(k for k in world['order'] if world['taken'][k] is not None)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "UPDATE photo_state SET taken_local = '2021-01-01' WHERE photo_key = %s", (key,)
        )
    await rebuild_tallies(async_session_factory(), world['project'], kinds=(KIND_TIMELINE,))
    after = await _buckets(world)
    assert after.revision != before.revision
    assert after.buckets[0].key == '2021-01'
