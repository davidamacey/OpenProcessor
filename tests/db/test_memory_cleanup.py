"""The clean-up of the memories catalogue against a database (pending the wave run; needs PostgreSQL 18).

365 nights on the eight-photo library (June 2019): every night builds the "on this day" memories and then
cleans. Around early June an "on this day" memory is made each night (a new subject each day), and the
person keeps six of them in six ways: saved, renamed, noted, rendered, surfaced recently, a photo removed;
a seventh is renamed and the rename undone (a withdrawn claim). By the last night every untouched one is
gone and the seven are all there. The deciding statement is compared with ``may_clean`` case by case,
a claim written after the build read its candidates keeps its memory, a person's write is held off while
the batch holds the memory, and the job's own path cleans after its slices and not after a cancel.
"""

from __future__ import annotations

import datetime as dt
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psycopg
import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_memory_writes as writes
from src.db.session import async_session_factory, project_tx
from src.domain.memory_catalogue import CleanRow, may_clean
from src.schemas.curation.library_create import (
    MemoryPatch,
    MemoryPhotosRemoveRequest,
    RenderRequest,
)
from src.services.library import operations, renders as render_service
from src.services.library.memories import cleanup, detail, edits, job, refresh


# the library tier's worlds live in tests/library
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'library'))

from _exclusion_worlds import _sql, make_world  # path set on the line above
from _memories_world import bound, meanings_off, producer_of, small_profile


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

STALE = 14
FIRST_NIGHT = dt.date(2020, 1, 1)
NIGHTS = 365


def at(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(3), tzinfo=dt.UTC)


@pytest.fixture
def world(pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)
    return make_world(pg)


async def night(world: dict[str, Any], day: dt.date) -> dict[str, int]:
    """One night: the "on this day" slice, then the clean-up with that slice's candidates."""
    from src.services.library.memories import builder

    result = await builder.build_kind(
        world['project'],
        'on_this_day',
        producer_of('on_this_day'),
        loaded=None,
        now=at(day),
        cancelled=lambda: False,
    )
    assert result.finished
    return await cleanup.clean_memories(
        world['project'], ['on_this_day'], result.present, now=at(day)
    )


def stored(world: dict[str, Any]) -> dict[str, tuple[int, str]]:
    """``subject: (entity_key, entity_id hex)`` of every memory of the library."""
    rows = _sql(
        world['pg'],
        "SELECT d.reasons->>'subject', d.entity_key, encode(uuid_send(e.entity_id), 'hex') "
        'FROM memory_details d JOIN entities e ON e.entity_key = d.entity_key WHERE d.project_id = %s',
        world['project'],
    )
    return {r[0]: (r[1], r[2]) for r in rows}


async def revision(world: dict[str, Any], memory_id: str) -> int:
    async with async_session_factory()() as session:
        return (await detail.get_memory(session, world['project'], memory_id)).revision


async def patch(world: dict[str, Any], memory_id: str, **fields: Any) -> None:
    await edits.patch_memory(
        world['project'],
        memory_id,
        MemoryPatch(**fields, expected_revision=await revision(world, memory_id)),
    )


def render(world: dict[str, Any], key: int) -> None:
    _sql(
        world['pg'],
        'INSERT INTO renders (project_id, memory_entity_key, timeline, preset, n_photos, status) '
        "VALUES (%s, %s, '{}', 'landscape_1080p', 0, 'queued')",
        world['project'],
        key,
    )


def surfaced(world: dict[str, Any], key: int, day: dt.date) -> None:
    _sql(
        world['pg'],
        'INSERT INTO memory_surfaced (project_id, surfaced_on, entity_key, slot, reason) '
        "VALUES (%s, %s, %s, 0, 'new')",
        world['project'],
        day,
        key,
    )


async def test_a_year_of_nights_cleans_every_untouched_memory_and_keeps_every_kept_one(
    world: dict[str, Any],
) -> None:
    last = FIRST_NIGHT + dt.timedelta(days=NIGHTS - 1)
    kept: dict[str, str] = {}
    async with bound(world):
        for i in range(NIGHTS):
            day = FIRST_NIGHT + dt.timedelta(days=i)
            await night(world, day)
            if day == dt.date(2020, 6, 12):  # the "on this day" memories of June are made by now
                made = stored(world)
                assert len(made) >= 8, sorted(made)
                subjects = sorted(made)
                ways = ('saved', 'renamed', 'noted', 'rendered', 'surfaced', 'photo out', 'undone')
                kept = dict(zip(ways, subjects, strict=False))
                await patch(world, made[kept['saved']][1], state='saved')
                await patch(world, made[kept['renamed']][1], title='Our June')
                await patch(world, made[kept['noted']][1], note='the long lunch')
                render(world, made[kept['rendered']][0])
                surfaced(world, made[kept['surfaced']][0], last - dt.timedelta(days=3))
                memory = made[kept['photo out']][1]
                async with async_session_factory()() as session:
                    first = (await detail.get_memory(session, world['project'], memory)).chapters
                await edits.remove_photos(
                    world['project'],
                    memory,
                    MemoryPhotosRemoveRequest(image_ids=[first[0].photos[0].image_id]),
                )
                await patch(world, made[kept['undone']][1], title='Undone')
                async with async_session_factory()() as session:
                    listed = await operations.list_operations(
                        session, world['project'], cursor=None, limit=1
                    )
                await operations.undo_operation(world['project'], listed.operations[0].op_id)
    left = stored(world)
    assert sorted(left) == sorted(kept.values()), 'only the memories a person kept are left'
    # the recently surfaced one goes once its showing is stale_days old, like any untouched memory
    async with bound(world):
        await night(world, last + dt.timedelta(days=STALE))
    assert kept['surfaced'] not in stored(world)
    assert len(stored(world)) == len(kept) - 1


def _facts(world: dict[str, Any], present: tuple[str, ...]) -> dict[int, CleanRow]:
    rows = _sql(
        world['pg'],
        "SELECT d.entity_key, d.kind, s.state, d.reasons->>'subject', d.built_at, "
        'EXISTS (SELECT 1 FROM claims c WHERE c.subject_entity_key = d.entity_key), '
        'EXISTS (SELECT 1 FROM renders r WHERE r.memory_entity_key = d.entity_key), '
        '(SELECT max(m.surfaced_on) FROM memory_surfaced m WHERE m.entity_key = d.entity_key) '
        'FROM memory_details d JOIN entity_state s ON s.entity_key = d.entity_key '
        'WHERE d.project_id = %s',
        world['project'],
    )
    return {
        r[0]: CleanRow(
            kind=r[1],
            state=r[2],
            has_claim=r[5],
            has_render=r[6],
            last_surfaced=r[7],
            built_at=r[4],
            candidate_tonight=r[3] in present,
        )
        for r in rows
    }


async def test_the_statement_deletes_exactly_what_may_clean_lets_go(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        for i in range(10):
            await night(world, dt.date(2020, 5, 30) + dt.timedelta(days=i))
        made = stored(world)
        subjects = sorted(made)
        await patch(world, made[subjects[0]][1], state='saved')
        await patch(world, made[subjects[1]][1], state='dismissed')
        render(world, made[subjects[2]][0])
        now = at(dt.date(2020, 6, 20))
        surfaced(world, made[subjects[3]][0], now.date() - dt.timedelta(days=STALE - 1))
        surfaced(world, made[subjects[4]][0], now.date() - dt.timedelta(days=STALE))
        present = (subjects[5],)
        facts = _facts(world, present)
        expected = {k for k, row in facts.items() if may_clean(row, now.date(), STALE, now=now)}
        assert expected, 'the case has memories to clean'
        assert expected != set(facts), 'and memories to keep'
        before = {k for k, _id in made.values()}
        await cleanup.clean_memories(world['project'], ['on_this_day'], present, now=now)
    after = {k for k, _id in stored(world).values()}
    assert before - after == expected


async def test_a_claim_written_after_the_build_read_its_candidates_keeps_the_memory(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async with bound(world):
        await night(world, dt.date(2020, 6, 4))
        ((subject, (_key, memory_id)),) = stored(world).items()
        real = writes.lock_cleanable

        async def claim_first(*args: Any, **kwargs: Any) -> list[int]:
            await patch(world, memory_id, title='Mine now')  # committed before the statement runs
            return await real(*args, **kwargs)

        monkeypatch.setattr(cleanup.writes, 'lock_cleanable', claim_first)
        cleaned = await cleanup.clean_memories(
            world['project'], ['on_this_day'], [], now=at(dt.date(2020, 7, 4))
        )
    assert cleaned == {}
    assert subject in stored(world)


async def test_a_person_write_waits_while_the_batch_holds_the_memory(
    world: dict[str, Any], pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with bound(world):
        await night(world, dt.date(2020, 6, 4))
        ((key, _id),) = stored(world).values()
        real = writes.delete_cleanable
        held: list[str] = []

        async def try_to_edit(session: Any, project: Any, terms: Any, keys: list[int]) -> Any:
            # the person's writer locks the entity FOR NO KEY UPDATE first (lock_entities): it waits
            with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
                conn.execute("SET lock_timeout = '300ms'")
                try:
                    conn.execute(
                        'SELECT 1 FROM entities WHERE entity_key = %s FOR NO KEY UPDATE', (key,)
                    )
                except psycopg.errors.LockNotAvailable:
                    held.append('waited')
            return await real(session, project, terms, keys)

        monkeypatch.setattr(cleanup.writes, 'delete_cleanable', try_to_edit)
        cleaned = await cleanup.clean_memories(
            world['project'], ['on_this_day'], [], now=at(dt.date(2020, 7, 4))
        )
    assert held == ['waited']
    assert cleaned == {'on_this_day': 1}
    assert stored(world) == {}


def _job_ctx(world: dict[str, Any], cancelled: Any) -> Any:
    async def progress(*_a: Any, **_k: Any) -> None:
        return None

    return SimpleNamespace(
        params={'kinds': ['on_this_day']}, cancelled=cancelled, progress=progress
    )


@pytest.fixture
def job_bound(world: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    @asynccontextmanager
    async def bound_project(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        async with bound(world):
            yield world['project']

    async def no_meanings() -> None:
        return None

    monkeypatch.setattr(job, 'bound_job_project', bound_project)
    monkeypatch.setattr(job.document, 'load_set', no_meanings)


@pytest.mark.usefixtures('job_bound')
async def test_the_job_cleans_after_its_slices_and_a_cancelled_job_cleans_nothing(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await night(world, dt.date(2020, 6, 4))  # built in 2020: years older than stale_days
    assert len(stored(world)) == 1
    stopped = await job.run_memories_job(_job_ctx(world, lambda: True))
    assert stopped.get('cleaned', {}) == {}
    assert len(stored(world)) == 1
    done = await job.run_memories_job(_job_ctx(world, lambda: False))
    assert done['cleaned'] == {'on_this_day': 1}
    assert stored(world) == {}


async def test_deleting_a_memory_leaves_no_row_that_names_it(world: dict[str, Any]) -> None:
    async with bound(world):
        await night(world, dt.date(2020, 6, 4))
        ((key, _id),) = stored(world).values()
        surfaced(world, key, dt.date(2020, 6, 4))
        await cleanup.clean_memories(
            world['project'], ['on_this_day'], [], now=at(dt.date(2020, 7, 4))
        )
    for table, column in (
        ('entities', 'entity_key'),
        ('entity_state', 'entity_key'),
        ('memory_details', 'entity_key'),
        ('memory_chapters', 'entity_key'),
        ('memory_member_details', 'entity_key'),
        ('membership_state', 'entity_key'),
        ('entity_edges', 'entity_key'),
        ('memory_surfaced', 'entity_key'),
        ('memory_timelines', 'entity_key'),
    ):
        ((n,),) = _sql(world['pg'], f'SELECT count(*) FROM {table} WHERE {column} = %s', key)
        assert n == 0, table


async def test_the_delete_decides_again_on_the_keys_it_is_handed(world: dict[str, Any]) -> None:
    """C3 alone, on keys a stale C2 might have locked: a memory with a claim or a render stays."""
    async with bound(world):
        for day in (3, 4, 5):
            await night(world, dt.date(2020, 6, day))
        (claimed, rendered, free) = (k for k, _id in sorted(stored(world).values()))
        memory_ids = dict(stored(world).values())
        await patch(world, memory_ids[claimed], title='Mine')
        render(world, rendered)
        now = at(dt.date(2020, 7, 4))
        terms = writes.CleanTerms(
            kinds=('on_this_day',),
            present=(),
            built_before=now - dt.timedelta(days=STALE),
            surfaced_after=now.date() - dt.timedelta(days=STALE),
        )
        gone: dict[int, list[tuple[int, str]]] = {}
        for key in (claimed, rendered, free):
            async with async_session_factory()() as session, project_tx(session, world['project']):
                gone[key] = await writes.delete_cleanable(session, world['project'], terms, [key])
    assert gone == {claimed: [], rendered: [], free: [(free, 'on_this_day')]}
    assert {k for k, _id in stored(world).values()} == {claimed, rendered}


def _erase(world: dict[str, Any], key: int) -> None:
    """The memory goes the way the clean-up deletes it (it has no claim, so the cascade is allowed)."""
    _sql(world['pg'], 'DELETE FROM entities WHERE entity_key = %s', key)


@pytest.mark.usefixtures('broker')  # the default music's job is queued on the way
async def test_a_render_started_as_the_memory_is_cleaned_answers_404(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async with bound(world):
        await night(world, dt.date(2020, 6, 4))
        ((key, memory_id),) = stored(world).values()
        real = render_service.timelines.timeline_for_render

        async def read_then_cleaned(*args: Any, **kwargs: Any) -> Any:
            found = await real(*args, **kwargs)
            _erase(world, key)
            return found

        monkeypatch.setattr(render_service.timelines, 'timeline_for_render', read_then_cleaned)
        async with async_session_factory()() as session:
            with pytest.raises(RequestRejectedError) as refused:
                await render_service.start(
                    session, world['project'], memory_id, RenderRequest(preset='landscape_1080p')
                )
    assert refused.value.status_code == 404
    assert 'not_found' in str(refused.value.detail)


async def test_a_photo_removed_as_the_memory_is_cleaned_answers_404(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async with bound(world):
        await night(world, dt.date(2020, 6, 4))
        ((key, memory_id),) = stored(world).values()
        async with async_session_factory()() as session:
            memory = await detail.get_memory(session, world['project'], memory_id)
        photo = memory.chapters[0].photos[0].image_id
        real = edits.views.members_among

        async def read_then_cleaned(*args: Any, **kwargs: Any) -> Any:
            found = await real(*args, **kwargs)
            _erase(world, key)
            return found

        monkeypatch.setattr(edits.views, 'members_among', read_then_cleaned)
        with pytest.raises(RequestRejectedError) as refused:
            await edits.remove_photos(
                world['project'], memory_id, MemoryPhotosRemoveRequest(image_ids=[photo])
            )
    assert refused.value.status_code == 404
    assert 'not_found' in str(refused.value.detail)


async def test_a_memory_the_person_finished_stays_and_one_the_generator_finished_goes(
    world: dict[str, Any],
) -> None:
    """ "Finish now" is the person's decision on the memory: a claim, so the clean-up keeps it. The
    generator's own ``ready_at`` (every memory built ready) is no reason to keep one."""
    async with bound(world):
        for day in (3, 4):
            await night(world, dt.date(2020, 6, day))
        (finished, built) = sorted(stored(world).values())
        async with async_session_factory()() as session:
            await refresh.finish_now(session, world['project'], finished[1])
        ready = _sql(
            world['pg'],
            'SELECT count(*) FROM memory_details WHERE project_id = %s AND ready_at IS NOT NULL',
            world['project'],
        )
        assert ready == [(2,)]  # both are ready: one by the person, one by the generator
        cleaned = await cleanup.clean_memories(
            world['project'], ['on_this_day'], [], now=at(dt.date(2020, 7, 4))
        )
    assert cleaned == {'on_this_day': 1}
    assert {k for k, _id in stored(world).values()} == {finished[0]}
    assert built[0] not in {k for k, _id in stored(world).values()}
