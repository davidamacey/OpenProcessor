"""A memory the person saved is theirs: the nightly build does not rebuild it, it only counts the new photos
that could join it; a dismissed memory is not rebuilt at all. The refresh of a saved memory is one click.
The first groups are offline; the last is the database tier (pending the wave run)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
from types import SimpleNamespace
from typing import Any

import pytest
from _exclusion_worlds import _sql, add_june_photo
from _memories_world import JUNE, NOW, bound, meanings_off, small_profile

from src.db.repos import library_memory_writes as writes
from src.db.session import async_session_factory
from src.schemas.curation.library_create import (
    MemoriesQuery,
    MemoryPatch,
    MemoryPhotosRemoveRequest,
)
from src.services.library.memories import builder, detail, edits
from src.services.library.memories.candidates import BuildContext, Candidate, Producer


DAY = dt.date(2026, 11, 27)
BUILT = dt.datetime(2026, 11, 20, 3, 0, tzinfo=dt.UTC)
NOW_UTC = dt.datetime(2026, 11, 27, 3, 0, tzinfo=dt.UTC)


def _candidate(subject: str, end: dt.date = dt.date(2019, 6, 8)) -> Candidate:
    return Candidate('trip', subject, end - dt.timedelta(days=3), end, 9)


def _stored(c: Candidate, state: str, **fields: Any) -> writes.StoredMemory:
    return writes.StoredMemory(
        1, c.kind, c.subject, c.period_start, c.period_end, state, None, **fields
    )


def test_a_suggested_memory_is_rebuilt_a_saved_one_counted_a_dismissed_one_left_alone() -> None:
    a, b, c, d = (_candidate(f'trip:{n}') for n in 'abcd')
    stored = {a.subject: _stored(a, 'suggested'), b.subject: _stored(b, 'saved')}
    stored[c.subject] = _stored(c, 'dismissed')
    rebuild, counting, fresh = builder._split([a, b, c, d], stored)
    assert (rebuild, counting, fresh) == ([a], [b], [d])


class _Calls:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, pool: list[int]) -> None:
        self.asked: list[list[int]] = []
        self.counts: list[int] = []
        self.ready: list[int] = []
        arrived: set[int] = set()
        self.arrived = arrived

        async def pool_keys(*_a: Any) -> list[int]:
            return pool

        async def removed(*_a: Any) -> set[int]:
            return {6}

        async def inside(*_a: Any) -> set[int]:
            return {1, 2}

        async def after(_s: Any, _p: Any, keys: list[int], since: dt.datetime) -> set[int]:
            assert since == BUILT
            self.asked.append(list(keys))
            return {k for k in keys if k in arrived}

        async def count(_s: Any, _p: Any, _key: int, n: int) -> bool:
            self.counts.append(n)
            return True

        async def ready(_s: Any, _p: Any, key: int, _now: dt.datetime) -> bool:
            self.ready.append(key)
            return True

        class Session:
            async def __aenter__(self) -> Session:
                return self

            async def __aexit__(self, *_exc: object) -> None:
                return None

        monkeypatch.setattr(builder, 'async_session_factory', lambda: Session)
        monkeypatch.setattr(builder, 'project_tx', lambda *_a: contextlib.nullcontext())
        monkeypatch.setattr(builder.shots, 'pool_keys', pool_keys)
        monkeypatch.setattr(builder.shots, 'removed_by_person', removed)
        monkeypatch.setattr(builder.views, 'members_among', inside)
        monkeypatch.setattr(builder.reads, 'arrived_after', after)
        monkeypatch.setattr(builder.writes, 'set_new_photo_count', count)
        monkeypatch.setattr(builder.writes, 'mark_ready', ready)


def _targets(today: dt.date = DAY) -> Any:
    return SimpleNamespace(ctx=SimpleNamespace(eligibility=None, today=today), quiet_days=7)


def _count(existing: writes.StoredMemory, c: Candidate, today: dt.date = DAY) -> None:

    asyncio.run(
        builder._count_new(None, _targets(today), c, existing, now=NOW_UTC)  # type: ignore[arg-type]
    )


def test_the_count_is_the_pool_photos_that_are_not_members_not_removed_and_arrived_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, pool=[1, 2, 3, 4, 5, 6])
    calls.arrived.update({3, 5})
    c = _candidate('trip:a')
    _count(_stored(c, 'saved', built_at=BUILT), c)
    assert calls.asked == [
        [3, 4, 5]
    ]  # members 1 and 2 and the photo the person took out (6) are not asked
    assert calls.counts == [2]
    assert calls.ready == []


def test_a_memory_never_built_by_the_stage_aware_build_counts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, pool=[1, 2, 3])
    c = _candidate('trip:a')
    _count(_stored(c, 'saved', built_at=None), c)
    assert (calls.asked, calls.counts) == ([], [0])


def test_a_saved_draft_becomes_ready_once_its_quiet_days_have_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _Calls(monkeypatch, pool=[1])
    recent = _candidate('trip:a', DAY - dt.timedelta(days=2))
    _count(_stored(recent, 'saved', stage='draft', built_at=BUILT), recent)
    assert calls.ready == []
    _count(
        _stored(recent, 'saved', stage='draft', built_at=BUILT), recent, DAY + dt.timedelta(days=9)
    )
    assert calls.ready == [1]


# --- database tier (pending the wave run) ----------------------------------------------------------


@pytest.fixture
def _rules(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)


def trip(first: dt.date, last: dt.date, kind: str = 'trip') -> Producer:
    """A producer of one candidate whose photos are those of June 2019 (the world's)."""

    async def produce(_session: Any, _ctx: BuildContext) -> list[Candidate]:
        facts = {'month': first.month, 'year': first.year, 'days': (last - first).days + 1}
        return [Candidate(kind, f'{kind}:1', first, last, 8, facts, ranges=tuple(JUNE))]

    return produce


OLD = trip(dt.date(2019, 6, 1), dt.date(2019, 6, 8))


async def _build(world: dict[str, Any], now: dt.datetime = NOW) -> Any:
    return await builder.build_kind(
        world['project'], 'trip', OLD, loaded=None, now=now, cancelled=lambda: False
    )


async def _only(world: dict[str, Any]) -> Any:
    async with async_session_factory()() as session:
        page = await detail.list_memories(session, world['project'], MemoriesQuery(limit=10))
    assert len(page.memories) == 1
    async with async_session_factory()() as session:
        return await detail.get_memory(session, world['project'], page.memories[0].memory_id)


def _snapshot(world: dict[str, Any]) -> list[list[tuple[Any, ...]]]:
    """Every stored fact of the one memory but ``n_new_photos``: the details, the chapters, the member
    details, the folded members and the folded entity."""
    pg, project = world['pg'], world['project']
    return [
        _sql(
            pg,
            'SELECT entity_key, kind, period_start, period_end, score, mood, title_source, subtitle, '
            'reasons::text, generator_version, seen_at, analyser_id, stage, ready_at, built_at '
            'FROM memory_details WHERE project_id = %s',
            project,
        ),
        _sql(
            pg,
            'SELECT entity_key, idx, title, caption FROM memory_chapters WHERE project_id = %s',
            project,
        ),
        _sql(
            pg,
            'SELECT photo_key, chapter_idx, position, role, caption FROM memory_member_details '
            'WHERE project_id = %s ORDER BY photo_key',
            project,
        ),
        _sql(
            pg,
            "SELECT subject_key FROM membership_state WHERE project_id = %s AND subject_kind = 'photo' "
            'ORDER BY entity_key, subject_key',
            project,
        ),
        _sql(
            pg,
            "SELECT name, state, revision, description FROM entity_state WHERE project_id = %s AND kind = 'memory'",
            project,
        ),
    ]


def _n_new(world: dict[str, Any]) -> int:
    return int(
        _sql(
            world['pg'],
            'SELECT n_new_photos FROM memory_details WHERE project_id = %s',
            world['project'],
        )[0][0]
    )


async def _late_photo(world: dict[str, Any], day: int) -> int:
    key = await add_june_photo(world, day)
    _sql(world['pg'], "UPDATE analysis_ledger SET state = 'done' WHERE photo_key = %s", key)
    return key


async def _save(world: dict[str, Any], title: str) -> Any:
    memory = await _only(world)
    return await edits.patch_memory(
        world['project'],
        memory.memory_id,
        MemoryPatch(title=title, state='saved', expected_revision=memory.revision),
    )


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_a_saved_memory_is_the_same_after_a_build_with_late_photos_and_counts_them(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await _build(world)
        await _save(world, 'Our June')
        before = _snapshot(world)
        await _late_photo(world, 5)
        await _late_photo(world, 6)
        again = await _build(world, NOW + dt.timedelta(days=1))
        card = (await _only(world)).n_new_photos
    assert (again.created, again.rebuilt) == (0, 0)
    assert _snapshot(world) == before
    assert (_n_new(world), card) == (2, 2)


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_a_suggested_memory_takes_the_late_photo_at_the_next_build(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await _build(world)
        before = (await _only(world)).chapters
        late = await _late_photo(world, 5)
        await _build(world, NOW + dt.timedelta(days=1))
        after = await _only(world)
    assert sum(len(c.photos) for c in after.chapters) == sum(len(c.photos) for c in before) + 1
    assert after.n_new_photos == 0
    assert late in {
        int(k)
        for (k,) in _sql(
            world['pg'],
            'SELECT subject_key FROM membership_state WHERE project_id = %s',
            world['project'],
        )
    }


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_a_dismissed_memory_is_not_rebuilt_and_not_made_again(world: dict[str, Any]) -> None:
    async with bound(world):
        await _build(world)
        memory = await _only(world)
        await edits.patch_memory(
            world['project'],
            memory.memory_id,
            MemoryPatch(state='dismissed', expected_revision=memory.revision),
        )
        before = _snapshot(world)
        await _late_photo(world, 5)
        again = await _build(world, NOW + dt.timedelta(days=1))
    assert (again.created, again.rebuilt) == (0, 0)
    assert _snapshot(world) == before
    assert _n_new(world) == 0


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_a_photo_the_person_took_out_is_not_counted_as_new(world: dict[str, Any]) -> None:
    async with bound(world):
        await _build(world)
        memory = await _only(world)
        gone = memory.chapters[0].photos[-1].image_id
        await _save(world, 'Our June')
        await edits.remove_photos(
            world['project'], memory.memory_id, MemoryPhotosRemoveRequest(image_ids=[gone])
        )
        await _build(world, NOW + dt.timedelta(days=1))
    assert _n_new(world) == 0
