"""A memory the person saved is theirs: the nightly build does not rebuild it, it only counts the new photos
that could join it; a dismissed memory is not rebuilt at all. The refresh of a saved memory is one click.
The first groups are offline; the last is the database tier (pending the wave run)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _exclusion_worlds import _sql, add_june_photo
from _memories_world import JUNE, NOW, bound, meanings_off, small_profile

from src.config.job_kinds import library_memories as library_memories_kinds
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_memory_writes as writes
from src.db.session import async_session_factory
from src.schemas.curation.library_create import (
    MemoriesQuery,
    MemoryPatch,
    MemoryPhotosRemoveRequest,
)
from src.services.library.memories import builder, detail, edits, refresh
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


# --- the route and the job, offline --------------------------------------------------------------

PROJECT = uuid.UUID(int=7)


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _route(
    monkeypatch: pytest.MonkeyPatch,
    *,
    row: Any,
    enabled: bool = True,
    candidate: bool = True,
) -> list[dict[str, Any]]:
    started: list[dict[str, Any]] = []

    async def memory_row(*_a: Any) -> Any:
        return row

    async def on(*_a: Any) -> bool:
        return enabled

    async def has(_project: Any, _producer: Any, subject: str, _now: Any) -> bool:
        started.append({'checked': subject})
        return candidate

    async def start_job(_session: Any, kind: str, project: Any, **fields: Any) -> Any:
        started.append({'kind': kind, 'project': project, **fields})
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=9)))

    monkeypatch.setattr(refresh, 'project_tx', lambda *_a: _Tx())
    monkeypatch.setattr(refresh.views, 'memory_row', memory_row)
    monkeypatch.setattr(refresh, 'memories_enabled', on)
    monkeypatch.setattr(refresh.builder, 'has_candidate', has)
    monkeypatch.setattr(refresh, 'start_job', start_job)
    return started


def _memory(kind: str = 'trip', subject: str | None = 'trip:7') -> Any:
    reasons = {} if subject is None else {'subject': subject}
    return SimpleNamespace(kind=kind, reasons=reasons)


def _start(memory_id: str | None = None) -> str:
    return asyncio.run(
        refresh.start(None, PROJECT, memory_id or str(uuid.uuid4()))  # type: ignore[arg-type]
    )


def test_the_refresh_queues_one_job_for_the_memory_by_its_subject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = _route(monkeypatch, row=_memory())
    assert _start() == str(uuid.UUID(int=9))
    assert started[-1]['kind'] == 'library_memory_refresh'
    assert started[-1]['params'] == {'kind': 'trip', 'subject': 'trip:7'}


@pytest.mark.parametrize('given', ['not-an-id', None])
def test_an_unknown_memory_is_404(monkeypatch: pytest.MonkeyPatch, given: str | None) -> None:
    _route(monkeypatch, row=None)
    with pytest.raises(RequestRejectedError) as refused:
        _start(given)
    assert refused.value.status_code == 404


def test_a_refresh_while_memories_are_off_is_409(monkeypatch: pytest.MonkeyPatch) -> None:
    _route(monkeypatch, row=_memory(), enabled=False)
    with pytest.raises(RequestRejectedError) as refused:
        _start()
    assert (refused.value.status_code, refused.value.detail['error']) == (409, 'memories_disabled')


@pytest.mark.parametrize(
    ('row', 'candidate'),
    [
        (_memory(), False),  # its candidate no longer exists
        (_memory('prompt', 'prompt:job-1'), True),  # made from words: no producer
        (_memory(subject=None), True),
    ],
)
def test_a_memory_no_candidate_makes_any_more_is_409_with_a_sentence(
    monkeypatch: pytest.MonkeyPatch, row: Any, candidate: bool
) -> None:
    started = _route(monkeypatch, row=row, candidate=candidate)
    with pytest.raises(RequestRejectedError) as refused:
        _start()
    assert (refused.value.status_code, refused.value.detail['error']) == (
        409,
        'invalid_transition',
    )
    assert 'nothing to refresh' in refused.value.detail['message']
    assert not [s for s in started if 'kind' in s]


def test_a_refresh_while_a_build_runs_is_409_job_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    _route(monkeypatch, row=_memory())

    async def busy(*_a: Any, **_k: Any) -> None:
        raise RequestRejectedError(409, {'error': 'job_busy'})

    monkeypatch.setattr(refresh, 'start_job', busy)
    with pytest.raises(RequestRejectedError) as refused:
        _start()
    assert refused.value.detail['error'] == 'job_busy'


def test_the_refresh_job_shares_the_exclusive_group_of_the_build() -> None:
    kinds = {k.name: k for k in library_memories_kinds.KINDS}
    assert (
        kinds['library_memory_refresh'].exclusive_group
        == kinds['library_memories_build'].exclusive_group
    )
    assert kinds['library_memory_refresh'].exclusive_group is not None


def test_the_job_rebuilds_the_one_memory_and_reports_a_candidate_that_went_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @contextlib.asynccontextmanager
    async def bound(_ctx: Any) -> Any:
        yield PROJECT

    class Session:
        async def __aenter__(self) -> Session:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

    asked: list[tuple[str, str]] = []
    found = {'done': True}

    async def one(_project: Any, kind: str, _producer: Any, subject: str, **_k: Any) -> bool:
        asked.append((kind, subject))
        return found['done']

    async def on(*_a: Any) -> bool:
        return True

    async def none() -> None:
        return None

    monkeypatch.setattr(refresh, 'bound_job_project', bound)
    monkeypatch.setattr(refresh, 'async_session_factory', lambda: Session)
    monkeypatch.setattr(refresh, 'memories_enabled', on)
    monkeypatch.setattr(refresh.builder, 'refresh_one', one)
    monkeypatch.setattr(refresh.document, 'load_set', none)
    ctx = SimpleNamespace(params={'kind': 'trip', 'subject': 'trip:7'})
    assert asyncio.run(refresh.run_refresh_job(ctx)) == {'refreshed': 1, 'skipped': None}  # type: ignore[arg-type]
    found['done'] = False
    assert asyncio.run(refresh.run_refresh_job(ctx)) == {  # type: ignore[arg-type]
        'refreshed': 0,
        'skipped': 'candidate_gone',
    }
    assert asked == [('trip', 'trip:7')] * 2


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


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_a_refresh_takes_the_late_photos_and_keeps_the_persons_title_removal_and_state(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await _build(world)
        memory = await _only(world)
        gone = memory.chapters[0].photos[-1].image_id
        await _save(world, 'Our June')
        await edits.remove_photos(
            world['project'], memory.memory_id, MemoryPhotosRemoveRequest(image_ids=[gone])
        )
        late = await _late_photo(world, 5)
        await _build(world, NOW + dt.timedelta(days=1))
        assert _n_new(world) == 1
        done = await builder.refresh_one(
            world['project'], 'trip', OLD, 'trip:1', loaded=None, now=NOW + dt.timedelta(days=2)
        )
        after = await _only(world)
    assert done is True
    assert (after.title, after.state) == ('Our June', 'saved')
    photos = {p.image_id for c in after.chapters for p in c.photos}
    assert gone not in photos
    assert world['ids'][late] in photos
    assert (after.n_new_photos, _n_new(world)) == (0, 0)


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_a_refresh_of_a_memory_whose_candidate_is_gone_is_409_and_one_during_a_build_is_409(
    world: dict[str, Any],
) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.services.library.memories import job

    async with bound(world):
        await _build(world)
        memory = await _only(world)
        gone = await builder.refresh_one(
            world['project'],
            'trip',
            trip(dt.date(2018, 1, 1), dt.date(2018, 1, 2), 'event'),
            'x',
            loaded=None,
            now=NOW,
        )
        assert gone is False
        async with async_session_factory()() as session:
            await job.start_build(session, world['project'], None)  # a build is queued
        with pytest.raises(RequestRejectedError) as busy:
            async with async_session_factory()() as session:
                await refresh.start(session, world['project'], memory.memory_id)
    assert busy.value.status_code == 409
