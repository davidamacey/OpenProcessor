"""The catalogue of memories: every fresh candidate is made (best first, at most
:data:`~src.services.library.memories.builder.MAX_NEW_PER_BUILD` a build), not three a day, and no twin of a
memory of an earlier kind of the catalogue order is made.

The tests against a database (12 trips and 40 events, a second build, the twins) are marked ``db``
(pending the wave run); their producers stand in for the real ones over the world's June 2019 photos.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from _exclusion_worlds import _sql
from _memories_world import bound, meanings_off, small_profile

from src.db.repos import library_memory_writes as writes
from src.db.session import async_session_factory
from src.domain import memory_catalogue as catalogue
from src.domain.memory_catalogue import CATALOGUE_ORDER
from src.domain.memory_selection import Shot
from src.domain.memory_titles import PLAIN, fill_title, load_templates
from src.schemas.curation.library_create import MemoryPatch
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.config_store import research_kinds
from src.services.library.meanings import document as meaning_document
from src.services.library.memories import builder, cleanup, detail, edits, job, shots
from src.services.library.memories.candidate_types import span_facts
from src.services.library.memories.candidates import PRODUCERS, BuildContext, Candidate
from src.services.library.memories.eligibility import Eligibility
from tests._fake_args import fake_producer


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.library.memories.candidates import Producer

PROJECT = uuid.UUID(int=5)
NOW = dt.datetime(2026, 11, 27, 3, 0, tzinfo=dt.UTC)
TODAY = NOW.date()
DB_NOW = dt.datetime(2020, 6, 4, 3, 0, tzinfo=dt.UTC)


@pytest.fixture
def _db_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)


def trip(i: int, n: int = 20) -> Candidate:
    start = dt.date(2015, 1, 1) + dt.timedelta(days=30 * i)
    return Candidate('trip', f'trip:{i}', start, start + dt.timedelta(days=3), n, entity_key=i)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _fake_reads(monkeypatch: pytest.MonkeyPatch, made: list[Candidate]) -> None:
    """Everything ``_targets`` reads, with ``made`` as the producer's answer and nothing stored."""
    ctx = BuildContext(PROJECT, MemoriesProfileBody(), TODAY, Eligibility((), {}))
    values = SimpleNamespace(language='en', vlm_titles='off', time_zone=None)

    async def eligibility(*_a: Any) -> Eligibility:
        return ctx.eligibility

    async def context(*_a: Any) -> tuple[BuildContext, Any]:
        return ctx, values

    async def analyser(*_a: Any, **_k: Any) -> int:
        return 1

    async def stored(*_a: Any) -> dict[str, writes.StoredMemory]:
        return {}

    async def history(*_a: Any) -> writes.KindHistory:
        return writes.KindHistory(0, None)

    async def kept(*_a: Any, **_k: Any) -> list[frozenset[int]]:
        return []

    async def no_orphans(*_a: Any, **_k: Any) -> list[writes.Orphan]:
        return []

    async def pool(_s: Any, _p: Any, c: Candidate, *_a: Any) -> tuple[shots.Pool, dict[int, Any]]:
        taken = dt.datetime(2015, 1, 1, tzinfo=dt.UTC)
        base = 1000 * (c.entity_key or 0)
        return shots.Pool(tuple(Shot(base + k, taken, 0.5) for k in range(c.n_eligible)), {}), {}

    monkeypatch.setattr(builder, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(builder, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(builder, 'eligibility', eligibility)
    monkeypatch.setattr(builder, '_context', context)
    monkeypatch.setattr(builder, 'memories_analyser', analyser)
    monkeypatch.setattr(builder, '_stored', stored)
    monkeypatch.setattr(builder, '_pool', pool)
    monkeypatch.setattr(builder.writes, 'kind_history', history)
    monkeypatch.setattr(builder.writes, 'kept_photo_sets', kept)
    monkeypatch.setattr(builder.writes, 'earlier_sets', kept, raising=False)
    monkeypatch.setattr(builder.writes, 'orphans', no_orphans)


def test_every_fresh_candidate_is_made_best_first_not_one_a_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made = [trip(i, n=10 + i) for i in range(12)]

    async def producer(*_a: Any) -> list[Candidate]:
        return made

    _fake_reads(monkeypatch, made)
    t = asyncio.run(builder._targets(PROJECT, 'trip', producer, NOW))
    assert [c.subject for c in t.todo] == [f'trip:{i}' for i in reversed(range(12))]


def test_a_build_stops_at_the_bound_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    fresh = [trip(i) for i in range(builder.MAX_NEW_PER_BUILD + 3)]
    targets = SimpleNamespace(
        todo=fresh,
        stored={},
        counting=[],
        n_candidates=len(fresh),
        subjects=frozenset(),
        superseded=frozenset(),
    )
    written: list[str] = []

    async def fake_targets(*_a: Any, **_k: Any) -> Any:
        return targets

    async def write(_p: Any, _t: Any, c: Candidate, *_a: Any, **_k: Any) -> str:
        written.append(c.subject)
        return builder.WRITTEN

    monkeypatch.setattr(builder, '_targets', fake_targets)
    monkeypatch.setattr(builder, '_write_one', write)
    result = asyncio.run(
        builder.build_kind(
            PROJECT, 'trip', fake_producer(), loaded=None, now=NOW, cancelled=lambda: False
        )
    )
    assert result.created == len(written) == builder.MAX_NEW_PER_BUILD
    assert result.bounded is True
    small = SimpleNamespace(
        todo=fresh[:5],
        stored={},
        counting=[],
        n_candidates=5,
        subjects=frozenset(),
        superseded=frozenset(),
    )
    monkeypatch.setattr(builder, '_targets', lambda *_a, **_k: asyncio.sleep(0, small))
    again = asyncio.run(
        builder.build_kind(
            PROJECT, 'trip', fake_producer(), loaded=None, now=NOW, cancelled=lambda: False
        )
    )
    assert (again.created, again.bounded) == (5, False)


def test_the_slices_run_the_catalogue_order_first() -> None:
    kinds = [kind for kind, _producer in PRODUCERS]
    assert kinds[: len(CATALOGUE_ORDER)] == list(CATALOGUE_ORDER)
    assert sorted(kinds[len(CATALOGUE_ORDER) :]) == [
        'group',
        'last_seen',
        'on_this_day',
        'period',
        'person',
        'rediscover',
        'theme',
        'tradition',
    ]


def _earlier(first: dt.date, last: dt.date, photos: range) -> writes.EarlierSet:
    return writes.EarlierSet(1, first, last, frozenset(photos))


def test_an_event_inside_a_stored_trip_is_a_twin_and_one_beside_it_is_not() -> None:
    trip_june = _earlier(dt.date(2019, 6, 1), dt.date(2019, 6, 8), range(1, 41))
    event = Candidate('event', 'event:9', dt.date(2019, 6, 3), dt.date(2019, 6, 4), 10)
    pool = shots.Pool(tuple(Shot(k, NOW, 0.5) for k in range(10, 20)), {})
    assert builder._twin(event, pool, [trip_june], 0.5)
    later = replace(event, period_start=dt.date(2019, 7, 1), period_end=dt.date(2019, 7, 2))
    assert not builder._twin(later, pool, [trip_june], 0.5)  # the periods do not overlap
    other = shots.Pool(tuple(Shot(k, NOW, 0.5) for k in range(100, 110)), {})
    assert not builder._twin(event, other, [trip_june], 0.5)  # no photo in common
    assert not builder._twin(event, pool, [], 0.5)


def test_a_twin_is_neither_written_nor_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    trip_june = _earlier(dt.date(2019, 6, 1), dt.date(2019, 6, 8), range(1, 41))
    event = Candidate('event', 'event:9', dt.date(2019, 6, 3), dt.date(2019, 6, 4), 10)
    ctx = BuildContext(PROJECT, MemoriesProfileBody(), TODAY, Eligibility((), {}))
    t = SimpleNamespace(
        ctx=ctx,
        history=writes.KindHistory(0, None),
        templates={},
        language='en',
        vlm_titles='off',
        earlier=[trip_june],
        todo=[event],
        stored={},
        counting=[],
        n_candidates=1,
        subjects=frozenset({'event:9'}),
        superseded=frozenset(),
    )

    async def pool(*_a: Any) -> tuple[shots.Pool, dict[int, Any]]:
        return shots.Pool(tuple(Shot(k, NOW, 0.5) for k in range(10, 20)), {}), {}

    async def no_write(*_a: Any, **_k: Any) -> int:
        raise AssertionError('a twin is never written')

    async def fake_targets(*_a: Any, **_k: Any) -> Any:
        return t

    monkeypatch.setattr(builder, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(builder, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(builder, '_pool', pool)
    monkeypatch.setattr(builder, 'write_memory', no_write)
    monkeypatch.setattr(builder, '_targets', fake_targets)
    result = asyncio.run(
        builder.build_kind(
            PROJECT, 'event', fake_producer(), loaded=None, now=NOW, cancelled=lambda: False
        )
    )
    assert (result.created, result.rebuilt, result.twins) == (0, 0, 1)


def test_the_earlier_kinds_are_read_once_bounded_by_the_candidates_periods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made = [trip(i) for i in range(3)]
    asked: list[tuple[Any, ...]] = []

    async def producer(*_a: Any) -> list[Candidate]:
        return made

    async def earlier(_s: Any, _p: Any, kinds: Any, lo: dt.date, hi: dt.date) -> list[Any]:
        asked.append((tuple(kinds), lo, hi))
        return []

    _fake_reads(monkeypatch, made)
    monkeypatch.setattr(builder.writes, 'earlier_sets', earlier)
    asyncio.run(builder._targets(PROJECT, 'trip', producer, NOW))
    assert asked == [
        (('calendar', 'birthday', 'holiday'), made[0].period_start, made[-1].period_end)
    ]
    asked.clear()
    asyncio.run(builder._targets(PROJECT, 'calendar', producer, NOW))
    asyncio.run(builder._targets(PROJECT, 'trip', producer, NOW, only='trip:1'))
    assert asked == []  # the first kind has no winner; a refresh tests no twin


# --- the reconcile of a rebuild whose events were cut anew (faked reads; the database path is
# tests/db/test_memory_cleanup.py) ---

JUNE = (dt.date(2019, 6, 1), dt.date(2019, 6, 3))


def _reconcile_world(
    monkeypatch: pytest.MonkeyPatch,
    stored: dict[str, writes.StoredMemory],
    orphans: list[writes.Orphan],
    pool: range,
    marks: dict[int, writes.TwinMark] | None = None,
) -> list[Candidate]:
    """Event candidate ``event:9`` over June 1-3 holding the photos of ``pool``; ``stored`` and ``orphans`` as given."""
    made = [Candidate('event', 'event:9', *JUNE, len(pool), entity_key=9)]

    async def read_stored(*_a: Any) -> dict[str, writes.StoredMemory]:
        return stored

    async def read_orphans(*_a: Any, **_k: Any) -> list[writes.Orphan]:
        return orphans

    async def pool_keys(*_a: Any, **_k: Any) -> list[int]:
        return list(pool)

    async def twin_marks(_session: Any, _project: Any, keys: Any) -> dict[int, writes.TwinMark]:
        return {k: (marks or {}).get(k, writes.TwinMark(True, False)) for k in keys}

    _fake_reads(monkeypatch, made)
    monkeypatch.setattr(builder.writes, 'twin_marks', twin_marks)
    monkeypatch.setattr(builder, '_stored', read_stored)
    monkeypatch.setattr(builder.writes, 'orphans', read_orphans)
    monkeypatch.setattr(builder.supersede.shots, 'pool_keys', pool_keys)
    return made


def _stored_event(key: int, subject: str, state: str = 'suggested') -> writes.StoredMemory:
    return writes.StoredMemory(key, 'event', subject, *JUNE, state, None)


def _targets_of(made: list[Candidate]) -> Any:
    async def producer(*_a: Any) -> list[Candidate]:
        return made

    return asyncio.run(builder._targets(PROJECT, 'event', producer, NOW))


def test_a_new_event_key_takes_over_the_untouched_memory_of_the_same_photos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = _stored_event(5, 'event:3')
    orphan = writes.Orphan(5, *JUNE, True, frozenset(range(1, 11)))
    made = _reconcile_world(monkeypatch, {'event:3': old}, [orphan], range(1, 25))
    t = _targets_of(made)
    assert {s: m.entity_key for s, m in t.stored.items()} == {'event:9': 5}
    assert [c.subject for c in t.todo] == ['event:9']  # rebuilt, not made beside the old one
    assert t.superseded == frozenset()


def _twins(
    monkeypatch: pytest.MonkeyPatch,
    marks: dict[int, writes.TwinMark],
    *,
    own_state: str = 'suggested',
) -> Any:
    """Candidate ``event:9`` with its own stored memory 8 and an orphan 5 over the same photos."""
    orphan = writes.Orphan(5, *JUNE, True, frozenset(range(1, 11)))
    made = _reconcile_world(
        monkeypatch,
        {'event:9': _stored_event(8, 'event:9', own_state), 'event:3': _stored_event(5, 'event:3')},
        [orphan],
        range(1, 25),
        marks,
    )
    return _targets_of(made)


def test_a_duplicate_of_a_candidate_that_has_its_own_memory_is_handed_to_the_clean_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = _twins(monkeypatch, {})
    assert t.stored['event:9'].entity_key == 5  # the older memory carries the subject
    assert t.superseded == {8}


def test_twins_keep_the_one_that_was_shown_even_if_it_is_the_newer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = _twins(monkeypatch, {8: writes.TwinMark(True, True)})
    assert t.stored['event:9'].entity_key == 8
    assert t.superseded == {5}


def test_a_twin_of_a_memory_a_person_touched_is_retired_even_if_it_was_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = _twins(monkeypatch, {5: writes.TwinMark(True, True), 8: writes.TwinMark(False, False)})
    assert t.stored['event:9'].entity_key == 8
    assert t.superseded == {5}
    saved = _twins(monkeypatch, {5: writes.TwinMark(True, True)}, own_state='saved')
    assert saved.stored['event:9'].entity_key == 8
    assert saved.superseded == {5}


def test_an_orphan_beside_other_photos_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    orphan = writes.Orphan(5, *JUNE, True, frozenset(range(100, 110)))
    made = _reconcile_world(
        monkeypatch, {'event:3': _stored_event(5, 'event:3')}, [orphan], range(1, 25)
    )
    t = _targets_of(made)
    assert set(t.stored) == {'event:3'}
    assert [c.subject for c in t.todo] == ['event:9']  # new
    assert t.superseded == frozenset()


def test_a_memory_a_person_touched_wins_like_an_earlier_kind_and_is_never_taken_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept = writes.Orphan(5, *JUNE, False, frozenset(range(1, 11)))
    made = _reconcile_world(
        monkeypatch, {'event:3': _stored_event(5, 'event:3', 'saved')}, [kept], range(1, 25)
    )
    t = _targets_of(made)
    assert set(t.stored) == {'event:3'}
    assert t.superseded == frozenset()
    assert [(e.entity_key, e.photos) for e in t.earlier] == [(5, kept.photos)]


def test_a_build_with_no_orphan_reads_no_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    made = _reconcile_world(monkeypatch, {}, [], range(1, 25))

    async def no_read(*_a: Any, **_k: Any) -> list[int]:
        raise AssertionError('no orphan: no pool to compare')

    monkeypatch.setattr(builder.supersede.shots, 'pool_keys', no_read)
    assert [c.subject for c in _targets_of(made).todo] == ['event:9']


# --- database tier (pending the wave run) ----------------------------------------------------------


def stand_in(kind: str, spans: list[tuple[dt.date, dt.date, int, int]]) -> Producer:
    """A producer of ``kind`` candidates: ``(first, last, photo day from, photo day to)`` each, the photos
    of June 2019 between the two photo days (the world's), the period as given."""

    async def produce(_session: Any, _ctx: BuildContext) -> list[Candidate]:
        out = []
        for i, (first, last, lo, hi) in enumerate(spans):
            start = dt.datetime.combine(dt.date(2019, 6, lo), dt.time.min)
            end = dt.datetime.combine(dt.date(2019, 6, hi + 1), dt.time.min)
            facts = span_facts(first, last)
            out.append(
                Candidate(
                    kind, f'{kind}:{i}', first, last, hi - lo + 1, facts, ranges=((start, end),)
                )
            )
        return out

    return produce


def test_the_stand_in_producers_carry_the_facts_the_real_ones_do() -> None:
    """The event title row fills from a day, a month and a year: a stand-in whose facts lack one fails the
    build in the db tests below, so it is held here without a database."""
    produce = stand_in('event', [JUNE_WEEK])

    async def made_ones() -> list[Candidate]:
        return await produce(cast('AsyncSession', None), cast('BuildContext', None))

    (made,) = asyncio.run(made_ones())
    assert dict(made.facts) == span_facts(JUNE_WEEK[0], JUNE_WEEK[1])
    assert (
        fill_title('event', None, PLAIN, made.facts, load_templates('en'), 'en') == 'June 1, 2019'
    )


def _yearly(n: int, year: int) -> list[tuple[dt.date, dt.date, int, int]]:
    """``n`` candidates of two days each, all in ``year``, each holding three photos of the world
    (the three distinct moments an event or trip needs under ``small_profile``)."""
    return [
        (dt.date(year, 1, 1) + dt.timedelta(days=9 * i), dt.date(year, 1, 2) + dt.timedelta(days=9 * i),
         1 + i % 6, 3 + i % 6)
        for i in range(n)
    ]  # fmt: skip


async def _make(world: dict[str, Any], kind: str, producer: Producer) -> Any:
    return await builder.build_kind(
        world['project'], kind, producer, loaded=None, now=DB_NOW, cancelled=lambda: False
    )


def _kinds(world: dict[str, Any]) -> list[str]:
    return sorted(
        r[0]
        for r in _sql(
            world['pg'], 'SELECT kind FROM memory_details WHERE project_id = %s', world['project']
        )
    )


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_db_rules')
async def test_one_build_stores_every_trip_and_event_and_a_second_makes_none_new(
    world: dict[str, Any],
) -> None:
    trips_ = stand_in('trip', _yearly(12, 2016))
    events_ = stand_in('event', _yearly(40, 2017))  # other years: no event is inside a trip
    async with bound(world):
        assert (await _make(world, 'trip', trips_)).created == 12
        assert (await _make(world, 'event', events_)).created == 40
        again = [await _make(world, 'trip', trips_), await _make(world, 'event', events_)]
    # the events are primary and hold the photos the trips were made from (the same eight of the world), and
    # a trip is an aggregate that does not reuse a picked photo: so no trip is rewritten, and none is lost
    assert [(r.created, r.rebuilt) for r in again] == [(0, 0), (0, 40)]
    assert _kinds(world).count('trip') == 12
    assert _kinds(world).count('event') == 40


JUNE_WEEK = (dt.date(2019, 6, 1), dt.date(2019, 6, 8), 1, 8)
JUNE_TWO_DAYS = (dt.date(2019, 6, 3), dt.date(2019, 6, 4), 3, 4)


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_db_rules')
async def test_an_event_inside_a_stored_trip_is_not_made(world: dict[str, Any]) -> None:
    async with bound(world):
        await _make(world, 'trip', stand_in('trip', [JUNE_WEEK]))
        made = await _make(world, 'event', stand_in('event', [JUNE_TWO_DAYS]))
    assert (made.created, made.twins) == (0, 1)
    assert _kinds(world) == ['trip']


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_db_rules')
async def test_a_calendar_memory_has_no_event_twin_unless_it_was_dismissed(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        assert (await _make(world, 'calendar', stand_in('calendar', [JUNE_WEEK]))).created == 1
        twin = await _make(world, 'event', stand_in('event', [JUNE_WEEK]))
        assert (twin.created, twin.twins) == (0, 1)
        ((memory_id,),) = _sql(
            world['pg'],
            'SELECT e.entity_id::text FROM entities e '
            "WHERE e.project_id = %s AND e.kind = 'memory'",
            world['project'],
        )
        async with async_session_factory()() as session:
            revision = (await detail.get_memory(session, world['project'], memory_id)).revision
        await edits.patch_memory(
            world['project'],
            memory_id,
            MemoryPatch(state='dismissed', expected_revision=revision),
        )
        made = await _make(world, 'event', stand_in('event', [JUNE_WEEK]))
    assert (made.created, made.twins) == (1, 0)
    assert _kinds(world) == ['calendar', 'event']


# --- the clean-up step of the job (faked slices; the database path is tests/db/test_memory_cleanup.py) ---


def _job_world(
    monkeypatch: pytest.MonkeyPatch, results: dict[str, builder.KindResult]
) -> list[tuple[Any, ...]]:
    cleaned: list[tuple[Any, ...]] = []

    async def enabled(*_a: Any) -> bool:
        return True

    @contextlib.asynccontextmanager
    async def bound_project(_ctx: Any) -> Any:
        yield PROJECT

    async def no_meanings() -> None:
        return None

    async def build(_project: Any, kind: str, _producer: Any, **_k: Any) -> builder.KindResult:
        return results[kind]

    async def clean(
        project: Any, kinds: Any, present: Any, *, retired: Any, now: dt.datetime
    ) -> cleanup.Cleaned:
        cleaned.append((project, list(kinds), sorted(present), dict(retired)))
        return cleanup.Cleaned(
            {'trip': 2}, [cleanup.Removed(uuid.UUID(int=7), 'trip', catalogue.DUPLICATE)]
        )

    monkeypatch.setattr(job, 'memories_enabled', enabled)
    monkeypatch.setattr(job, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(job, 'bound_job_project', bound_project)
    monkeypatch.setattr(job.document, 'load_set', no_meanings)
    monkeypatch.setattr(
        job, 'look_model', no_meanings
    )  # the look model needs the text tower; tested apart
    monkeypatch.setattr(job, 'build_kind', build)
    monkeypatch.setattr(job, 'clean_memories', clean)
    return cleaned


def _job_ctx(kinds: list[str], cancelled: Any) -> Any:
    async def progress(*_a: Any, **_k: Any) -> None:
        return None

    return SimpleNamespace(params={'kinds': kinds}, cancelled=cancelled, progress=progress)


def _result(kind: str, *subjects: str, finished: bool = True) -> builder.KindResult:
    return builder.KindResult(
        kind, len(subjects), 0, 0, finished=finished, present=frozenset(subjects)
    )


def test_the_job_cleans_the_kinds_it_ran_with_tonights_subjects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleaned = _job_world(
        monkeypatch,
        {'trip': _result('trip', 'trip:1', 'trip:2'), 'event': _result('event', 'event:7')},
    )
    totals = asyncio.run(job.run_memories_job(_job_ctx(['event', 'trip'], lambda: False)))
    assert cleaned == [(PROJECT, ['trip', 'event'], ['event:7', 'trip:1', 'trip:2'], {})]
    assert totals['cleaned'] == {'trip': 2}
    assert totals['removed'] == [
        {'memory_id': str(uuid.UUID(int=7)), 'kind': 'trip', 'reason': catalogue.DUPLICATE}
    ]


def test_the_job_hands_the_clean_up_what_every_slice_retired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleaned = _job_world(
        monkeypatch,
        {
            'trip': replace(_result('trip', 'trip:1'), retired={4: catalogue.TOO_FEW_MOMENTS}),
            'event': replace(_result('event', 'event:7'), retired={9: catalogue.DUPLICATE}),
        },
    )
    asyncio.run(job.run_memories_job(_job_ctx(['event', 'trip'], lambda: False)))
    ((_project, _kinds, _present, retired),) = cleaned
    assert retired == {4: catalogue.TOO_FEW_MOMENTS, 9: catalogue.DUPLICATE}


def test_the_job_lists_at_most_the_bound_of_removed_memories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _job_world(monkeypatch, {'trip': _result('trip', 'trip:1')})

    async def many(*_a: Any, **_k: Any) -> cleanup.Cleaned:
        gone = [
            cleanup.Removed(uuid.UUID(int=i), 'trip', catalogue.NOT_MADE_ANY_MORE)
            for i in range(job.MAX_REMOVED_LISTED + 5)
        ]
        return cleanup.Cleaned({'trip': len(gone)}, gone)

    monkeypatch.setattr(job, 'clean_memories', many)
    totals = asyncio.run(job.run_memories_job(_job_ctx(['trip'], lambda: False)))
    assert len(totals['removed']) == job.MAX_REMOVED_LISTED
    assert totals['cleaned'] == {'trip': job.MAX_REMOVED_LISTED + 5}  # the counts stay exact


def test_a_stopped_or_unfinished_build_cleans_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    results = {'trip': _result('trip', 'trip:1'), 'event': _result('event', 'event:7')}
    cleaned = _job_world(monkeypatch, results)
    asked = {'n': 0}

    def after_the_first() -> bool:
        asked['n'] += 1
        return asked['n'] > 1

    stopped = asyncio.run(job.run_memories_job(_job_ctx(['event', 'trip'], after_the_first)))
    assert 'cleaned' not in stopped
    results['event'] = _result('event', 'event:7', finished=False)  # cancelled inside its slice
    unfinished = asyncio.run(job.run_memories_job(_job_ctx(['event', 'trip'], lambda: False)))
    assert 'cleaned' not in unfinished
    assert cleaned == []


def test_a_slice_hands_the_clean_up_its_subjects_without_the_twins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trip_june = _earlier(dt.date(2019, 6, 1), dt.date(2019, 6, 8), range(1, 41))
    twin = Candidate('event', 'event:9', dt.date(2019, 6, 3), dt.date(2019, 6, 4), 10)
    apart = Candidate('event', 'event:10', dt.date(2018, 1, 3), dt.date(2018, 1, 4), 10)
    ctx = BuildContext(PROJECT, MemoriesProfileBody(), TODAY, Eligibility((), {}))
    t = SimpleNamespace(
        ctx=ctx,
        history=writes.KindHistory(0, None),
        earlier=[trip_june],
        todo=[twin, apart],
        stored={},
        counting=[],
        n_candidates=3,
        subjects=frozenset({'event:9', 'event:10', 'event:11'}),
        superseded=frozenset(),
    )

    async def fake_targets(*_a: Any, **_k: Any) -> Any:
        return t

    async def write(_p: Any, _t: Any, c: Candidate, *_a: Any, **_k: Any) -> str:
        return builder.TWIN if c is twin else builder.WRITTEN

    monkeypatch.setattr(builder, '_targets', fake_targets)
    monkeypatch.setattr(builder, '_write_one', write)
    result = asyncio.run(
        builder.build_kind(
            PROJECT, 'event', fake_producer(), loaded=None, now=NOW, cancelled=lambda: False
        )
    )
    assert result.present == {'event:10', 'event:11'}
    assert result.finished is True
    stopped = asyncio.run(
        builder.build_kind(
            PROJECT, 'event', fake_producer(), loaded=None, now=NOW, cancelled=lambda: True
        )
    )
    assert stopped.finished is False


def _stale(key: int, subject: str, version: str) -> writes.StoredMemory:
    return writes.StoredMemory(
        key, 'event', subject, *JUNE, 'suggested', None, generator_version=version
    )


def test_a_memory_the_new_rules_do_not_make_is_retired_with_its_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A suggested memory made under an older version of the rules whose rebuild is not written (too few
    moments, a twin of an earlier kind, no eligible photo) keeps its old picks otherwise: it is retired, with
    the reason. One made under the current rules, or one that is written, is left alone."""
    old, current = 'memories/4', builder.GENERATOR_VERSION
    cases = [  # (outcome of the rebuild, version the stored memory was made under)
        (builder.DULL, old),
        (builder.TWIN, old),
        (builder.EMPTY, old),
        (builder.WRITTEN, old),
        (builder.DULL, current),
    ]
    cands = [Candidate('event', f'event:{i}', *JUNE, 10) for i in range(len(cases))]
    outcomes = {c.subject: outcome for c, (outcome, _v) in zip(cands, cases, strict=True)}
    t = SimpleNamespace(
        todo=cands,
        stored={
            c.subject: _stale(10 + i, c.subject, version)
            for i, (c, (_o, version)) in enumerate(zip(cands, cases, strict=True))
        },
        counting=[],
        n_candidates=len(cands),
        subjects=frozenset(outcomes),
        superseded=frozenset({99}),
    )

    async def fake_targets(*_a: Any, **_k: Any) -> Any:
        return t

    async def write(_p: Any, _t: Any, c: Candidate, *_a: Any, **_k: Any) -> str:
        return outcomes[c.subject]

    monkeypatch.setattr(builder, '_targets', fake_targets)
    monkeypatch.setattr(builder, '_write_one', write)
    result = asyncio.run(
        builder.build_kind(
            PROJECT, 'event', fake_producer(), loaded=None, now=NOW, cancelled=lambda: False
        )
    )
    assert dict(result.retired) == {
        10: catalogue.TOO_FEW_MOMENTS,
        11: catalogue.SHARES_PHOTOS,
        12: catalogue.NO_PHOTOS,
        99: catalogue.DUPLICATE,
    }


def _meanings(monkeypatch: pytest.MonkeyPatch, *, loaded: object, stored: object) -> None:
    async def load_set() -> object:
        return loaded

    async def get_document(*_a: Any) -> object:
        return stored

    monkeypatch.setattr(meaning_document, 'load_set', load_set)
    monkeypatch.setattr(research_kinds, 'get_document', get_document)


def test_a_theme_slice_whose_meanings_cannot_be_read_is_not_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored meanings document that no longer fits its model reads as "no meanings": the theme slice
    would see no candidate and the clean-up would take every untouched theme memory."""
    built: list[str] = []

    async def fake_targets(_p: Any, kind: str, *_a: Any, **_k: Any) -> Any:
        built.append(kind)
        return SimpleNamespace(
            todo=[],
            stored={},
            counting=[],
            n_candidates=0,
            subjects=frozenset(),
            superseded=frozenset(),
        )

    monkeypatch.setattr(builder, '_targets', fake_targets)

    def run() -> builder.KindResult:
        return asyncio.run(
            builder.build_kind(
                PROJECT,
                'theme',
                fake_producer(),
                loaded=None,
                now=NOW,
                cancelled=lambda: False,
            )
        )

    _meanings(monkeypatch, loaded=None, stored=SimpleNamespace(body={'meanings': 'not a list'}))
    invalid = run()
    assert (invalid.finished, built) == (False, [])
    _meanings(monkeypatch, loaded=None, stored=None)  # no document: no themes, legitimately
    assert run().finished is True
    _meanings(monkeypatch, loaded=SimpleNamespace(), stored=SimpleNamespace())
    assert run().finished is True
    assert built == ['theme', 'theme']


def test_a_job_with_an_unreadable_theme_slice_cleans_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleaned = _job_world(
        monkeypatch,
        {
            'trip': _result('trip', 'trip:1'),
            'theme': builder.KindResult('theme', 0, 0, 0, finished=False),
        },
    )
    totals = asyncio.run(job.run_memories_job(_job_ctx(['trip', 'theme'], lambda: False)))
    assert 'cleaned' not in totals
    assert cleaned == []
