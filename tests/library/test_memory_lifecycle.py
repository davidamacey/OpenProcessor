"""The stage of a memory in the build: a trip or event still collecting photos waits as a draft, an old one
is ready at once, "Finish now" and the passing of the quiet days make a memory ready for good, and the
list shows ready memories unless it is asked for drafts. The first group is offline; the second is the
database tier (pending the wave run)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from _exclusion_worlds import _sql, add_june_photo
from _memories_world import JUNE, NOW, bound, meanings_off, small_profile

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.schemas.curation.library_create import MemoriesQuery, MemoryCard
from src.services.library.memories import builder, detail, refresh
from src.services.library.memories.candidates import BuildContext, Candidate, Producer
from src.services.library.memories.shown_titles import ShownTitles
from src.services.library.memories.store import MemoryPlan
from src.services.library.settings import LibraryValues
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.db.repos.photo_reads import PictureRef
    from src.domain.memory_selection import Selection


QUIET = 7
TODAY = dt.date(2026, 11, 27)
NOW_UTC = dt.datetime(2026, 11, 27, 3, 0, tzinfo=dt.UTC)
EARLIER = dt.datetime(2026, 11, 20, 3, 0, tzinfo=dt.UTC)


def _plan(kind: str, ended: dt.date) -> MemoryPlan:
    candidate = Candidate(kind, f'{kind}:1', ended - dt.timedelta(days=2), ended, 9)
    return MemoryPlan(
        candidate=candidate,
        title='t',
        title_source='template',
        subtitle=None,
        mood='warm',
        score=0.5,
        selection=cast('Selection', None),
        chapter_titles=(),
        reasons=(),
    )


def _stored(**fields: Any) -> Any:
    base = {'stage': 'ready', 'ready_at': None, 'built_at': None}
    return SimpleNamespace(**{**base, **fields})


def _lifecycle(plan: MemoryPlan, existing: Any = None, *, today: dt.date = TODAY) -> MemoryPlan:
    return builder._lifecycle(plan, existing, today=today, quiet_days=QUIET, now=NOW_UTC)


def test_a_new_trip_that_ended_yesterday_is_a_draft_with_no_ready_time() -> None:
    made = _lifecycle(_plan('trip', TODAY - dt.timedelta(days=1)))
    assert (made.stage, made.ready_at, made.built_at) == ('draft', None, NOW_UTC)


def test_a_new_trip_from_years_ago_is_ready_at_once() -> None:
    made = _lifecycle(_plan('trip', dt.date(2019, 6, 14)))
    assert (made.stage, made.ready_at, made.built_at) == ('ready', NOW_UTC, NOW_UTC)


def test_a_kind_that_does_not_collect_is_ready_at_once() -> None:
    made = _lifecycle(_plan('on_this_day', TODAY))
    assert (made.stage, made.ready_at) == ('ready', NOW_UTC)


def test_a_draft_becomes_ready_when_the_quiet_days_have_passed_and_gets_its_time() -> None:
    plan = _plan('event', TODAY - dt.timedelta(days=3))
    draft = _stored(stage='draft')
    assert _lifecycle(plan, draft).stage == 'draft'
    later = _lifecycle(plan, draft, today=TODAY + dt.timedelta(days=5))
    assert (later.stage, later.ready_at) == ('ready', NOW_UTC)


def test_a_memory_with_a_ready_time_stays_ready_and_keeps_the_time() -> None:
    plan = _plan('trip', TODAY)  # its last day is today: it would be a draft if it were new
    made = _lifecycle(plan, _stored(stage='ready', ready_at=EARLIER))
    assert (made.stage, made.ready_at) == ('ready', EARLIER)


def test_a_memory_stored_as_ready_before_the_stage_existed_stays_ready() -> None:
    made = _lifecycle(_plan('trip', TODAY), _stored(stage='ready', ready_at=None))
    assert (made.stage, made.ready_at) == ('ready', NOW_UTC)


def test_finish_now_answers_404_for_an_id_that_is_not_a_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def none(*_a: Any) -> None:
        return None

    monkeypatch.setattr(refresh, 'served_row', none)
    for given in ('not-an-id', str(uuid.uuid4())):
        with pytest.raises(RequestRejectedError) as refused:
            asyncio.run(refresh.finish_now(fake_session(), uuid.UUID(int=1), given))
        assert refused.value.status_code == 404


def test_the_list_shows_ready_memories_unless_it_is_asked_for_drafts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []
    seen_kinds: list[str] = []

    async def page(*_a: Any, **fields: Any) -> list[Any]:
        seen.append(fields['stage'])
        return []

    async def eligible(*_a: Any) -> Any:
        return SimpleNamespace(where=(), member_where=(), params={}, excluded_persons=frozenset())

    async def total(*_a: Any, **_k: Any) -> tuple[int, bool]:
        return 0, False

    class Tx:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_exc: object) -> None:
            return None

    async def counts(*_a: Any) -> dict[int, int]:
        return {}

    async def covers(*_a: Any) -> dict[int, int]:
        return {}

    async def pins(*_a: Any) -> dict[int, PictureRef]:
        return {}

    async def mark(*_a: Any) -> int:
        return 0

    async def kinds(*_a: Any, stage: str, **_k: Any) -> dict[str, int]:
        seen_kinds.append(stage)
        return {}

    async def values(*_a: Any) -> Any:
        return LibraryValues(language='en')

    async def as_stored(*_a: Any) -> ShownTitles:
        return ShownTitles(None)

    monkeypatch.setattr(detail, 'shown_titles', as_stored)
    monkeypatch.setattr(detail, 'eligibility', eligible)
    monkeypatch.setattr(detail, 'project_tx', lambda *_a: Tx())
    monkeypatch.setattr(detail.views, 'list_page', page)
    monkeypatch.setattr(detail.views, 'total', total)
    monkeypatch.setattr(detail.views, 'eligible_covers', covers)
    monkeypatch.setattr(detail.eligible_reads, 'eligible_counts', counts)
    monkeypatch.setattr(detail.photo_reads, 'pin_pictures', pins)
    monkeypatch.setattr(detail.writes, 'mark_seen', mark)
    monkeypatch.setattr(detail.views, 'kind_counts', kinds)

    async def picks(*_a: Any) -> list[Any]:
        return []

    monkeypatch.setattr(detail.library_settings, 'read_values', values)
    monkeypatch.setattr(detail.memory_surfaced, 'picks_of_days', picks)
    for q in (MemoriesQuery(limit=10), MemoriesQuery(limit=10, stage='draft')):
        asyncio.run(detail.list_memories(fake_session(), uuid.UUID(int=1), q))
    assert seen == seen_kinds == ['ready', 'draft']  # the kinds are counted for the same stage


# --- database tier (pending the wave run) ----------------------------------------------------------


@pytest.fixture
def _rules(monkeypatch: pytest.MonkeyPatch) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)


def spans(kind: str, first: dt.date, last: dt.date) -> Producer:
    """A producer of one candidate of ``kind`` whose period is ``first`` to ``last`` and whose photos are
    those of June 2019 (the world's)."""

    async def produce(_session: Any, _ctx: BuildContext) -> list[Candidate]:
        facts = {'month': first.month, 'year': first.year, 'days': (last - first).days + 1}
        return [Candidate(kind, f'{kind}:1', first, last, 8, facts, ranges=tuple(JUNE))]

    return produce


async def _build(world: dict[str, Any], producer: Producer, now: dt.datetime = NOW) -> Any:
    return await builder.build_kind(
        world['project'], 'trip', producer, loaded=None, now=now, cancelled=lambda: False
    )


async def _cards(world: dict[str, Any], stage: str | None = None) -> list[MemoryCard]:
    async with async_session_factory()() as session:
        page = await detail.list_memories(
            session,
            world['project'],
            MemoriesQuery(limit=50, stage=stage),
        )
    return page.memories


def _row(world: dict[str, Any]) -> tuple[Any, ...]:
    return _sql(
        world['pg'],
        'SELECT stage, ready_at, built_at, n_new_photos FROM memory_details WHERE project_id = %s',
        world['project'],
    )[0]


RECENT = spans('trip', dt.date(2020, 5, 30), dt.date(2020, 6, 1))
"""A trip that ended three days before the day of the build (4 June 2020)."""
OLD = spans('trip', dt.date(2019, 6, 1), dt.date(2019, 6, 8))
"""A trip of 2019, imported on the day of the build."""


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_a_trip_that_ended_three_days_ago_is_a_draft_and_not_in_the_default_list(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        assert (await _build(world, RECENT)).created == 1
        assert await _cards(world) == []
        (draft,) = await _cards(world, 'draft')
    assert draft.stage == 'draft'
    stage, ready_at, built_at, _n = _row(world)
    assert (stage, ready_at) == ('draft', None)
    assert built_at is not None


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_after_the_quiet_days_the_draft_is_ready_and_listed(world: dict[str, Any]) -> None:
    async with bound(world):
        await _build(world, RECENT)
        assert await _cards(world) == []
        await _build(world, RECENT, NOW + dt.timedelta(days=5))
        (ready,) = await _cards(world)
        assert await _cards(world, 'draft') == []
    assert ready.stage == 'ready'
    assert _row(world)[1] is not None


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_finish_now_makes_it_ready_at_once_and_a_later_build_keeps_it(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await _build(world, RECENT)
        (draft,) = await _cards(world, 'draft')
        async with async_session_factory()() as session:
            memory = await refresh.finish_now(session, world['project'], draft.memory_id)
        assert memory.stage == 'ready'
        ready_at = _row(world)[1]
        assert ready_at is not None
        again = await _build(world, RECENT)  # the same day: its period still looks recent
        assert (again.created, again.rebuilt) == (0, 1)
        assert [c.stage for c in await _cards(world)] == ['ready']
        assert _row(world)[1] == ready_at
        async with async_session_factory()() as session:  # a second click changes nothing
            await refresh.finish_now(session, world['project'], draft.memory_id)
        assert _row(world)[1] == ready_at


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_a_2019_trip_imported_today_is_ready_at_once_and_a_first_build_lists_no_draft(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        assert (await _build(world, OLD)).created == 1
        assert [c.stage for c in await _cards(world)] == ['ready']
        assert await _cards(world, 'draft') == []
    stage, ready_at, _built, _n = _row(world)
    assert (stage, ready_at) == ('ready', NOW)


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('_rules')
async def test_a_late_photo_of_an_old_trip_leaves_it_ready_and_joins_at_the_next_build(
    world: dict[str, Any],
) -> None:
    async with bound(world):
        await _build(world, OLD)
        before = (await _cards(world))[0].photo_count
        late = await add_june_photo(world, 5, at=dt.time(18))
        _sql(world['pg'], "UPDATE analysis_ledger SET state = 'done' WHERE photo_key = %s", late)
        await _build(world, OLD)
        (card,) = await _cards(world)
    assert (before, card.photo_count, card.stage) == (before, before + 1, 'ready')
