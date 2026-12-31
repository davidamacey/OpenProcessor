"""What the plan of one memory leaves out: the photos other memories hold (an aggregate yields, a cover is not
reused), the days at home of a trip, the single routine day. The build is read through fakes; no database."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from src.db.repos import library_memory_writes as writes
from src.domain.memory_selection import Shot
from src.domain.memory_titles import load_templates
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.event_graph_facts import GraphFacts
from src.services.library.memories import builder, shots, store, titles
from src.services.library.memories.candidate_types import BuildContext
from src.services.library.memories.candidates import Candidate
from src.services.library.memories.eligibility import Eligibility
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import Sequence

    import pytest

TODAY = dt.date(2026, 6, 20)
NOW = dt.datetime(2026, 6, 20, 3, tzinfo=dt.UTC)
FIRST = dt.datetime(2026, 5, 1, 9, tzinfo=dt.UTC)
SCENES = 64
CTX = BuildContext(None, MemoriesProfileBody(), TODAY, Eligibility((), {}))
HISTORY = writes.KindHistory(0, None)


def _shot(key: int, *, hours: float | None = None, look: float = 0.8) -> Shot:
    """Photo ``key``: a scene of its own, ``hours`` after the first (one a half hour by default)."""
    vector = np.zeros(SCENES, dtype=np.float32)
    vector[key % SCENES] = 1.0
    at = FIRST + dt.timedelta(hours=key * 0.5 if hours is None else hours)
    return Shot(key, at, 0.6, vector=vector, look=look)


def _candidate(kind: str, **more: Any) -> Candidate:
    facts = {'day': 1, 'month': 5, 'year': 2026, 'days': 1} | more.pop('facts', {})
    return Candidate(
        kind, f'{kind}:1', dt.date(2026, 5, 1), dt.date(2026, 5, 1), 40, facts, entity_key=1, **more
    )


def _plan(
    monkeypatch: pytest.MonkeyPatch,
    c: Candidate,
    pool: Sequence[Shot],
    held: Sequence[writes.HeldPhoto] = (),
    existing: Any = None,
) -> Any:
    async def pool_of(*_a: Any) -> tuple[shots.Pool, dict[int, Any]]:
        return shots.Pool(tuple(pool), {}), {}

    async def featured(*_a: Any) -> None:
        return None

    async def held_by(*_a: Any) -> list[writes.HeldPhoto]:
        return list(held)

    async def nothing(*_a: Any, **_k: Any) -> dict[int, list[Any]]:
        return {}

    async def no_subjects(*_a: Any, **_k: Any) -> tuple[()]:
        return ()

    monkeypatch.setattr(builder, '_pool', pool_of)
    monkeypatch.setattr(builder.shots, 'featured_photos', featured)
    monkeypatch.setattr(builder.writes, 'held_by_photos', held_by)
    monkeypatch.setattr(builder, 'read_meanings', nothing)
    monkeypatch.setattr(builder.about, 'subjects_of', no_subjects)
    return asyncio.run(
        builder._plan(
            fake_session(),
            CTX,
            c,
            existing,
            history=HISTORY,
            loaded=None,
            templates=load_templates('en'),
            language='en',
            vlm_titles='off',
            now=NOW,
        )
    )


def _held(
    kind: str, keys: range, cover: int | None = None, entity: int = 90
) -> list[writes.HeldPhoto]:
    return [writes.HeldPhoto(entity, kind, k, k == cover) for k in keys]


def _keys(draft: Any) -> set[int]:
    return {p.shot.photo_key for p in draft.chosen.picks}


POOL = [_shot(k) for k in range(60)]


def test_an_aggregate_is_chosen_without_the_photos_an_event_memory_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    draft = _plan(monkeypatch, _candidate('person', person_key=3), POOL, _held('event', range(30)))
    assert _keys(draft)
    assert _keys(draft).isdisjoint(range(30))


def test_a_month_yields_to_the_event_and_the_person_before_it_in_the_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = _held('event', range(10)) + _held('person', range(10, 20), entity=91)
    draft = _plan(
        monkeypatch, _candidate('period', facts={'unit': 'month', 'days': 31}), POOL, held
    )
    assert _keys(draft).isdisjoint(range(20))


def test_an_aggregate_with_too_few_other_photos_is_not_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held = _held('event', range(54))  # six photos are left, the floor is eight
    assert _plan(monkeypatch, _candidate('person', person_key=3), POOL, held) == builder.DULL


def test_an_event_keeps_the_photos_an_aggregate_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    draft = _plan(monkeypatch, _candidate('event'), POOL, _held('person', range(30)))
    assert _keys(draft) & set(range(30))


def test_a_memory_does_not_yield_to_its_own_stored_picks(monkeypatch: pytest.MonkeyPatch) -> None:
    held = _held('event', range(30), entity=7)  # the stored memory of this very candidate
    draft = _plan(
        monkeypatch,
        _candidate('person', person_key=3),
        POOL,
        held,
        existing=SimpleNamespace(entity_key=7),
    )
    assert _keys(draft) & set(range(30))


def test_the_cover_is_not_a_cover_another_memory_has(monkeypatch: pytest.MonkeyPatch) -> None:
    first = _plan(monkeypatch, _candidate('event'), POOL)
    taken = first.chosen.cover.shot.photo_key
    again = _plan(
        monkeypatch, _candidate('event'), POOL, _held('event', range(taken, taken + 1), cover=taken)
    )
    assert again.chosen.cover.shot.photo_key != taken


def test_a_trip_holds_no_photo_of_a_day_at_home(monkeypatch: pytest.MonkeyPatch) -> None:
    days = frozenset(dt.date(2026, 5, d) for d in (3, 4, 5))
    trip = replace(_candidate('trip'), away_days=days)
    spread = [_shot(k, hours=k * 3) for k in range(60)]  # a week of photos, eight a day
    draft = _plan(monkeypatch, trip, spread)
    assert {p.shot.taken.date() for p in draft.chosen.picks} <= days
    assert len(_keys(draft)) >= 8


def test_a_routine_single_day_needs_a_full_memory_of_moments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    day = [_shot(k, hours=k * 0.2) for k in range(30)]  # 21 moments are left after the look floor
    assert _plan(monkeypatch, _candidate('event'), day) == builder.DULL
    away = replace(_candidate('event'), away_from_home=True)
    assert _plan(monkeypatch, away, day) != builder.DULL
    reunion = replace(_candidate('event'), graph=GraphFacts(reunion=1.0))
    assert _plan(monkeypatch, reunion, day) != builder.DULL
    stay = _candidate('event', facts={'days': 3})
    assert _plan(monkeypatch, stay, day) != builder.DULL
    full = [_shot(k, hours=k * 0.2) for k in range(40)]
    assert _plan(monkeypatch, _candidate('event'), full) != builder.DULL


def test_a_person_memory_spans_its_picks_not_the_day_it_was_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The candidate of a person is made on the build day, but the memory is about the years its picks span."""
    long_ago = [_shot(k, hours=-24.0 * 20 * k) for k in range(60)]  # a photo every twenty days back
    built_today = replace(_candidate('person', person_key=3), period_start=TODAY, period_end=TODAY)
    draft = _plan(monkeypatch, built_today, long_ago)
    days = sorted(p.shot.taken.date() for p in draft.chosen.picks)
    assert (draft.candidate.period_start, draft.candidate.period_end) == (days[0], days[-1])
    assert draft.candidate.period_start < draft.candidate.period_end < TODAY


def test_every_other_kind_keeps_the_period_its_candidate_has(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = _candidate('event')
    assert _plan(monkeypatch, c, POOL).candidate.period_start == c.period_start


# --- a hosted title is bought once ----------------------------------------------------------------


class _Session:
    async def __aenter__(self) -> Any:
        return fake_session()

    async def __aexit__(self, *_a: Any) -> None:
        return None


def _rebuild(
    monkeypatch: pytest.MonkeyPatch, stored: tuple[str, str] | None
) -> tuple[list[str], Any]:
    """One night's write of a memory in a library that chose hosted titles: the requests the model got and the plan
    written. ``stored`` is the ``(title_source, title)`` the memory has, ``None`` for a new one."""
    asked: list[str] = []
    written: list[store.MemoryPlan] = []

    class Model:
        async def ask_json(self, _system: str, user: str) -> dict[str, str]:
            asked.append(user)
            return {'title': 'A new answer', 'subtitle': ''}

    async def active() -> Model:
        return Model()

    async def pool_of(*_a: Any) -> tuple[shots.Pool, dict[int, Any]]:
        return shots.Pool(tuple(POOL), {}), {}

    async def nothing(*_a: Any, **_k: Any) -> dict[int, list[Any]]:
        return {}

    async def empty(*_a: Any, **_k: Any) -> list[Any]:
        return []

    async def none(*_a: Any) -> None:
        return None

    async def meaning_view(*_a: Any) -> Any:
        return SimpleNamespace(event_kind=None, event_words=(), moods={})

    async def titles_of(_s: Any, _p: Any, after: int, _n: int) -> list[writes.MachineTitle]:
        assert after == 6
        assert stored is not None
        return [writes.MachineTitle(7, 'event', stored[0], dt.date(2026, 5, 1), stored[1])]

    async def write(_project: Any, plan: store.MemoryPlan, *_a: Any) -> int:
        written.append(plan)
        return 7

    monkeypatch.setattr(titles, 'active_labeler', active)
    monkeypatch.setattr(builder, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(builder, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(builder, '_pool', pool_of)
    monkeypatch.setattr(builder.shots, 'featured_photos', none)
    monkeypatch.setattr(builder.writes, 'held_by_photos', empty)
    monkeypatch.setattr(builder.writes, 'machine_titles', titles_of)
    monkeypatch.setattr(builder, '_meaning_view', meaning_view)
    monkeypatch.setattr(builder, 'read_meanings', nothing)
    monkeypatch.setattr(builder, '_labels', lambda *_a: {})
    monkeypatch.setattr(builder, 'chapter_captions', lambda *_a, **_k: ())
    monkeypatch.setattr(builder.about, 'subjects_of', empty)
    monkeypatch.setattr(builder, 'write_memory', write)
    targets: Any = SimpleNamespace(
        ctx=CTX,
        history=HISTORY,
        templates=load_templates('en'),
        language='en',
        vlm_titles=titles.HOSTED,
        analyser_id=3,
        quiet_days=3,
        earlier=(),
    )
    existing: Any = (
        None if stored is None else SimpleNamespace(entity_key=7, stage='ready', ready_at=NOW)
    )
    loaded: Any = SimpleNamespace()
    outcome = asyncio.run(
        builder._write_one(
            uuid.UUID(int=1), targets, _candidate('event'), existing, loaded=loaded, now=NOW
        )
    )
    assert outcome == builder.WRITTEN
    return asked, written[0]


def test_a_rebuild_does_not_buy_a_hosted_title_the_memory_already_has(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked, plan = _rebuild(monkeypatch, ('vlm', 'Bought last week'))
    assert asked == []
    assert (plan.title, plan.title_source) == ('Bought last week', 'vlm')
    assert set(plan.chapter_titles) == {'Bought last week'} or len(plan.chapter_titles) > 1
    assert store.refreshed_title(plan) is None


def test_a_hosted_title_bought_for_a_memory_the_table_had_titled_is_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked, plan = _rebuild(monkeypatch, ('template', 'May 2026'))
    assert len(asked) == 1
    assert store.refreshed_title(plan) == 'A new answer'


def test_a_new_memory_asks_the_hosted_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    asked, plan = _rebuild(monkeypatch, None)
    assert len(asked) == 1
    assert (plan.title, plan.title_source) == ('A new answer', 'vlm')
