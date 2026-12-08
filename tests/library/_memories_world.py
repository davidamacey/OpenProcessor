"""What the memories tests against a database share (pending the wave run): the eight-photo library of
``_exclusion_worlds`` (June 2019, one photo a day, all checked for faces; Ana holds the first two, Bo the
third), the build of one memory kind, and two stand-in producers for the kinds that need no events."""

from __future__ import annotations

import datetime as dt
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from _exclusion_worlds import _sql

from src.config.project_context import bind_project
from src.db.repos import library_memory_reads as reads
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.memories_profile import CandidateMinimums, MemoriesProfileBody
from src.services.library.memories import builder, eligibility
from src.services.library.memories.candidates import PRODUCERS, Candidate
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    import pytest

    from src.services.library.memories.builder import KindResult
    from src.services.library.memories.candidates import BuildContext, Producer

NOW = dt.datetime(2020, 6, 4, 3, 0, tzinfo=dt.UTC)
"""Today in the tests: "on this day" of 2020 holds June 1 to 7 of 2019."""


_JUNE_FIRST = dt.datetime.combine(dt.date(2019, 6, 1), dt.time.min)
JUNE = [(_JUNE_FIRST, _JUNE_FIRST + dt.timedelta(days=30))]


async def pool(world: dict[str, Any]) -> set[int]:
    """The photos of June 2019 a memory may hold now (the eligibility conjuncts are the only filter)."""
    async with async_session_factory()() as session:
        e = await eligibility.eligibility(session, world['project'])
    async with async_session_factory()() as session, project_tx(session, world['project']):
        keys = await reads.photos_in_ranges(session, world['project'], JUNE, e.where, e.params, 100)
    return set(keys)


def small_profile(monkeypatch: pytest.MonkeyPatch, moments: int = 3) -> None:
    """Three photos make an "on this day" memory and ``moments`` distinct moments an event, trip or period
    one, so the eight photos of the world (one a day, hours apart) are enough."""
    body = MemoriesProfileBody(minimums=CandidateMinimums(on_this_day=3, event_moments=moments))

    async def load(*_a: Any, **_k: Any) -> MemoriesProfileBody:
        return body

    monkeypatch.setattr(builder, 'load_profile', load)


def meanings_off(monkeypatch: pytest.MonkeyPatch, *, on: bool = False) -> None:
    async def fake(*_a: Any, **_k: Any) -> bool:
        return on

    monkeypatch.setattr(eligibility, 'meanings_on', fake)


@asynccontextmanager
async def bound(world: dict[str, Any]) -> AsyncIterator[None]:
    """The library bound as a request binds it (the served cover urls name the project)."""
    ((slug,),) = _sql(world['pg'], 'SELECT slug FROM projects WHERE id = %s', world['project'])
    record = record_from_row(await get_row(slug))
    with bind_project(record):
        yield


def producer_of(kind: str) -> Producer:
    return dict(PRODUCERS)[kind]


def days(*spans: tuple[int, int]) -> Producer:
    """A producer of ``period`` candidates over days of June 2019 (first day, last day)."""

    async def produce(_session: Any, _ctx: BuildContext) -> list[Candidate]:
        out = []
        for first, last in spans:
            start, end = dt.date(2019, 6, first), dt.date(2019, 6, last)
            after = dt.datetime.combine(end + dt.timedelta(days=1), dt.time.min)
            out.append(
                Candidate(
                    'period',
                    f'period:month:{start}',
                    start,
                    end,
                    last - first + 1,
                    {'month': 6, 'year': 2019, 'unit': 'month'},
                    ranges=((dt.datetime.combine(start, dt.time.min), after),),
                )
            )
        return out

    return produce


async def build(
    world: dict[str, Any],
    kind: str,
    producer: Producer | None = None,
    *,
    cancelled: Callable[[], bool] = lambda: False,
) -> KindResult:
    return await builder.build_kind(
        world['project'],
        kind,
        producer or producer_of(kind),
        loaded=None,
        now=NOW,
        cancelled=cancelled,
    )


def memory_keys(world: dict[str, Any]) -> list[int]:
    return [
        r[0]
        for r in _sql(
            world['pg'],
            'SELECT entity_key FROM memory_details WHERE project_id = %s ORDER BY entity_key',
            world['project'],
        )
    ]
