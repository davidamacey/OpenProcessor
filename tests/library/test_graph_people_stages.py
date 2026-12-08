"""The stages ``presence`` and ``copresence`` without a database: what they read, what they hand the one relation
writer, and that an excluded person never reaches it (``knowledge_graph_plan.md`` sections 7.5, 11)."""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.graph_model import Relation, StageResult
from src.domain.graph_people import PresenceRow
from src.schemas.curation.memories_profile import GraphProfile
from src.services.library.graph import people, stages


PROJECT = uuid.UUID(int=12)
TODAY = dt.date(2026, 12, 4)
START = dt.datetime.fromisoformat('2026-12-01T10:00')


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _rows(event: int, *photos: tuple[int, ...]) -> list[PresenceRow]:
    return [
        PresenceRow(
            event, START, START + dt.timedelta(hours=1), len(photos), 100 * event + i, persons
        )
        for i, persons in enumerate(photos)
    ]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The stages' reads and the writer replaced by scripts that record what they were asked."""
    seen = SimpleNamespace(
        chunks={},
        reads=[],
        diffs=[],
        touched=[],
        stored={},
        stored_reads=[],
        show_less=frozenset(),
        min_photos=1,
    )

    async def presence_chunk(
        _s: Any, project: uuid.UUID, after: int, limit: int
    ) -> list[PresenceRow]:
        assert project == PROJECT
        seen.reads.append((after, limit))
        return seen.chunks.get(after, [])

    async def touched(_s: Any, relation: str, keys: list[int]) -> list[tuple[int, int]]:
        seen.touched.append((relation, list(keys)))
        return [(9, k) for k in keys]

    async def stored_chunk(
        _s: Any, _p: uuid.UUID, relation: str, after: int, limit: int
    ) -> list[tuple[int, int]]:
        seen.stored_reads.append((relation, after, limit))
        return seen.stored.get(after, [])

    async def write_diff(
        _s: Any,
        project: uuid.UUID,
        relation: str,
        analyser_id: int,
        built_on: dt.date,
        wanted: list[Relation],
        stored: list[tuple[int, int]],
    ) -> StageResult:
        seen.diffs.append((project, relation, analyser_id, built_on, list(wanted), list(stored)))
        return StageResult(written=len(wanted), deleted=len(stored), unchanged=1)

    async def profile(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(standout=SimpleNamespace(people_min_photos=seen.min_photos))

    async def show_less(*_a: Any, **_k: Any) -> frozenset[int]:
        return seen.show_less

    monkeypatch.setattr(people, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(people, 'graph_tx', lambda _p: _Session())
    monkeypatch.setattr(people, 'project_tx', lambda session, _p: session)
    monkeypatch.setattr(people, 'load_profile', profile)
    monkeypatch.setattr(people, 'show_less_persons', show_less)
    monkeypatch.setattr(people.graph_reads, 'presence_chunk', presence_chunk)
    monkeypatch.setattr(people.graph_relations, 'touched_by_events', touched)
    monkeypatch.setattr(people.graph_relations, 'stored_chunk', stored_chunk)
    monkeypatch.setattr(people.graph_relations, 'write_diff', write_diff)
    return seen


def _ctx(
    excluded: frozenset[int] = frozenset(), cancelled: Any = lambda: False
) -> stages.StageContext:
    return stages.StageContext(PROJECT, 77, GraphProfile(), TODAY, excluded, cancelled)


def test_the_stages_are_registered_in_their_order_with_a_version() -> None:
    names = [n for n, _ in stages.STAGES]
    assert names[:2] == ['presence', 'copresence']
    assert stages.version_of('presence') == people.PRESENCE_VERSION
    assert stages.version_of('copresence') == people.COPRESENCE_VERSION


@pytest.mark.asyncio
async def test_presence_hands_the_writer_the_present_persons_and_the_rows_the_events_supported(
    world: SimpleNamespace,
) -> None:
    world.chunks = {0: [*_rows(1, (5, 6), (5,)), *_rows(2, (6,))]}
    result = await people.presence(_ctx())
    [(project, relation, analyser_id, built_on, wanted, stored)] = world.diffs
    assert (project, relation, analyser_id, built_on) == (PROJECT, 'present_at', 77, TODAY)
    assert sorted((r.src_key, r.dst_key, r.weight) for r in wanted) == [
        (5, 1, 1.0),
        (6, 1, 0.5),
        (6, 2, 1.0),
    ]
    assert world.touched == [('present_at', [1, 2])]
    assert stored == [(9, 1), (9, 2)]
    assert result == StageResult(written=3, deleted=2, unchanged=1)


@pytest.mark.asyncio
async def test_presence_reads_by_keyset_until_a_short_chunk(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(people, 'CHUNK', 2)
    world.chunks = {0: [*_rows(1, (5,)), *_rows(2, (5,))], 2: _rows(3, (5,))}
    result = await people.presence(_ctx())
    assert world.reads == [(0, 2), (2, 2)]
    assert len(world.diffs) == 2, 'one transaction and one diff per chunk'
    assert result.written == 3


@pytest.mark.asyncio
async def test_presence_stops_between_chunks_when_cancelled(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(people, 'CHUNK', 1)
    world.chunks = {0: _rows(1, (5,)), 1: _rows(2, (5,))}
    calls = iter([False, True])
    await people.presence(_ctx(cancelled=lambda: next(calls)))
    assert world.reads == [(0, 1)]


@pytest.mark.asyncio
async def test_an_event_with_no_face_photo_still_has_its_stored_rows_diffed(
    world: SimpleNamespace,
) -> None:
    world.chunks = {0: [PresenceRow(4, START, START, None, None, ())]}
    await people.presence(_ctx())
    assert world.touched == [('present_at', [4])]
    assert world.diffs[0][4] == []


@pytest.mark.asyncio
async def test_presence_honours_the_photo_floor_of_the_standout_bar(world: SimpleNamespace) -> None:
    world.min_photos = 2
    world.chunks = {0: _rows(1, (5, 6), (5,))}
    await people.presence(_ctx())
    assert [r.src_key for r in world.diffs[0][4]] == [5]


@pytest.mark.asyncio
async def test_an_excluded_person_reaches_the_writer_in_no_row(world: SimpleNamespace) -> None:
    world.chunks = {0: _rows(1, (5, 6, 7), (5, 6, 7))}
    await people.presence(_ctx(excluded=frozenset({6})))
    await people.copresence(_ctx(excluded=frozenset({6})))
    assert [d[1] for d in world.diffs] == ['present_at', 'with']
    for _p, _r, _a, _b, wanted, _s in world.diffs:
        assert wanted, 'the other two persons are still written'
        assert all(6 not in (row.src_key, row.dst_key) for row in wanted)


@pytest.mark.asyncio
async def test_copresence_writes_both_directions_in_one_diff_against_every_stored_page(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(people, 'STORED_PAGE', 2)
    world.chunks = {0: _rows(1, (5, 6))}
    world.stored = {0: [(1, 2), (1, 3), (2, 1)], 2: [(8, 9)]}
    result = await people.copresence(_ctx())
    [(_p, relation, analyser_id, built_on, wanted, stored)] = world.diffs
    assert (relation, analyser_id, built_on) == ('with', 77, TODAY)
    assert sorted((r.src_key, r.dst_key) for r in wanted) == [(5, 6), (6, 5)]
    assert stored == [(1, 2), (1, 3), (2, 1), (8, 9)]
    assert world.stored_reads == [('with', 0, 2), ('with', 2, 2), ('with', 8, 2)]
    assert result.written == 2


@pytest.mark.asyncio
async def test_copresence_decays_with_the_profile_and_dims_a_show_less_person(
    world: SimpleNamespace,
) -> None:
    world.chunks = {0: _rows(1, (5, 6))}
    await people.copresence(_ctx())
    plain = {(r.src_key, r.dst_key): r.weight for r in world.diffs[0][4]}
    world.diffs.clear()
    world.show_less = frozenset({6})
    await people.copresence(_ctx())
    dimmed = {(r.src_key, r.dst_key): r.weight for r in world.diffs[0][4]}
    assert dimmed[(5, 6)] < plain[(5, 6)]


@pytest.mark.asyncio
async def test_a_cancelled_copresence_writes_nothing(world: SimpleNamespace) -> None:
    world.chunks = {0: _rows(1, (5, 6))}
    result = await people.copresence(_ctx(cancelled=lambda: True))
    assert world.diffs == []
    assert result == StageResult(0, 0, 0)
