"""The stage ``groups`` without a database: the seeded Leiden call on small graphs, and what the stage reads, writes
and removes (``knowledge_graph_plan.md`` sections 7.6 and 11)."""

from __future__ import annotations

import datetime as dt
import itertools
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.graph_entities import StoredGroup
from src.db.repos.graph_reads import WithEdge
from src.domain.graph_groups import Presence
from src.domain.graph_model import Relation, StageResult
from src.schemas.curation.memories_profile import GraphProfile
from src.services.library.graph import groups, stages


PROJECT = uuid.UUID(int=13)
TODAY = dt.date(2026, 12, 4)
DAY0 = dt.datetime.fromisoformat('2026-01-01T10:00')


def _triangle(a: int, b: int, c: int, weight: float) -> list[tuple[str, str, float]]:
    return [(str(x), str(y), weight) for x, y in itertools.combinations((a, b, c), 2)]


def test_two_disjoint_triangles_are_two_groups() -> None:
    clusters = groups.cluster([*_triangle(1, 2, 3, 2.0), *_triangle(4, 5, 6, 2.0)], max_size=8)
    assert sorted(sorted(c.members) for c in clusters) == [[1, 2, 3], [4, 5, 6]]


def test_a_heavy_circle_pair_joined_only_by_light_wedding_edges_stays_two_groups() -> None:
    light = [(str(a), str(b), 0.05) for a in (1, 2, 3) for b in (4, 5, 6)]
    edges = sorted([*_triangle(1, 2, 3, 3.0), *_triangle(4, 5, 6, 3.0), *light])
    clusters = groups.cluster(edges, max_size=8)
    assert sorted(sorted(c.members) for c in clusters) == [[1, 2, 3], [4, 5, 6]]


def test_the_same_seed_gives_the_same_clusters_every_time() -> None:
    edges = sorted(
        [
            *_triangle(1, 2, 3, 2.0),
            *_triangle(3, 4, 5, 1.0),
            *_triangle(5, 6, 7, 2.5),
            ('7', '8', 0.5),
            ('1', '8', 0.4),
        ]
    )
    first = groups.cluster(edges, max_size=8)
    assert all(groups.cluster(edges, max_size=8) == first for _ in range(5))


def test_a_cluster_over_the_largest_size_is_cut_or_dropped_never_returned_whole() -> None:
    clique = [(str(a), str(b), 1.0) for a, b in itertools.combinations(range(1, 13), 2)]
    assert all(len(c.members) <= 8 for c in groups.cluster(clique, max_size=8))


def test_an_empty_graph_has_no_clusters() -> None:
    assert groups.cluster([], max_size=8) == []


def test_the_stage_is_registered_after_copresence_with_a_version_and_runs_in_the_people_scope() -> (
    None
):
    names = [n for n, _ in stages.STAGES]
    assert names.index('groups') == names.index('copresence') + 1
    assert stages.version_of('groups') == groups.GROUPS_VERSION
    assert 'groups' in stages.PEOPLE_STAGES


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _meet(event: int, day: int, persons: tuple[int, ...]) -> list[Presence]:
    start = DAY0 + dt.timedelta(days=day)
    return [Presence(p, event, start, start + dt.timedelta(hours=3)) for p in persons]


def _edges(*triangles: tuple[int, int, int]) -> list[WithEdge]:
    out: list[WithEdge] = []
    for a, b, c in triangles:
        for x, y in itertools.combinations((a, b, c), 2):
            out += [WithEdge(x, y, 2.0), WithEdge(y, x, 2.0)]
    return out


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Two circles, {1,2,3} and {4,5,6}, each meeting five times over 160 days; the stage's reads and writers
    replaced by scripts that record what they were asked."""
    seen = SimpleNamespace(
        days=dict.fromkeys(range(1, 7), 9),
        edges=_edges((1, 2, 3), (4, 5, 6)),
        presence=[
            row
            for i in range(5)
            for row in (*_meet(100 + i, 40 * i, (1, 2, 3)), *_meet(200 + i, 40 * i + 3, (4, 5, 6)))
        ],
        stored=[],
        pinned=frozenset(),
        presence_reads=[],
        diffs={},
        stored_rows={},
        created=[],
        details=[],
        locked=[],
        deleted=[],
    )

    async def presence_days(_s: Any, project: uuid.UUID) -> dict[int, int]:
        assert project == PROJECT
        return seen.days

    async def with_page(_s: Any, _p: uuid.UUID, after: int, limit: int) -> list[WithEdge]:
        assert limit >= 1
        return [e for e in seen.edges if e.src > after][: limit * 100]

    async def presence_of(_s: Any, _p: uuid.UUID, persons: list[int]) -> list[Presence]:
        seen.presence_reads.append(sorted(persons))
        return [r for r in seen.presence if r.person in persons]

    async def stored_groups(_s: Any, _p: uuid.UUID) -> list[StoredGroup]:
        return seen.stored

    async def create_groups(
        _s: Any, _p: uuid.UUID, analyser_id: int, names: list[str]
    ) -> list[int]:
        keys = [1000 + len(seen.created) + i for i in range(len(names))]
        seen.created += list(zip(keys, names, strict=True))
        return keys

    async def write_details(_s: Any, _p: uuid.UUID, rows: list[dict[str, Any]]) -> int:
        seen.details += rows
        return len(rows)

    async def stored_chunk(
        _s: Any, _p: uuid.UUID, relation: str, after: int, limit: int
    ) -> list[tuple[int, int]]:
        rows = seen.stored_rows.get(relation, [])
        return [r for r in rows if r[0] > after]

    async def write_diff(
        _s: Any,
        _p: uuid.UUID,
        relation: str,
        analyser_id: int,
        built_on: dt.date,
        wanted: list[Relation],
        stored: list[tuple[int, int]],
    ) -> StageResult:
        seen.diffs[relation] = (list(wanted), list(stored))
        return StageResult(written=len(wanted), deleted=len(stored), unchanged=0)

    async def pinned_among(_s: Any, keys: list[int]) -> frozenset[int]:
        return seen.pinned & frozenset(keys)

    async def lock(_s: Any, keys: list[int]) -> list[int]:
        seen.locked += list(keys)
        return list(keys)

    async def delete(_s: Any, _p: uuid.UUID, keys: list[int]) -> None:
        seen.deleted += list(keys)

    monkeypatch.setattr(groups, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(groups, 'project_tx', lambda session, _p: session)
    monkeypatch.setattr(groups.graph_reads, 'presence_days', presence_days)
    monkeypatch.setattr(groups.graph_reads, 'with_page', with_page)
    monkeypatch.setattr(groups.graph_reads, 'presence_of', presence_of)
    monkeypatch.setattr(groups.graph_entities, 'groups', stored_groups)
    monkeypatch.setattr(groups.graph_entities, 'create_groups', create_groups)
    monkeypatch.setattr(groups.graph_entities, 'write_group_details', write_details)
    monkeypatch.setattr(groups.graph_relations, 'stored_chunk', stored_chunk)
    monkeypatch.setattr(groups.graph_relations, 'write_diff', write_diff)
    monkeypatch.setattr(groups.library_events, 'pinned_among', pinned_among)
    monkeypatch.setattr(groups.library_events, 'delete_entities', delete)
    monkeypatch.setattr(groups, 'lock_entities', lock)
    return seen


def _ctx(
    excluded: frozenset[int] = frozenset(), cancelled: Any = lambda: False
) -> stages.StageContext:
    return stages.StageContext(PROJECT, 88, GraphProfile(), TODAY, excluded, cancelled)


def _members(world: SimpleNamespace, group: int) -> list[int]:
    wanted, _stored = world.diffs['member']
    return sorted(r.dst_key for r in wanted if r.src_key == group)


@pytest.mark.asyncio
async def test_two_circles_become_two_new_groups_with_their_members_and_gatherings(
    world: SimpleNamespace,
) -> None:
    result = await groups.groups(_ctx())
    assert [name for _k, name in world.created] == ['Group of 3', 'Group of 3']
    keys = [k for k, _n in world.created]
    assert sorted(_members(world, k) for k in keys) == [[1, 2, 3], [4, 5, 6]]
    gathered, _ = world.diffs['gathered_at']
    assert len(gathered) == 10
    assert {d['entity_key'] for d in world.details} == set(keys)
    detail = world.details[0]
    assert detail['member_count'] == 3
    assert detail['n_gatherings'] == 5
    assert detail['n_days'] == 5
    assert detail['analyser_id'] == 88
    assert result.written == len(world.details) + 6 + 10
    assert world.presence_reads == [[1, 2, 3, 4, 5, 6]]


@pytest.mark.asyncio
async def test_an_excluded_person_is_in_no_group_and_no_row(world: SimpleNamespace) -> None:
    await groups.groups(_ctx(excluded=frozenset({3})))
    wanted, _ = world.diffs['member']
    assert 3 not in {r.dst_key for r in wanted}
    assert all(3 not in p for p in world.presence_reads)


@pytest.mark.asyncio
async def test_a_group_whose_members_barely_changed_keeps_its_entity(
    world: SimpleNamespace,
) -> None:
    world.stored = [StoredGroup(50, frozenset({1, 2, 3, 7}), 0)]
    await groups.groups(_ctx())
    assert [k for k, _n in world.created] == [1000]  # only {4,5,6} is new
    assert _members(world, 50) == [1, 2, 3]
    assert {d['entity_key'] for d in world.details} == {50, 1000}
    assert world.deleted == []


@pytest.mark.asyncio
async def test_a_stored_group_nothing_continues_is_deleted_unless_a_person_touched_it(
    world: SimpleNamespace,
) -> None:
    world.stored = [StoredGroup(60, frozenset({8, 9}), 0), StoredGroup(61, frozenset({10, 11}), 0)]
    world.pinned = frozenset({61})
    await groups.groups(_ctx())
    assert world.deleted == [60]
    assert world.locked == [60, 61]


@pytest.mark.asyncio
async def test_a_renamed_group_stays_while_two_of_its_members_are_still_present_persons(
    world: SimpleNamespace,
) -> None:
    # no cluster reaches one half of {1..8}, but 1, 2 and 3 are still present persons
    world.stored = [StoredGroup(70, frozenset({1, 2, 3, 4, 5, 6, 7, 8}), 0)]
    world.pinned = frozenset({70})
    world.days = {1: 9, 2: 9, 3: 9}
    world.edges = _edges((1, 2, 3))
    world.presence = [r for r in world.presence if r.person in (1, 2, 3)]
    await groups.groups(_ctx())
    assert world.deleted == []
    assert _members(world, 70) == [1, 2, 3]


@pytest.mark.asyncio
async def test_a_renamed_group_with_fewer_than_two_present_members_stays_with_no_members(
    world: SimpleNamespace,
) -> None:
    world.stored = [StoredGroup(71, frozenset({1, 20, 21}), 0)]
    world.pinned = frozenset({71})
    await groups.groups(_ctx())
    assert world.deleted == []
    assert 71 not in {r.src_key for r in world.diffs['member'][0]}
    assert 71 not in {r.src_key for r in world.diffs['gathered_at'][0]}


@pytest.mark.asyncio
async def test_a_group_never_loses_a_stored_member_row_to_an_excluded_person(
    world: SimpleNamespace,
) -> None:
    world.stored = [StoredGroup(50, frozenset({1, 2, 3}), 0)]
    world.stored_rows['member'] = [(50, 1), (50, 2), (50, 3)]
    await groups.groups(_ctx(excluded=frozenset({3})))
    wanted, stored = world.diffs['member']
    assert (50, 3) in stored
    assert 3 not in {r.dst_key for r in wanted}


@pytest.mark.asyncio
async def test_nothing_is_written_when_the_job_is_cancelled_before_the_write(
    world: SimpleNamespace,
) -> None:
    calls = iter([False, True, True, True, True])
    result = await groups.groups(_ctx(cancelled=lambda: next(calls)))
    assert result == StageResult(0, 0, 0)
    assert world.diffs == {}
    assert world.created == []


@pytest.mark.asyncio
async def test_no_edges_writes_nothing_but_removes_the_groups_nothing_continues(
    world: SimpleNamespace,
) -> None:
    world.edges = []
    world.stored = [StoredGroup(60, frozenset({1, 2, 3}), 0)]
    await groups.groups(_ctx())
    assert world.created == []
    assert world.deleted == [60]
