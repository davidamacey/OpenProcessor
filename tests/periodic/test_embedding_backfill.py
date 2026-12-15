"""``op.periodic.embedding_backfill``: a backfill is started for each ready space that is not primary and has a hole,
and for no other; a relist for each ready space whose row estimate left its index lists, whose index is missing
past the size an exact read serves, or whose index is invalid, the biggest tables first and at most
``MAX_INDEX_RUNS_PER_TICK`` of them (offline: the reads and the start are recorders).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.reindex_reads import TableIndexState, page_sql
from src.domain import vector_index as tick_vector_index
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target, VectorIndexSpec
from src.services.embedding_spaces.reindex import ReindexMode
from src.services.periodic import embedding_backfill as tick
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=9)
NOW = 1_000_000.0


def space(
    key: str,
    *,
    role: Role = Role.OPTIONAL,
    status: Status = Status.READY,
    target: Target = Target.FRAME,
    lists: int = 1,
) -> Any:
    return SimpleNamespace(
        id=uuid.uuid5(PROJECT, key),
        space_key=key,
        role=role,
        status=status,
        target=target,
        vector_table=f'vectors.v1_{key}',
        vector_index=VectorIndexSpec(lists=lists),
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'spaces': [],
        'missing': set(),
        'started': [],
        'busy': set(),
        'rows': {},
        'broken': {},
        'estimated': [],
        'outcomes': {},
    }

    @asynccontextmanager
    async def session():
        yield object()

    @asynccontextmanager
    async def scope(_session: Any, _project: uuid.UUID):
        yield

    async def listing(_s: Any, _p: uuid.UUID, *, live_only: bool = False) -> list[Any]:
        assert live_only
        return state['spaces']

    async def has_hole(_s: Any, _p: uuid.UUID, found: Any) -> bool:
        return found.space_key in state['missing']

    async def build_again(_s: Any, project: uuid.UUID, _capacity: Any, **kw: Any) -> None:
        if kw['key'] in state['busy']:
            raise RequestRejectedError(409, {'error': 'job_busy'})
        state['started'].append((project, kw))

    monkeypatch.setattr(tick, 'async_session_factory', lambda: session)
    monkeypatch.setattr(tick, 'project_tx', scope)
    monkeypatch.setattr(tick, 'list_spaces', listing)
    monkeypatch.setattr(tick, 'has_hole_to_fill', has_hole)

    async def index_states(_s: Any, tables: list[str]) -> dict[str, TableIndexState]:
        state['estimated'].append(list(tables))
        # a table is indexed and valid unless the test says 'missing' or 'invalid'
        return {
            t: TableIndexState(
                state['rows'].get(t, 0),
                has_index=state['broken'].get(t) != 'missing',
                valid=t not in state['broken'],
            )
            for t in tables
        }

    async def relist_outcomes(
        _s: Any, space_ids: list[uuid.UUID], *, per_space: int
    ) -> dict[uuid.UUID, list[tuple[bool, float]]]:
        wanted = set(space_ids)
        return {
            uuid.uuid5(PROJECT, key): runs[:per_space]
            for key, runs in state['outcomes'].items()
            if uuid.uuid5(PROJECT, key) in wanted
        }

    monkeypatch.setattr(tick.reindex_runs, 'relist_outcomes', relist_outcomes)
    monkeypatch.setattr(tick.start, 'build_again', build_again)
    monkeypatch.setattr(tick.reads, 'index_states', index_states)
    return state


@pytest.mark.asyncio
async def test_a_ready_space_that_outgrew_its_lists_gets_a_relist_primary_included(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [
        space('primary', role=Role.PRIMARY, lists=1024),
        space('fits', lists=1024),
        space('building', status=Status.BUILDING, lists=1),
        space('faces', target=Target.FACE, role=Role.PRIMARY, lists=1),
    ]
    world['rows'] = {
        'vectors.v1_primary': 1_500_000,  # 2,048 lists now
        'vectors.v1_fits': 1_000_000,
        'vectors.v1_building': 5_000_000,
        'vectors.v1_faces': 300_000,  # 512 lists now
    }

    started = await tick.backfill_project(PROJECT, slot=3, now=NOW)

    assert started == ['primary (relist)', 'faces (relist)']
    assert [(kw['key'], kw['mode']) for _, kw in world['started']] == [
        ('primary', ReindexMode.RELIST),
        ('faces', ReindexMode.RELIST),
    ]
    assert world['started'][0][1]['idempotency_key'] == (
        f'vector_relist:{uuid.uuid5(PROJECT, "primary")}:3'
    )
    # one catalogue read for every ready space, the not-ready one left out
    assert world['estimated'] == [['vectors.v1_primary', 'vectors.v1_fits', 'vectors.v1_faces']]


def _tables(count: int) -> list[Any]:
    return [space(f's{n:03d}', lists=1) for n in range(count)]


@pytest.mark.asyncio
async def test_a_ready_space_with_no_index_past_the_exact_size_gets_a_relist(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [
        space('big', lists=1),  # the live case: 76,013 rows, no index
        space('small', lists=1),  # an exact read serves it; an index would never be read
        space('empty', lists=1),
        space('indexed', lists=1),
        space('broken', lists=1),
        space('not-ready', status=Status.BUILDING, lists=1),
    ]
    world['rows'] = {
        'vectors.v1_big': 76_013,
        'vectors.v1_small': 4_000,
        'vectors.v1_indexed': 76_013,
        'vectors.v1_broken': 600,
        'vectors.v1_not-ready': 76_013,
    }
    world['broken'] = {
        'vectors.v1_big': 'missing',
        'vectors.v1_small': 'missing',
        'vectors.v1_empty': 'missing',
        'vectors.v1_broken': 'invalid',
        'vectors.v1_not-ready': 'missing',
    }

    started = await tick.backfill_project(PROJECT, slot=5, now=NOW)

    assert started == ['big (relist)', 'broken (relist)']
    assert world['started'][0][1]['idempotency_key'] == (
        f'vector_relist:{uuid.uuid5(PROJECT, "big")}:5'
    )
    assert len(world['estimated']) == 1, 'one catalog read for the project, not one per space'


@pytest.mark.asyncio
async def test_the_index_runs_of_a_tick_are_bounded_and_the_biggest_tables_start_first(
    world: dict[str, Any],
) -> None:
    count = tick.MAX_INDEX_RUNS_PER_TICK + 5
    world['spaces'] = _tables(count)
    world['rows'] = {f'vectors.v1_s{n:03d}': 30_000 + n for n in range(count)}
    world['broken'] = dict.fromkeys(world['rows'], 'missing')

    started = await tick.backfill_project(PROJECT, slot=1, now=NOW)

    biggest = [f's{n:03d} (relist)' for n in range(count - 1, 4, -1)]
    assert started == biggest
    assert len(started) == tick.MAX_INDEX_RUNS_PER_TICK


@pytest.mark.asyncio
async def test_a_busy_space_does_not_use_up_the_bound(world: dict[str, Any]) -> None:
    count = tick.MAX_INDEX_RUNS_PER_TICK + 2
    world['spaces'] = _tables(count)
    world['rows'] = {f'vectors.v1_s{n:03d}': 30_000 + n for n in range(count)}
    world['broken'] = dict.fromkeys(world['rows'], 'missing')
    world['busy'] = {f's{count - 1:03d}'}

    started = await tick.backfill_project(PROJECT, slot=1, now=NOW)

    assert f's{count - 1:03d} (relist)' not in started
    assert len(started) == tick.MAX_INDEX_RUNS_PER_TICK


@pytest.mark.asyncio
async def test_a_space_that_is_relisted_waits_for_its_backfill_until_the_next_tick(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [space('grown', lists=1), space('other')]
    world['rows'] = {'vectors.v1_grown': 200_000}
    world['missing'] = {'grown', 'other'}

    assert await tick.backfill_project(PROJECT, slot=1, now=NOW) == ['grown (relist)', 'other']


@pytest.mark.asyncio
async def test_a_backfill_starts_for_each_ready_non_primary_space_with_a_hole(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [
        space('second-frame'),
        space('box-b', target=Target.BOX),
        space('candidate', role=Role.CANDIDATE),
    ]
    world['missing'] = {'second-frame', 'box-b', 'candidate'}

    started = await tick.backfill_project(PROJECT, slot=7, now=NOW)

    assert started == ['second-frame', 'box-b', 'candidate']
    assert [(kw['target'], kw['key'], kw['mode']) for _, kw in world['started']] == [
        (Target.FRAME, 'second-frame', ReindexMode.BACKFILL),
        (Target.BOX, 'box-b', ReindexMode.BACKFILL),
        (Target.FRAME, 'candidate', ReindexMode.BACKFILL),
    ]
    assert world['started'][0][1]['idempotency_key'] == (
        f'embedding_backfill:{uuid.uuid5(PROJECT, "second-frame")}:7'
    )
    assert world['started'][0][1]['requested_by'] == 'beat'


@pytest.mark.asyncio
async def test_nothing_starts_for_a_primary_space_a_space_that_is_not_ready_or_one_with_no_hole(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [
        space('primary', role=Role.PRIMARY),
        space('building', status=Status.BUILDING),
        space('failed', status=Status.FAILED),
        space('retiring', status=Status.RETIRING),
        space('whole'),
        space('faces', target=Target.FACE),
        space('video', target=Target.VIDEO_FRAME),
    ]
    world['missing'] = {'primary', 'building', 'failed', 'retiring', 'faces', 'video'}

    assert await tick.backfill_project(PROJECT, slot=1, now=NOW) == []
    assert world['started'] == []


@pytest.mark.asyncio
async def test_a_space_whose_job_is_live_waits_for_the_next_tick_and_the_others_still_start(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [space('busy'), space('free')]
    world['missing'] = {'busy', 'free'}
    world['busy'] = {'busy'}

    assert await tick.backfill_project(PROJECT, slot=1, now=NOW) == ['free']


@pytest.mark.asyncio
async def test_a_refusal_other_than_busy_is_raised(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    world['spaces'] = [space('one')]
    world['missing'] = {'one'}

    async def refuse(*_a: Any, **_k: Any) -> None:
        raise RequestRejectedError(409, {'error': 'embedding_space_state'})

    monkeypatch.setattr(tick.start, 'build_again', refuse)
    with pytest.raises(RequestRejectedError):
        await tick.backfill_project(PROJECT, slot=1, now=NOW)


@pytest.mark.asyncio
async def test_a_typed_refusal_of_one_space_is_one_warning_and_the_others_still_start(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    world['spaces'] = [space('refused'), space('free')]
    world['missing'] = {'refused', 'free'}
    warned: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        tick.logger, 'warning', lambda event, **kw: warned.append((event, kw)), raising=False
    )
    ask = tick.start.build_again

    async def refuse_one(_s: Any, project: uuid.UUID, capacity: Any, **kw: Any) -> None:
        if kw['key'] == 'refused':
            raise EmbeddingSpaceError(
                'embedding_space_state', 'refused is retiring; it cannot be built'
            )
        await ask(_s, project, capacity, **kw)

    monkeypatch.setattr(tick.start, 'build_again', refuse_one)

    assert await tick.backfill_project(PROJECT, slot=1, now=NOW) == ['free']
    assert [(event, kw['space'], kw['code']) for event, kw in warned] == [
        ('embedding_backfill_refused', 'refused', 'embedding_space_state')
    ]


class _Pages:
    """``reindex_reads.page_docs`` over a record of which subjects lack a vector and which have a gap row."""

    def __init__(self, absent: list[int], gapped: set[int]) -> None:
        self.absent, self.gapped = absent, gapped
        self.asked: list[dict[str, Any]] = []

    async def page_docs(
        self, _s: Any, _p: uuid.UUID, target: Target, table: str, **kw: Any
    ) -> list[int]:
        self.asked.append(kw)
        assert kw['missing_only']
        assert kw['limit'] == 1
        left = [k for k in self.absent if kw['skip_gapped_in'] is None or k not in self.gapped]
        return left[:1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('absent', 'gapped', 'expected'),
    [
        ([5], {5}, False),  # a failed or not selected subject waits for its input to change
        ([5, 6], {5}, True),  # another subject is a hole
        ([], set(), False),
    ],
)
async def test_a_subject_with_a_gap_row_is_not_a_hole_the_beat_starts_a_job_for(
    monkeypatch: pytest.MonkeyPatch, absent: list[int], gapped: set[int], expected: bool
) -> None:
    @asynccontextmanager
    async def scope(_session: Any, _project: uuid.UUID):
        yield

    pages = _Pages(absent, gapped)
    monkeypatch.setattr(tick, 'project_tx', scope)
    monkeypatch.setattr(tick.reads, 'page_docs', pages.page_docs)
    one = space('second-frame')

    assert await tick.has_hole_to_fill(fake_session(object()), PROJECT, one) is expected
    assert pages.asked[0]['skip_gapped_in'] == one.id


@pytest.mark.parametrize('target', [Target.ITEM, Target.BOX, Target.FRAME])
def test_the_beat_check_is_the_backfill_page_with_one_more_condition_on_the_gaps(
    target: Target,
) -> None:
    plain = page_sql(target, 'vec.v1_i_second', missing_only=True)
    beat = page_sql(target, 'vec.v1_i_second', missing_only=True, skip_gapped=True)

    assert 'vector_gaps' not in plain, 'the switch and the backfill job still walk every hole'
    assert 'NOT EXISTS (SELECT 1 FROM vector_gaps g WHERE g.space_id = :space' in beat
    assert beat.startswith(plain.split(' ORDER BY ')[0])  # the same walk, one more conjunct


@pytest.mark.asyncio
async def test_tables_that_fail_every_build_do_not_starve_the_smaller_ones(
    world: dict[str, Any],
) -> None:
    count = tick.MAX_INDEX_RUNS_PER_TICK + 3
    world['spaces'] = _tables(count)
    world['rows'] = {f'vectors.v1_s{n:03d}': 30_000 + n for n in range(count)}
    world['broken'] = dict.fromkeys(world['rows'], 'missing')
    failing = [f's{n:03d}' for n in range(count - tick.MAX_INDEX_RUNS_PER_TICK, count)]
    world['outcomes'] = {key: [(True, NOW - 60)] for key in failing}

    started = await tick.backfill_project(PROJECT, slot=1, now=NOW)

    assert started == [f's{n:03d} (relist)' for n in range(2, -1, -1)]


@pytest.mark.asyncio
async def test_a_failed_space_is_tried_again_after_its_window_and_the_window_doubles(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [space('big', lists=1)]
    world['rows'] = {'vectors.v1_big': 76_013}
    world['broken'] = {'vectors.v1_big': 'missing'}
    base = tick_vector_index.RELIST_BACKOFF_BASE_S
    world['outcomes'] = {'big': [(True, NOW - 1), (True, NOW - 5000)]}  # two in a row: 2 * base

    assert await tick.backfill_project(PROJECT, slot=1, now=NOW + base + 1) == []
    assert await tick.backfill_project(PROJECT, slot=1, now=NOW + 2 * base + 1) == ['big (relist)']

    world['outcomes'] = {'big': [(False, NOW - 1), (True, NOW - 5000)]}  # a success ends the streak
    assert await tick.backfill_project(PROJECT, slot=2, now=NOW) == ['big (relist)']
