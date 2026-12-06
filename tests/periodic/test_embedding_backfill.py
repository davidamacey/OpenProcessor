"""``op.periodic.embedding_backfill``: a backfill is started for each ready space that is not primary and has a hole,
and for no other; a relist for each ready space whose row estimate left its index lists (offline: the reads and the
start are recorders).
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.reindex_reads import page_sql
from src.domain.embedding_spaces import Role, Status, Target, VectorIndexSpec
from src.services.embedding_spaces.reindex import ReindexMode
from src.services.periodic import embedding_backfill as tick


PROJECT = uuid.UUID(int=9)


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
        'estimated': [],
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

    async def estimated(_s: Any, tables: list[str]) -> dict[str, int]:
        state['estimated'].append(list(tables))
        return {t: state['rows'].get(t, 0) for t in tables}

    monkeypatch.setattr(tick.start, 'build_again', build_again)
    monkeypatch.setattr(tick.reads, 'estimated_rows', estimated)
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

    started = await tick.backfill_project(PROJECT, slot=3)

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


@pytest.mark.asyncio
async def test_a_space_that_is_relisted_waits_for_its_backfill_until_the_next_tick(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [space('grown', lists=1), space('other')]
    world['rows'] = {'vectors.v1_grown': 200_000}
    world['missing'] = {'grown', 'other'}

    assert await tick.backfill_project(PROJECT, slot=1) == ['grown (relist)', 'other']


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

    started = await tick.backfill_project(PROJECT, slot=7)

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

    assert await tick.backfill_project(PROJECT, slot=1) == []
    assert world['started'] == []


@pytest.mark.asyncio
async def test_a_space_whose_job_is_live_waits_for_the_next_tick_and_the_others_still_start(
    world: dict[str, Any],
) -> None:
    world['spaces'] = [space('busy'), space('free')]
    world['missing'] = {'busy', 'free'}
    world['busy'] = {'busy'}

    assert await tick.backfill_project(PROJECT, slot=1) == ['free']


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
        await tick.backfill_project(PROJECT, slot=1)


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

    assert await tick.has_hole_to_fill(object(), PROJECT, one) is expected  # type: ignore[arg-type]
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
