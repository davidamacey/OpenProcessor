"""The near-duplicate reads and writes behind the routes: status, runs, groups, decisions."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import psycopg
import pytest
import pytest_asyncio

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.schemas.curation import near_duplicates as wire
from src.services.near_duplicates import status as service
from src.services.near_duplicates.build import full_build
from src.services.near_duplicates.pending import enqueue_pending

from .conftest import make_project
from .engine import make_env, patch_space_resolution, seed_images


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


@pytest_asyncio.fixture(autouse=True)
async def _space(project, monkeypatch: pytest.MonkeyPatch) -> None:
    await patch_space_resolution(monkeypatch, project)


async def _session():
    return async_session_factory()()


async def _reasons(project, level='image'):
    async with async_session_factory()() as session:
        status = await service.status(session, project)
    return next(lv for lv in status.levels if lv.level == level)


async def test_a_new_project_asks_for_a_first_build(project) -> None:
    async with async_session_factory()() as session:
        status = await service.status(session, project)
    assert status.profile is not None
    assert status.profile.revision == 1
    assert [(lv.level, lv.stale_reasons, lv.pending_count) for lv in status.levels] == [
        ('image', ['no_run'], 0),
        ('item', ['no_run'], 0),
    ]


async def test_status_follows_pending_rows_and_a_changed_space(pg, project, monkeypatch) -> None:
    lib = await seed_images(pg, project, {'g': ['a1', 'a2']}, ['s1'])
    env = await make_env(pg, lib)
    await full_build(env)
    assert (await _reasons(project)).stale_reasons == []
    async with env.scope() as session:
        await enqueue_pending(session, project, 'image', [lib.wire('a1')], 'vector_changed')
    level = await _reasons(project)
    assert (level.stale_reasons, level.pending_count) == (['pending'], 1)

    async def other(_target, _key=None):
        return SimpleNamespace(space_key='some_other_space')

    monkeypatch.setattr(service, 'embedding_space', other)
    assert (await _reasons(project)).stale_reasons == ['rebuild_required', 'pending']


async def test_a_run_is_a_job_and_a_second_start_is_busy(
    pg, project, job_env, producer, wakes
) -> None:
    body = wire.NearDupRunRequest(level='image', mode='full')
    async with async_session_factory()() as session:
        started = await service.start_run(session, project, body, 'tester')
    assert started.kind == 'near_dup_score'
    assert producer.sent() == [started.job_id]
    with pytest.raises(RequestRejectedError) as busy:
        async with async_session_factory()() as session:
            await service.start_run(
                session,
                project,
                wire.NearDupRunRequest(level='image', mode='incremental'),
                'tester',
            )
    assert (busy.value.status_code, busy.value.detail['error']) == (409, 'job_busy')


async def test_an_item_run_without_an_image_run_is_refused_at_the_start(
    pg, project, job_env, producer
) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        async with async_session_factory()() as session:
            await service.start_run(
                session, project, wire.NearDupRunRequest(level='item', mode='full'), 'tester'
            )
    assert (refused.value.status_code, refused.value.detail['error']) == (409, 'no_image_run')
    assert producer.sent() == []


async def test_groups_page_by_size_and_open_by_lineage(pg, project) -> None:
    lib = await seed_images(pg, project, {'big': ['a1', 'a2', 'a3'], 'small': ['b1', 'b2']}, ['s1'])
    env = await make_env(pg, lib)
    run = await full_build(env)
    async with async_session_factory()() as session:
        first = await service.groups(
            session, project, AsyncMock(), level='image', purpose='dedup', min_size=2, has_holdout=None,
            cursor=None, limit=1,
        )  # fmt: skip
    assert [g.size for g in first.items] == [3]
    assert first.next_cursor is not None
    async with async_session_factory()() as session:
        second = await service.groups(
            session, project, AsyncMock(), level='image', purpose='dedup', min_size=2, has_holdout=None,
            cursor=first.next_cursor, limit=1,
        )  # fmt: skip
    assert [g.size for g in second.items] == [2]
    assert second.next_cursor is None
    async with async_session_factory()() as session:
        detail = await service.group(
            session,
            project,
            AsyncMock(search=AsyncMock(return_value={'aggregations': {'held': {'buckets': []}}})),
            'image',
            uuid.UUID(first.items[0].group_id),
        )
    assert {m.member_id for m in detail.members} == {lib.wire(n) for n in ('a1', 'a2', 'a3')}
    assert sum(m.is_representative for m in detail.members) == 1
    async with async_session_factory()() as session:
        listed = await service.runs(session, project, 'image', 10)
        assert run is not None
        one = await service.run(session, project, run.run_id)
    assert run is not None
    assert [r.id for r in listed.items] == [str(run.run_id)]
    assert one.dedup_groups == 2


async def test_another_projects_runs_and_groups_are_not_found(pg, project) -> None:
    lib = await seed_images(pg, project, {'g': ['a1', 'a2']}, ['s1'])
    run = await full_build(await make_env(pg, lib))
    other = await make_project()
    async with async_session_factory()() as session:
        assert run is not None
        with pytest.raises(RequestRejectedError) as missing:
            await service.run(session, other, run.run_id)
    assert missing.value.status_code == 404
    async with async_session_factory()() as session:
        page = await service.groups(
            session, other, AsyncMock(), level='image', purpose='dedup', min_size=2, has_holdout=None,
            cursor=None, limit=10,
        )  # fmt: skip
    assert page.items == []


async def test_a_bad_cursor_is_422(project) -> None:
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as bad:
            await service.groups(
                session, project, AsyncMock(), level='image', purpose='dedup', min_size=2, has_holdout=None,
                cursor='not-a-cursor', limit=10,
            )  # fmt: skip
    assert bad.value.status_code == 422


def _photos(pg, project, count: int = 2) -> list[str]:
    """``count`` photos of the project, by wire id in ascending order."""
    ids = sorted(uuid.uuid4().hex for _ in range(count))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        for n, image_id in enumerate(ids):
            c.execute(
                'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
                "height, frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', "
                "'test')",
                (project, uuid.UUID(image_id), bytes([n + 1]) * 16, f'root/{image_id}.jpg'),
            )
    return ids


async def test_a_decision_is_stored_once_and_marks_both_members(pg, project) -> None:
    a, z = _photos(pg, project)
    body = wire.NearDupDecisionIn(level='image', a_id=z, b_id=a, decision='different')
    async with async_session_factory()() as session:
        first = await service.decide(session, project, body)
    async with async_session_factory()() as session:
        again = await service.decide(session, project, body.model_copy(update={'decision': 'same'}))
    assert (first.a_id, first.b_id) == (a, z)
    assert again.id == first.id
    assert again.decision == 'same'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        pend = c.execute(
            'SELECT member_id FROM near_dup_pending WHERE project_id = %s ORDER BY member_id',
            (project,),
        ).fetchall()
        keys = c.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s AND image_id = ANY(%s) '
            'ORDER BY photo_key',
            (project, [uuid.UUID(a), uuid.UUID(z)]),
        ).fetchall()
        live = c.execute(
            "SELECT count(*) FROM claims c WHERE c.project_id = %s AND c.kind = 'duplicate_verdict' "
            'AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)',
            (project,),
        ).fetchone()
    assert pend == keys
    assert len(keys) == 2
    assert live == (1,)
    async with async_session_factory()() as session:
        await service.undecide(session, project, uuid.UUID(first.id))
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as gone:
            await service.undecide(session, project, uuid.UUID(first.id))
    assert gone.value.status_code == 404


async def test_a_decision_naming_no_wire_id_is_refused(project) -> None:
    body = wire.NearDupDecisionIn(level='image', a_id='z', b_id='a', decision='same')
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as bad:
            await service.decide(session, project, body)
    assert bad.value.status_code == 422


async def test_a_decision_on_a_member_the_project_does_not_hold_is_404(pg, project) -> None:
    (a,) = _photos(pg, project, 1)
    body = wire.NearDupDecisionIn(level='image', a_id=a, b_id='ff' * 16, decision='same')
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as gone:
            await service.decide(session, project, body)
    assert gone.value.status_code == 404


async def test_two_concurrent_decides_leave_one_live_verdict(pg, project) -> None:
    """Ruling 7 of lane S5: both decides lock the pair before they read its live verdict, so the
    second waits, sees the first's verdict and withdraws it (one live verdict, one id)."""
    a, z = _photos(pg, project)

    async def decide(decision: str) -> wire.NearDupDecisionView:
        body = wire.NearDupDecisionIn(level='image', a_id=a, b_id=z, decision=decision)
        async with async_session_factory()() as session:
            return await service.decide(session, project, body)

    async with asyncio.timeout(30), asyncio.TaskGroup() as group:
        tasks = [group.create_task(decide(d)) for d in ('same', 'different')]
    assert tasks[0].result().id == tasks[1].result().id
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        live = c.execute(
            "SELECT count(*) FROM claims c WHERE c.project_id = %s AND c.kind = 'duplicate_verdict' "
            'AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id)',
            (project,),
        ).fetchone()
    assert live == (1,)


def test_a_decision_needs_two_different_members() -> None:
    with pytest.raises(ValueError, match='two different members'):
        wire.NearDupDecisionIn(level='item', a_id='x', b_id='x', decision='same')
