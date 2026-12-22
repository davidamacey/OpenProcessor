"""The drain's claims and closes against a real PostgreSQL 18 (pending the wave run): rows claimed with ``SKIP
LOCKED`` are disjoint, a close deletes what is stored and releases the members, a crash is counted and the third fails
the row, a member inserted against its original's close is released exactly once in either order, and the whole job
runs against real rows with a fake engine.

``.venv/bin/python -m pytest tests/phone/test_upload_process_db.py -m db``
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import new_project

from src.db.repos import phone_uploads as repo
from src.db.session import async_session_factory, project_tx
from src.domain import phone_processing
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.periodic import phone_upload_drain, runner
from src.services.phone import upload_process
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

JOB = uuid.UUID('00000000-0000-0000-0000-0000000000d1')
OTHER_JOB = uuid.UUID('00000000-0000-0000-0000-0000000000d2')
WAIT_S = 0.5


@pytest.fixture
def project(pg: PgDatabase) -> uuid.UUID:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return new_project(conn)


def _new(
    tag: int, role: str = 'original', of: uuid.UUID | None = None, state: str = 'queued'
) -> repo.NewUpload:
    return repo.NewUpload(
        device_key=None,
        role=role,
        content_sha256=bytes([tag]) * 32,
        imohash=f'{tag:02x}' * 16,
        size_bytes=10,
        kept_key=f'k/{tag}',
        extension='',
        image_id=uuid.uuid4() if role == 'original' else None,
        of_image_id=of,
        local_ref=f'ref{tag}',
        client_name=None,
        state=state,
    )


@asynccontextmanager
async def _tx(project: uuid.UUID) -> AsyncIterator[Any]:
    async with async_session_factory()() as session, project_tx(session, project):
        yield session


async def _accept(project: uuid.UUID, *news: repo.NewUpload) -> list[repo.UploadRow]:
    async with _tx(project) as session:
        return [(await repo.accept(session, project, n)).row for n in news]


async def _rows(project: uuid.UUID) -> dict[int, repo.UploadRow]:
    async with _tx(project) as session:
        held = await repo.by_content(session, project, [bytes([t]) * 32 for t in range(1, 40)])
    return {r.content_sha256[0]: r for rows in held.values() for r in rows}


def test_two_claims_at_once_take_disjoint_rows(project: uuid.UUID) -> None:
    async def run() -> None:
        await _accept(project, *[_new(t) for t in range(1, 11)])
        first_has_rows = asyncio.Event()
        release_first = asyncio.Event()
        got: dict[str, list[repo.UploadRow]] = {}

        async def first() -> None:
            async with _tx(project) as session:
                got['first'] = await repo.claim_due(session, project, JOB, 6)
                first_has_rows.set()
                await release_first.wait()

        async def second() -> None:
            await first_has_rows.wait()
            async with _tx(project) as session:
                got['second'] = await repo.claim_due(session, project, OTHER_JOB, 6)
            release_first.set()

        await asyncio.gather(first(), second())
        keys = {r.upload_key for r in got['first']}
        assert len(got['first']) == 6
        assert len(got['second']) == 4, 'the rows the first still holds are skipped, not waited for'
        assert keys.isdisjoint(r.upload_key for r in got['second'])

    asyncio.run(run())


def test_a_close_deletes_the_stored_rows_releases_their_members_and_fences_by_the_job(
    project: uuid.UUID,
) -> None:
    async def run() -> None:
        (original,) = await _accept(project, _new(1))
        assert original.image_id is not None
        (member,) = await _accept(project, _new(2, 'motion', original.image_id, 'waiting'))
        async with _tx(project) as session:
            claimed = await repo.claim_due(session, project, JOB, 5)
        assert [r.upload_key for r in claimed] == [original.upload_key], (
            'a waiting member is not claimed'
        )
        async with _tx(project) as session:
            assert (
                await repo.finish_stored(session, project, OTHER_JOB, [original.upload_key]) == []
            )
        async with _tx(project) as session:
            ids = await repo.finish_stored(session, project, JOB, [original.upload_key])
            assert await repo.release_members(session, project, ids) == 1
        rows = await _rows(project)
        assert 1 not in rows
        assert rows[2].state == 'queued'
        assert rows[2].upload_key == member.upload_key

    asyncio.run(run())


def test_a_crash_is_counted_and_the_third_fails_the_row_with_its_members(
    project: uuid.UUID,
) -> None:
    async def run() -> None:
        (original,) = await _accept(project, _new(1))
        assert original.image_id is not None
        await _accept(project, _new(2, 'edited', original.image_id, 'waiting'))
        for crash in (1, 2):
            async with _tx(project) as session:
                await repo.claim_due(session, project, JOB, 5)
            async with _tx(project) as session:
                reset = await repo.reset_dead_claims(session, project)
            assert reset == repo.Reset(requeued=1, failed_originals=())
            assert (await _rows(project))[1].crashes == crash
        async with _tx(project) as session:
            await repo.claim_due(session, project, JOB, 5)
        async with _tx(project) as session:
            reset = await repo.reset_dead_claims(session, project)
            await repo.fail_members_of(
                session,
                project,
                reset.failed_originals,
                phone_processing.ORIGINAL_NOT_STORED,
                phone_processing.ORIGINAL_NOT_STORED_WORDS,
            )
        rows = await _rows(project)
        assert (rows[1].state, rows[1].last_error_code) == ('failed', 'processing_failed')
        assert (rows[2].state, rows[2].last_error_code) == ('failed', 'upload_original_not_stored')

    asyncio.run(run())


def test_a_photo_that_kills_every_batch_is_refused_alone_and_its_neighbours_are_stored(
    project: uuid.UUID,
) -> None:
    async def run() -> None:
        bad, *_good = await _accept(project, *[_new(t) for t in range(1, 7)])
        stored: list[int] = []
        for _delivery in range(20):
            async with _tx(project) as session:
                await repo.reset_dead_claims(session, project)
                claimed = await repo.claim_due(session, project, JOB, 5)
            keys = [r.upload_key for r in claimed]
            if not keys:
                break
            if bad.upload_key in keys:
                continue  # the worker died: nothing of this batch is written
            async with _tx(project) as session:
                await repo.finish_stored(session, project, JOB, keys)
            stored += keys
        assert len(stored) == 5, 'every other photo is stored'
        left = await _rows(project)
        assert {tag: (r.state, r.last_error_code) for tag, r in left.items()} == {
            1: ('failed', 'processing_failed')
        }

    asyncio.run(run())


def test_a_row_that_was_in_a_crash_is_claimed_alone_and_clean_rows_together(
    project: uuid.UUID,
) -> None:
    async def run() -> None:
        first, second = await _accept(project, _new(1), _new(2))
        async with _tx(project) as session:
            await repo.claim_due(session, project, JOB, 5)
        async with _tx(project) as session:
            await repo.reset_dead_claims(session, project)
        clean = await _accept(project, _new(3), _new(4))
        taken = []
        for _ in range(4):
            async with _tx(project) as session:
                taken.append([r.upload_key for r in await repo.claim_due(session, project, JOB, 5)])
        assert taken == [[first.upload_key], [second.upload_key], [r.upload_key for r in clean], []]

    asyncio.run(run())


def test_a_given_up_photo_is_tried_again_alone_a_day_later_with_its_members(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    async def fail_all() -> None:
        (original,) = await _accept(project, _new(1))
        assert original.image_id is not None
        (unreadable,) = await _accept(project, _new(3))
        await _accept(project, _new(2, 'edited', original.image_id, 'waiting'))
        async with _tx(project) as session:
            await repo.claim_due(session, project, JOB, 5)
            await repo.fail(
                session,
                project,
                JOB,
                [
                    (original.upload_key, 'processing_failed', 'x'),
                    (unreadable.upload_key, 'format_undetected', 'y'),
                ],
            )
            await repo.fail_members_of(
                session, project, [original.image_id], phone_processing.ORIGINAL_NOT_STORED, 'z'
            )

    async def retry() -> int:
        async with _tx(project) as session:
            return await repo.retry_given_up(
                session, project, dt.datetime.now(dt.UTC) - dt.timedelta(days=1)
            )

    asyncio.run(fail_all())
    assert asyncio.run(retry()) == 0, 'not before its day'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "UPDATE phone_uploads SET updated_at = now() - interval '25 hours' WHERE project_id = %s",
            (project,),
        )
    assert asyncio.run(retry()) == 1

    async def after() -> None:
        rows = await _rows(project)
        assert (rows[1].state, rows[1].last_error_code) == ('queued', None)
        assert (rows[2].state, rows[2].last_error_code) == ('waiting', None)
        assert rows[3].state == 'failed', 'a file that is itself at fault is not tried again'
        async with _tx(project) as session:
            await repo.claim_due(session, project, JOB, 5)
        async with _tx(project) as session:
            reset = await repo.reset_dead_claims(session, project)
        assert reset.failed_originals == (rows[1].image_id,), 'one try a day, not three'

    asyncio.run(after())


@pytest.mark.parametrize('hook_first', [True, False])
def test_a_member_against_its_originals_close_ends_queued_exactly_once_in_either_order(
    project: uuid.UUID, hook_first: bool
) -> None:
    async def run() -> None:
        (original,) = await _accept(project, _new(1))
        assert original.image_id is not None
        original_id = original.image_id
        async with _tx(project) as session:
            await repo.claim_due(session, project, JOB, 5)
        hook_locked = asyncio.Event()
        hook_commit = asyncio.Event()

        async def hook() -> None:
            async with _tx(project) as session:
                found = await repo.lock_original(session, project, original_id)
                state = 'waiting' if found is not None else 'queued'
                await repo.accept(session, project, _new(2, 'motion', original.image_id, state))
                hook_locked.set()
                await hook_commit.wait()

        async def close() -> None:
            async with _tx(project) as session:
                ids = await repo.finish_stored(session, project, JOB, [original.upload_key])
                await repo.release_members(session, project, ids)

        if hook_first:
            hooked = asyncio.create_task(hook())
            await hook_locked.wait()
            closing = asyncio.create_task(close())
            await asyncio.sleep(WAIT_S)
            assert not closing.done(), 'the close waits for the hook that holds the original'
            hook_commit.set()
            await asyncio.gather(hooked, closing)
        else:
            await close()
            hook_commit.set()
            await hook()
        member = (await _rows(project))[2]
        assert member.state == 'queued'
        assert 1 not in await _rows(project)

    asyncio.run(run())


def test_the_whole_job_runs_real_rows_with_a_fake_engine(
    project: uuid.UUID, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ingest(request: Any, kept: Any, **_kw: Any) -> BatchIngestResult:
        results = [IngestResult(status='success') for _ in request.photos]
        return BatchIngestResult(
            status='success', summary=IngestSummary(successful=len(results)), results=results
        )

    @asynccontextmanager
    async def bound(_ctx: Any) -> AsyncIterator[uuid.UUID]:
        yield project

    class Ctx:
        job_id = JOB

        def cancelled(self) -> bool:
            return False

        def paused(self) -> bool:
            return False

        def lost(self) -> bool:
            return False

        def slice_due(self) -> bool:
            return False

        async def progress(self, *_a: Any, **_k: Any) -> None:
            return None

        async def client(self, _name: str) -> Any:
            return SimpleNamespace(service=lambda: _service())

    async def _service() -> object:
        return object()

    monkeypatch.setattr(upload_process, 'bound_job_project', bound)
    monkeypatch.setattr(upload_process, 'ingest_kept_files', ingest)
    monkeypatch.setattr(upload_process, 'current_project_key', lambda: 12)
    monkeypatch.setattr(upload_process, 'get_class_registry', lambda: None)
    followed_up: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def start_follow_ups(project_id: uuid.UUID, run_id: uuid.UUID) -> None:
        followed_up.append((project_id, run_id))

    monkeypatch.setattr(upload_process.after_photo_run, 'start_follow_ups', start_follow_ups)

    async def run() -> None:
        originals = await _accept(project, *[_new(t) for t in range(1, 6)])
        assert originals[0].image_id is not None
        await _accept(project, _new(9, 'motion', originals[0].image_id, 'waiting'))
        monkeypatch.setattr(upload_process, '_record_member', _stored_member)
        result = await upload_process.run_job(fake_job_context(Ctx()))
        assert result == {'processed': 6}
        assert followed_up == [(project, JOB)]
        assert await _rows(project) == {}

    async def _stored_member(_project: uuid.UUID, row: repo.UploadRow) -> Any:
        from src.services.phone import upload_outcome

        return upload_outcome.stored(row)

    asyncio.run(run())


def _library(pg: PgDatabase) -> uuid.UUID:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
    return project


def test_the_tick_starts_a_drain_for_stranded_rows_and_not_for_a_quiet_or_a_far_away_library(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    stranded, processing, later, quiet = (_library(pg) for _ in range(4))
    started: list[uuid.UUID] = []

    async def start(project_id: uuid.UUID, _kind: str, _key: str, **_kw: Any) -> bool:
        started.append(project_id)
        return True

    monkeypatch.setattr(phone_upload_drain, 'start_job_or_busy', start)

    async def seed() -> None:
        await _accept(stranded, _new(1))
        await _accept(processing, _new(2))
        async with _tx(processing) as session:
            await repo.claim_due(session, processing, JOB, 5)
        (held,) = await _accept(later, _new(3))
        async with _tx(later) as session:
            await repo.claim_due(session, later, JOB, 5)
            await repo.defer(
                session, later, JOB, [held.upload_key], 3600.0, 'engine_unavailable', 'later'
            )

    asyncio.run(seed())
    runner.run_periodic('phone_upload_drain', phone_upload_drain.tick())
    assert stranded in started
    assert processing in started, (
        'a row left processing by a dead worker is taken back by a new drain'
    )
    assert later not in started, 'a row held up into the future is not due'
    assert quiet not in started


def test_the_tick_deletes_old_refusals_of_no_device_and_keeps_the_rest(
    pg: PgDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _library(pg)

    async def never(_project: uuid.UUID, _kind: str, _key: str, **_kw: Any) -> bool:
        return True

    monkeypatch.setattr(phone_upload_drain, 'start_job_or_busy', never)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for tag, age in ((1, 40), (2, 5)):
            conn.execute(
                'INSERT INTO phone_uploads (project_id, role, content_sha256, imohash, size_bytes, kept_key, '
                "image_id, state, last_error_code, updated_at) VALUES (%s, 'original', %s, %s, 10, 'k', "
                "gen_random_uuid(), 'failed', 'format_undetected', now() - make_interval(days => %s))",
                (project, bytes([tag]) * 32, 'a' * 32, age),
            )
    runner.run_periodic('phone_upload_drain', phone_upload_drain.tick())
    assert set(asyncio.run(_rows(project))) == {2}
