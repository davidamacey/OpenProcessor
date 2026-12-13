"""The statements of an import's rows and its ledger. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import uuid

import pytest
from fixtures.job_rows import make_project, sql

from src.db.repos import dataset_import_rows as repo
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _job(pg, project: uuid.UUID) -> uuid.UUID:
    [(job,)] = sql(
        pg,
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, 'noop', 'jobs', 'queued', interval '1 hour', 'test') RETURNING id",
        project,
    )
    return job


def _found(row):
    assert row is not None
    return row


@pytest.mark.asyncio
async def test_an_import_and_its_ledger_round_trip(pg) -> None:
    project = make_project(pg)
    run, undo, second = _job(pg, project), _job(pg, project), _job(pg, project)
    import_id = uuid.uuid4()
    async with async_session_factory()() as session, project_tx(session, project):
        await repo.insert_import(
            session,
            import_id=import_id,
            project_id=project,
            job_id=run,
            source='coco/a',
            source_format='coco',
            mapping={},
            request={},
            scan={'import_key': 'k1'},
        )
        assert (await repo.get_import(session, import_id)) is not None
        assert [r.id for r in await repo.list_newest_first(session)] == [import_id]
        assert _found(await repo.import_of_job(session, run)).id == import_id
        assert _found(await repo.latest_with_key(session, ['k1'])).id == import_id
        assert await repo.latest_with_key(session, ['other']) is None

        await repo.set_run_job(session, import_id, second)
        await repo.set_undo_job(session, import_id, undo)
        await repo.set_mapping(session, import_id, {'a': 1})
        await repo.merge_scan(session, import_id, {'freeze_record': 'x'})
        await repo.set_report(session, import_id, {'n': 2})
        session.expire_all()  # the updates ran as statements, not through the loaded object
        record = _found(await repo.get_import(session, import_id))
        assert (record.job_id, record.undo_job_id, record.mapping, record.report) == (
            second,
            undo,
            {'a': 1},
            {'n': 2},
        )
        assert record.scan == {'import_key': 'k1', 'freeze_record': 'x'}

        values = [
            {
                'import_id': import_id,
                'image_key': f'img/{n}.jpg',
                'status': 'pending',
                'detail': {'ord': n, 'split': 'train', 'label_state': 'labeled'},
            }
            for n in range(1, 4)
        ]
        await repo.seed_pending(session, values)
        await repo.seed_pending(session, values)  # a second seed leaves the rows alone
        claimed = await repo.claim_pending(session, import_id, 2, after=0)
        assert [k for k, _ in claimed] == ['img/1.jpg', 'img/2.jpg']

        changed = await repo.patch_row(
            session,
            import_id,
            'img/1.jpg',
            status='written',
            error=None,
            detail={'items': []},
            photo_key=None,
        )
        assert changed == 1
        missing = await repo.patch_row(
            session,
            import_id,
            'img/none.jpg',
            status='failed',
            error='x',
            detail={},
            photo_key=None,
        )
        assert missing == 0

        page = await repo.ledger_page(session, import_id, last=-1, statuses=None, limit=10)
        assert [r.image_key for r in page] == ['img/1.jpg', 'img/2.jpg', 'img/3.jpg']
        written = await repo.ledger_page(
            session, import_id, last=-1, statuses=['written'], limit=10
        )
        assert [r.image_key for r in written] == ['img/1.jpg']

        everything = repo.EntryFilter()
        assert await repo.entry_total(session, import_id, everything) == 3
        assert await repo.entry_total(session, import_id, repo.EntryFilter(status='ok')) == 1
        first = await repo.entry_rows(session, import_id, everything, after=None, limit=2)
        assert [r['image_key'] for r in first] == ['img/1.jpg', 'img/2.jpg']

        await repo.mark_undone(session, import_id)
        session.expire_all()
        assert _found(await repo.get_import(session, import_id)).undone_at is not None
        undone = await repo.ledger_page(session, import_id, last=-1, statuses=['undone'], limit=10)
        assert [r.image_key for r in undone] == ['img/1.jpg']
