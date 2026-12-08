"""The restore's own job row survives the swap (chapter 11 gate, run 2, observation 1).

The ``backup_restore`` job runs in the live database, which the swap sets aside; the restored database is a copy of
an earlier moment and never held the row, so a client polling ``GET /jobs/<id>`` (the kit, the CLI, the screen)
saw it vanish. The prepare writes the row, finished, into the restore database.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import pytest
from fixtures.job_rows import deployment_session, new_job, sql

from src.db.repos import jobs as repo


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db


def test_a_job_row_is_written_into_another_database_as_completed_with_its_result(
    pg: PgDatabase,
) -> None:
    engine = pg.engine('app')
    with deployment_session(engine) as session:
        queued = repo.insert_queued(
            session,
            new_job(
                None,
                'backup_restore',
                queue='backup',
                exclusive_group='backup',
                params={'run_id': 'p', 'confirm': 'c'},
                max_queue_wait=dt.timedelta(hours=2),
            ),
        ).job
    with deployment_session(engine) as session:
        row = repo.get_carried(session, queued.id)
    assert row is not None
    # the restored database does not hold the row the live one had
    sql(pg, 'DELETE FROM jobs WHERE id = %s', queued.id)

    from sqlalchemy.orm import Session

    result = {
        'run_id': str(queued.id),
        'status': 'prepared',
        'restore_db': 'openprocessor_restore_1',
    }
    with Session(pg.engine('super')) as session, session.begin():
        assert repo.insert_finished_copy(session, row, result) is True
    with Session(pg.engine('super')) as session, session.begin():
        assert (
            repo.insert_finished_copy(session, row, result) is False
        )  # the same id is not written twice

    [found] = sql(
        pg,
        'SELECT kind, status, queue, exclusive_group, params, result, owner, lease_expires_at, '
        'finished_at IS NOT NULL, requested_by_user_key FROM jobs WHERE id = %s',
        queued.id,
    )
    assert found == (
        'backup_restore',
        'completed',
        'backup',
        'backup',
        {'run_id': 'p', 'confirm': 'c'},
        result,
        None,
        None,
        True,
        None,  # the system started it: no person in either database
    )
