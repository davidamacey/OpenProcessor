"""The job row a restore or an undo carries into the database the swap brings in (C11-7b, ch11 run 5).

``GET /curation/jobs/<id>`` shows a deployment job to the person who started it only
(``services/jobs/status.get_job``): a copy without that person answers 404 ``job_not_found`` to them. The copy
names the person by the public ``users.id``, resolved to the key the other database gives them, else to that
database's owner (the person is not in that copy of the library). Offline: the
statement is compiled, never run; the database proof is ``tests/db/test_backup_restore_seed_db.py``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import fields
from typing import Any

from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from src.db.repos import jobs as jobs_repo
from tests._fake_args import fake_as


PERSON = uuid.UUID('0190f2a4-7c1e-7d3b-9a55-1f2e3d4c5b6a')
NOW = dt.datetime(2026, 12, 4, 6, 0, tzinfo=dt.UTC)


def _row(user_key: int | None) -> jobs_repo.JobRow:
    values: dict[str, Any] = dict.fromkeys(f.name for f in fields(jobs_repo.JobRow))
    values.update(
        id=uuid.UUID('01a23f61-ed02-760a-a1e1-b98d32c25214'),
        kind='backup_restore_finish',
        scope='',
        queue='backup',
        status='running',
        params={'action': 'undo'},
        progress={},
        attempt=1,
        max_attempts=1,
        max_queue_wait=dt.timedelta(hours=2),
        requested_by='api',
        requested_by_user_key=user_key,
        created_at=NOW,
        updated_at=NOW,
    )
    return jobs_repo.JobRow(**values)


class _Capture:
    def __init__(self) -> None:
        self.statements: list[Any] = []

    def execute(self, statement: Any) -> Any:
        self.statements.append(statement)
        return self

    @staticmethod
    def first() -> tuple[uuid.UUID]:
        return (uuid.uuid4(),)


def _written(carried: jobs_repo.CarriedJob) -> tuple[str, dict[str, Any]]:
    session = _Capture()
    assert jobs_repo.insert_finished_copy(
        fake_as(Session, session), carried, {'status': 'prepared'}
    )
    [statement] = session.statements
    compiled = statement.compile(dialect=postgresql.dialect())
    return str(compiled), dict(compiled.params)


def test_the_copy_names_the_person_by_their_public_id_else_the_owner() -> None:
    sql, params = _written(jobs_repo.CarriedJob(row=_row(7), person_id=PERSON))
    head = sql.split(' VALUES ')[0]
    assert 'requested_by_user_key' in head, sql
    assert 'coalesce((SELECT users.user_key' in sql, sql
    assert 'WHERE users.id = ' in sql, sql
    assert 'WHERE users.is_owner)' in sql, sql
    assert PERSON in params.values()
    assert 7 not in params.values()  # the key is the other database's, never this one's


def test_a_job_the_system_started_is_copied_with_no_person() -> None:
    sql, params = _written(jobs_repo.CarriedJob(row=_row(None), person_id=None))
    assert 'users' not in sql
    assert params['requested_by_user_key'] is None
