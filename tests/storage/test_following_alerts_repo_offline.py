"""The alert repository with no database: one statement that deletes the alerts no sighting names, scoped to the
project. The plan test as the application role is ``tests/db/test_following_alerts_plans.py`` (pending the wave run)."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from sqlalchemy.dialects import postgresql

from src.db.repos import following_alerts
from tests._fake_args import fake_session


PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000aa')


def _sql() -> str:
    statement = following_alerts.delete_memberless_statement(PROJECT)
    return ' '.join(str(statement.compile(dialect=postgresql.dialect())).split())


def test_the_delete_is_one_statement_scoped_to_the_project_that_probes_the_members_by_alert() -> (
    None
):
    sql = _sql()
    assert sql.startswith(
        'DELETE FROM following_alerts WHERE following_alerts.project_id = %(project_id_1)s'
    )
    # one probe of the members per alert (a scalar subquery with a limit, which the planner never turns into an
    # anti join over a scan of every project's sightings)
    assert (
        'coalesce((SELECT true AS anon_1 FROM following_alert_sightings WHERE following_alert_sightings.alert_key = '
        'following_alerts.alert_key LIMIT %(param_1)s::INTEGER), false) IS false' in sql
    )
    assert 'OFFSET' not in sql
    assert 'RETURNING' not in sql


class _Result:
    rowcount = 3


class _Session:
    def __init__(self) -> None:
        self.statements: list[Any] = []

    async def execute(self, statement: Any) -> _Result:
        self.statements.append(statement)
        return _Result()


def test_the_function_runs_that_one_statement_and_answers_the_count() -> None:
    session = _Session()
    deleted = asyncio.run(following_alerts.delete_memberless_alerts(fake_session(session), PROJECT))
    assert deleted == 3
    assert len(session.statements) == 1
