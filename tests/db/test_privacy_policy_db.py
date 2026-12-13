"""The privacy row's writes and plans against PostgreSQL (pending the wave run).

The first write creates the row at revision 1; a later one is compare-and-set on the revision; a stale
one raises with the current revision. Every write carries the six display actions and a read returns them. Both statements read or write by the primary key
``pk_privacy_policies`` (the plan cases: no sequential scan of the table, which holds a row per
project). The pattern of ``test_events_cursor.py``.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import new_project
from sqlalchemy.dialects import postgresql

from src.db.repos.privacy_policies import (
    PolicyRevisionConflictError,
    put_policy,
    read_policy,
    read_statement,
    update_statement,
)
from src.db.session import async_session_factory, project_tx
from src.domain.privacy_display import PrivacyValues


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def project(pg_env: Any) -> uuid.UUID:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        return new_project(conn)


async def _put(
    project: uuid.UUID,
    mode: str,
    revision: int,
    days: int | None = None,
    actions: PrivacyValues | None = None,
) -> Any:
    async with async_session_factory()() as session, project_tx(session, project):
        return await put_policy(
            session,
            project,
            plate_mode=mode,
            raw_retention_days=days,
            actions=PrivacyValues() if actions is None else actions,
            expected_revision=revision,
            by='test',
        )


async def _read(project: uuid.UUID) -> Any:
    async with async_session_factory()() as session, project_tx(session, project):
        return await read_policy(session, project)


def test_a_project_with_no_row_reads_none_then_the_first_write_creates_it(
    project: uuid.UUID,
) -> None:
    assert asyncio.run(_read(project)) is None
    row = asyncio.run(_put(project, 'raw', 0, 90))
    assert (row.plate_mode, row.raw_retention_days, row.revision) == ('raw', 90, 1)
    assert asyncio.run(_read(project)) == row


def test_a_second_create_is_a_conflict_that_names_the_current_revision(
    project: uuid.UUID,
) -> None:
    asyncio.run(_put(project, 'raw', 0))
    with pytest.raises(PolicyRevisionConflictError) as raised:
        asyncio.run(_put(project, 'off', 0))
    assert raised.value.current_revision == 1


def test_a_change_moves_the_revision_and_a_stale_one_is_refused(project: uuid.UUID) -> None:
    asyncio.run(_put(project, 'raw', 0))
    row = asyncio.run(_put(project, 'off', 1))
    assert (row.plate_mode, row.revision) == ('off', 2)
    with pytest.raises(PolicyRevisionConflictError) as raised:
        asyncio.run(_put(project, 'raw', 1))
    assert raised.value.current_revision == 2
    assert asyncio.run(_read(project)).plate_mode == 'off'


def test_a_stale_write_to_a_project_with_no_row_is_a_conflict_at_revision_zero(
    project: uuid.UUID,
) -> None:
    with pytest.raises(PolicyRevisionConflictError) as raised:
        asyncio.run(_put(project, 'raw', 3))
    assert raised.value.current_revision == 0


def test_a_write_stores_the_six_actions_and_a_later_write_replaces_them(
    project: uuid.UUID,
) -> None:
    blurred = PrivacyValues(face_in_app='blur', plate_shares='hide', plate_exports='blur')
    created = asyncio.run(_put(project, 'raw', 0, actions=blurred))
    assert created.actions == blurred
    assert asyncio.run(_read(project)).actions == blurred
    replaced = asyncio.run(_put(project, 'raw', 1, actions=PrivacyValues(face_shares='hide')))
    assert replaced.actions == PrivacyValues(face_shares='hide')
    assert asyncio.run(_read(project)).actions == PrivacyValues(face_shares='hide')


def test_a_clone_copies_the_mode_and_leaves_the_source_alone(
    pg_env: Any, project: uuid.UUID
) -> None:
    from src.services.curation.privacy_policy import clone_policy

    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        target = new_project(conn)

    async def clone() -> bool:
        async with async_session_factory()() as session:
            return await clone_policy(session, project, target)

    assert asyncio.run(clone()) is False  # nothing to copy yet
    assert asyncio.run(_read(target)) is None
    asyncio.run(_put(project, 'raw', 0, 60, PrivacyValues(plate_in_app='hide')))
    assert asyncio.run(clone()) is True
    copied = asyncio.run(_read(target))
    assert (copied.plate_mode, copied.raw_retention_days) == ('raw', 60)
    assert copied.actions == PrivacyValues(plate_in_app='hide')
    assert asyncio.run(_read(project)).revision == 1


def _plan(pg: Any, statement: Any) -> str:
    sql = str(
        statement.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    )
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        # one row per project is too small a table for the planner to prefer the index, so ask it
        # whether the key can serve the statement at all
        conn.execute('SET enable_seqscan = off')
        return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql).fetchall())


def test_the_read_and_the_write_use_the_primary_key(pg_env: Any, project: uuid.UUID) -> None:
    for statement in (
        read_statement(project),
        update_statement(
            project,
            plate_mode='off',
            raw_retention_days=None,
            actions=PrivacyValues(),
            expected_revision=1,
            by='t',
        ),
    ):
        plan = _plan(pg_env, statement)
        assert 'pk_privacy_policies' in plan, plan
        assert not re.search(r'Seq Scan on privacy_policies\b', plan), plan
