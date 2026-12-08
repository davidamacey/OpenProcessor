"""A new project's vector tables, made by ``op_vector`` (15a section 6.1; pending the wave run).

The tables of the three default spaces exist after the create step, are owned by ``op_vector``, have
row security enabled and forced, and give ``op_app`` select, insert and delete only; ``op_app`` cannot
create, alter or drop in ``vec``; a re-run makes nothing; a project made without the step has no
tables and its ingest check names every space.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from psycopg import errors

from src.db import vector_ddl
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.vectors import missing_vector_tables
from src.db.session import async_session_factory, deployment_tx
from src.services.projects import lifecycle
from src.services.projects.records import record_from_row
from src.services.projects.store import run_repo


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

    from src.config.projects import ProjectRecord
    from src.db.repos.embedding_spaces import SpaceRow


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]


def _new_project() -> ProjectRecord:
    slug = f'vec-{uuid.uuid4().hex[:8]}'

    async def _create() -> ProjectRecord:
        row = await run_repo('a test project', lifecycle.building_row_for(slug, display_name=slug))
        return record_from_row(row)

    return asyncio.run(_create())


def _spaces(record: ProjectRecord) -> list[SpaceRow]:
    async def _read() -> list[SpaceRow]:
        spaces = await run_repo('read the spaces', list_spaces, record.id)
        return sorted(spaces, key=lambda s: (s.target, s.space_key))

    return asyncio.run(_read())


def _missing(record: ProjectRecord, spaces: list[SpaceRow]) -> list[str]:
    async def _read() -> list[str]:
        assert record.lock_key is not None
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            return await missing_vector_tables(session, record.lock_key, spaces)

    return asyncio.run(_read())


def test_the_create_step_makes_one_closed_table_per_default_space_owned_by_the_vector_role(
    pg: PgDatabase,
) -> None:
    record = _new_project()
    spaces = _spaces(record)
    assert len(spaces) == 3
    assert record.lock_key is not None
    tables = [vector_ddl.qualified_of(record.lock_key, s) for s in spaces]
    assert len(set(tables)) == 3
    assert sorted(asyncio.run(lifecycle.create_vector_tables(record))) == sorted(tables)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for table in tables:
            assert conn.execute(
                'SELECT relowner::regrole::text, relrowsecurity, relforcerowsecurity '
                'FROM pg_class WHERE oid = %s::regclass',
                (table,),
            ).fetchone() == (vector_ddl.OWNER_ROLE, True, True)
            granted = {
                privilege
                for privilege in ('SELECT', 'INSERT', 'DELETE', 'UPDATE', 'TRUNCATE')
                if conn.execute(
                    'SELECT has_table_privilege(%s, %s, %s)',
                    (pg.settings.app_user, table, privilege),
                ).fetchone()
                == (True,)
            }
            assert granted == {'SELECT', 'INSERT', 'DELETE'}
    assert _missing(record, spaces) == []


def test_a_rerun_of_the_create_step_makes_nothing() -> None:
    record = _new_project()
    asyncio.run(lifecycle.create_vector_tables(record))
    assert asyncio.run(lifecycle.create_vector_tables(record)) == []


def test_a_project_made_without_the_step_has_no_tables_and_the_ingest_check_names_each_space() -> (
    None
):
    record = _new_project()
    spaces = _spaces(record)
    assert _missing(record, spaces) == sorted(s.space_key for s in spaces)


def test_the_app_role_cannot_create_alter_or_drop_in_vec(pg: PgDatabase) -> None:
    record = _new_project()
    asyncio.run(lifecycle.create_vector_tables(record))
    assert record.lock_key is not None
    table = vector_ddl.qualified_of(record.lock_key, _spaces(record)[0])
    with psycopg.connect(pg.conninfo('app'), autocommit=True) as app:
        for statement in (
            'CREATE TABLE vec.intruder (id int)',
            f'ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY',
            f'DROP TABLE {table}',
        ):
            with pytest.raises(errors.InsufficientPrivilege):
                app.execute(statement)


def test_a_table_whose_force_flag_was_turned_off_is_refused_by_the_next_run(
    pg: PgDatabase,
) -> None:
    record = _new_project()
    asyncio.run(lifecycle.create_vector_tables(record))
    assert record.lock_key is not None
    table = vector_ddl.qualified_of(record.lock_key, _spaces(record)[0])
    with psycopg.connect(pg.conninfo('vector'), autocommit=True) as owner:
        owner.execute(f'ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY')
    from src.services.embedding_spaces.ddl import VectorTableError

    with pytest.raises(VectorTableError, match=re.escape(table)):
        asyncio.run(lifecycle.create_vector_tables(record))
