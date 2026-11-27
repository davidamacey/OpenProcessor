"""The definer key readers of revision 0024, read as text with no database.

What only a server answers (the bodies compile, read their index, and keep projects apart) is in
``tests/curation/cross_project_leak/test_definer_reads_isolation.py`` and the plan tests that name the
indexes (``tests/db/test_library_*_plans.py``).
"""

from __future__ import annotations

import importlib
import io
import re

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.migrations.schema_0024 import definer_reads


REVISION = 'src.db.migrations.versions.0024_definer_reads'
NAMES = tuple(s.split('(')[0] for s in definer_reads.SIGNATURES)
BODIES = dict(zip(NAMES, definer_reads.CREATE_STATEMENTS, strict=True))


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(REVISION), name)()
    return buffer.getvalue()


@pytest.mark.parametrize('name', sorted(BODIES))
def test_each_function_is_a_safe_definer_that_reads_the_bound_project_first(name: str) -> None:
    body = BODIES[name]
    assert f'CREATE OR REPLACE FUNCTION public.{name}(' in body
    assert 'SECURITY DEFINER' in body
    # CREATE FUNCTION, "Writing SECURITY DEFINER Functions Safely": pg_temp last
    assert 'SET search_path = pg_catalog, pg_temp' in body
    assert '#variable_conflict error' in body
    assert 'v_project uuid := public.op_bound_project_strict()' in body


@pytest.mark.parametrize('name', sorted(BODIES))
def test_each_body_reads_one_table_of_schema_public_under_the_project_clause(name: str) -> None:
    body = BODIES[name]
    sources = re.findall(r'FROM public\.(\w+) AS (\w+)', body)
    assert len(sources) == 1, sources
    (_table, alias) = sources[0]
    assert f'WHERE {alias}.project_id = v_project AND ' in body


def test_no_statement_binds_a_name_because_a_colon_in_a_body_is_not_a_parameter() -> None:
    every = [*definer_reads.CREATE_STATEMENTS, definer_reads.REVOKE_STATEMENT]
    every.append(definer_reads.DROP_STATEMENT)
    for statement in every:
        assert not sa.text(statement).compile().params, statement[:80]


def test_the_upgrade_creates_every_function_then_takes_execute_from_the_public() -> None:
    rendered = _render('upgrade')
    for name in BODIES:
        assert f'FUNCTION public.{name}(' in rendered
    assert rendered.index('REVOKE ALL ON FUNCTION') > rendered.rindex('CREATE OR REPLACE FUNCTION')
    assert 'FROM PUBLIC' in rendered


def test_the_downgrade_drops_every_function() -> None:
    rendered = _render('downgrade')
    for signature in definer_reads.SIGNATURES:
        assert f'public.{signature}' in rendered
