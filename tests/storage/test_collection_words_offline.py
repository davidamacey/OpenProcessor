"""The definer word reader of revision 0030, read as text with no database.

What only a server answers (the body compiles, reads ``ix_entity_state_words``, keeps projects apart) is in
``tests/curation/cross_project_leak/test_collection_words_isolation.py`` and ``tests/db/test_entity_words_plans.py``.
"""

from __future__ import annotations

import importlib
import io

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.migrations.schema_0030 import collection_words
from src.db.models.gallery import COLLECTION_KINDS, COLLECTION_WORDS


REVISION = 'src.db.migrations.versions.0030_collection_words'
BODY = collection_words.CREATE_STATEMENT


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(REVISION), name)()
    return buffer.getvalue()


def test_the_function_is_a_safe_definer_that_reads_the_bound_project_first() -> None:
    assert f'CREATE OR REPLACE FUNCTION public.{collection_words.NAME}(' in BODY
    assert 'SECURITY DEFINER' in BODY
    assert 'SET search_path = pg_catalog, pg_temp' in BODY
    assert '#variable_conflict error' in BODY
    assert 'v_project uuid := public.op_bound_project_strict()' in BODY
    assert 'WHERE s.project_id = v_project AND ' in BODY


def test_the_body_holds_the_expression_and_predicate_of_the_index_it_reads() -> None:
    # the index stores the expression with its columns bare; the body names them through its alias
    bare = BODY.replace('s.name', 'name').replace('s.description', 'description')
    bare = bare.replace('s.note', 'note').replace('public.op_simple', 'op_simple')
    assert COLLECTION_WORDS in bare
    assert 'kind IN (' + ', '.join(f"'{k}'" for k in COLLECTION_KINDS) + ')' in BODY.replace(
        's.kind', 'kind'
    )


def test_no_statement_binds_a_name_because_a_colon_in_a_body_is_not_a_parameter() -> None:
    for statement in (
        collection_words.CREATE_STATEMENT,
        collection_words.REVOKE_STATEMENT,
        collection_words.DROP_STATEMENT,
    ):
        assert not sa.text(statement).compile().params, statement[:80]


def test_the_upgrade_creates_the_function_then_takes_execute_from_the_public() -> None:
    rendered = _render('upgrade')
    assert rendered.index('CREATE OR REPLACE FUNCTION') < rendered.index('REVOKE ALL ON FUNCTION')
    assert 'FROM PUBLIC' in rendered


def test_the_downgrade_drops_the_function() -> None:
    assert f'DROP FUNCTION public.{collection_words.SIGNATURE}' in _render('downgrade')
