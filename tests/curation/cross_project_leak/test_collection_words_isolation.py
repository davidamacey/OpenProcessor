"""The definer reader of revision 0028 answers the bound project's collections only, and refuses unbound.

``op_collections_matching`` (``src/db/migrations/schema_0028/collection_words.py``) reads
``ix_entity_state_words`` past row-level security, as its owner, so the project clause in its body is the one
barrier between projects. Two projects hold the same words here, so a body that lost its clause would answer
the other project's keys too. A call outside project scope must raise, never fall back to every project.
``entity_state`` must keep the one direct policy the body reproduces.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from psycopg import sql


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'db'))
from _app_plan import APP_ROLE, as_app
from _research_seed import make_project

from src.db.migrations.schema_0028 import collection_words


if TYPE_CHECKING:
    from collections.abc import Iterator

    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

ROWS = 12
CALL = f"SELECT * FROM public.{collection_words.NAME}(websearch_to_tsquery('op_simple', 'shared'))"
OWNED = (
    'SELECT entity_key FROM entity_state WHERE project_id = %s '
    "AND kind IN ('event', 'trip', 'album', 'memory')"
)


def _seed(conn: Any, project: uuid.UUID) -> None:
    """``ROWS`` collections of each kind a search finds, and a person, all holding the word ``shared``."""
    conn.execute(
        'INSERT INTO entities (project_id, kind) SELECT %s, k FROM unnest(%s::text[]) AS k, '
        'generate_series(1, %s)',
        (project, ['event', 'trip', 'album', 'memory', 'person'], ROWS),
    )
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, note, state, revision, '
        'updated_at, name_key) SELECT entity_key, project_id, kind, '
        "CASE WHEN kind = 'person' THEN 'Shared ' || entity_key END, "
        "'shared note ' || entity_key, 'active', 1, now(), NULL "
        'FROM entities WHERE project_id = %s',
        (project,),
    )


@pytest.fixture(scope='module')
def world(pg: PgDatabase) -> Iterator[tuple[Any, uuid.UUID, uuid.UUID]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        tag = uuid.uuid4().hex[:6]
        alpha = make_project(conn, f'words-a-{tag}')
        beta = make_project(conn, f'words-b-{tag}')
        for project in (alpha, beta):
            _seed(conn, project)
        yield conn, alpha, beta


def _keys(conn: Any, statement: str, params: Any = None) -> set[int]:
    return {r[0] for r in conn.execute(statement, params).fetchall()}


def test_a_call_bound_to_one_project_answers_its_collections_and_never_the_others(
    world: Any,
) -> None:
    conn, alpha, beta = world
    for bound, other in ((alpha, beta), (beta, alpha)):
        expected = _keys(conn, OWNED, (bound,))
        foreign = _keys(conn, OWNED, (other,))
        assert len(expected) == 4 * ROWS
        with as_app(conn, bound) as app:
            got = _keys(app, CALL)
        assert got == expected
        assert not got & foreign


def test_a_call_with_no_project_bound_is_refused(world: Any) -> None:
    conn, *_ = world
    with conn.transaction(force_rollback=True):
        conn.execute(sql.SQL('SET LOCAL ROLE {}').format(sql.Identifier(APP_ROLE)))
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match='project_scope_required'):
            conn.execute(CALL)


def test_a_call_in_deployment_scope_is_refused(world: Any) -> None:
    conn, *_ = world
    with (
        pytest.raises(psycopg.errors.InsufficientPrivilege, match='project_scope_required'),
        as_app(conn, None) as app,
    ):
        app.execute(CALL)


def test_the_function_is_a_pinned_definer_the_public_cannot_call(world: Any) -> None:
    conn, *_ = world
    row = conn.execute(
        'SELECT p.prosecdef, p.proconfig, coalesce(p.proacl::text[], ARRAY[]::text[]), '
        'has_function_privilege(%s, p.oid, $$EXECUTE$$) FROM pg_proc p WHERE p.oid = %s::regprocedure',
        (APP_ROLE, f'public.{collection_words.SIGNATURE}'),
    ).fetchone()
    assert row is not None
    definer, config, acl, app_may = row
    assert definer
    assert 'search_path=pg_catalog, pg_temp' in config, config
    assert not [a for a in acl if a.startswith('=')], acl
    assert app_may


def test_entity_state_keeps_the_one_direct_policy_the_body_reproduces(world: Any) -> None:
    conn, *_ = world
    rows = conn.execute(
        'SELECT qual, permissive FROM pg_policies '
        'WHERE schemaname = $$public$$ AND tablename = $$entity_state$$'
    ).fetchall()
    assert len(rows) == 1, rows
    qual, permissive = rows[0]
    assert permissive == 'PERMISSIVE'
    assert 'op_scope_is_deployment()' in qual
    assert 'project_id = ( SELECT op_scope_project()' in ' '.join(qual.split()), qual
