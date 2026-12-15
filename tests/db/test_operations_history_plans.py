"""Plans of the History panel's statements (pending the wave run: needs PostgreSQL 18).

The project holds 6,000 operations (the retention cap) of several kinds, a third of them with claims written
by one person, beside a neighbour of the same size. Each statement is the one the repository builds, compiled
with its values written out and explained as the application role under row security: the list and its count
must read ``ix_label_operations_recent`` or ``ix_label_operations_project_kind`` and the photos of one
operation ``uq_claims_op_subject``; none may scan a large table in sequence. If a plan shows a sequential scan
the lane stops and reports (no lane owns a migration for a new index).
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest
from _library9_frame import planner_frame, seed_planner, seeded_registry
from _site_plan import explain
from fixtures.seed_cache import Seed
from sqlalchemy.dialects import postgresql

from src.db.repos.library_operations import count_statement, page_statement, photo_keys_statement


pytestmark = pytest.mark.db

SEEDED, seeded = seeded_registry()

OPERATIONS = 6_000
KINDS = ('annotate', 'trash', 'keyword_edit', 'album_add', 'stack_edit', 'capture_edit')
PHOTOS_PER_OPERATION = 40
PERSON = 7


def _op(base: int) -> str:
    return f"md5('op-{base}-' || g)::uuid"


@seeded('label_operations')
def _operations(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO label_operations (id, project_id, kind, status, params, created_by, created_at) '
        f"SELECT {_op(base)}, %(p)s, (%(kinds)s::text[])[1 + g %% %(k)s], 'written', "
        "'{\"n_photos\": 40}'::jsonb, 'human:library', now() - g * interval '1 minute' "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'kinds': list(KINDS), 'k': len(KINDS), 'n': OPERATIONS},
    )


@seeded('claims')
def _claims(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, actor_user_key, op_id, kind, subject_kind, '
        'photo_key) '
        f"SELECT %(p)s, 'human', 'api', CASE WHEN g %% 3 = 0 THEN %(person)s END, {_op(base)}, "
        "'favourite_set', 'media', %(base)s * 10 + g * 1000 + s "
        'FROM generate_series(1, %(n)s) g, generate_series(1, %(per)s) s',
        {
            'p': project,
            'person': PERSON,
            'base': base,
            'n': OPERATIONS,
            'per': PHOTOS_PER_OPERATION,
        },
    )


@seeded('photo_state')
def _photo_state(conn: Any, project: uuid.UUID, base: int) -> None:
    """The state row of every photo the claims name: the detail joins each to it by the primary key. The
    keys are ``base * 10 + g * 1000 + s``: the project's run to 6,000,040, so the neighbour's start at
    10,000,000, past them (``photo_state`` is keyed by the photo alone)."""
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        "SELECT %(base)s * 10 + g * 1000 + s, %(p)s, TIMESTAMP '2015-01-01' + g * interval '1 minute', 1, now() "
        'FROM generate_series(1, %(n)s) g, generate_series(1, %(per)s) s',
        {'p': project, 'base': base, 'n': OPERATIONS, 'per': PHOTOS_PER_OPERATION},
    )


def _sql(statement: Any) -> str:
    return str(
        statement.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    ).replace('%', '%%')


def _check(plan: str, *indexes: str) -> None:
    assert any(i in plan for i in indexes), f'none of {indexes} is used:\n{plan}'
    for table in ('label_operations', 'claims'):
        assert f'Seq Scan on {table}' not in plan, plan
        assert f'Parallel Seq Scan on {table}' not in plan, plan


def test_the_first_page_of_every_kind_walks_the_recent_index(planner) -> None:
    conn, params = planner
    plan = explain(conn, _sql(page_statement(params['p'], None, 101)), {}, project=params['p'])
    _check(plan, 'ix_label_operations_recent')


def test_a_later_page_of_chosen_kinds_walks_the_recent_index(planner) -> None:
    conn, params = planner
    after = (dt.datetime.now(dt.UTC) - dt.timedelta(minutes=900), uuid.uuid4())
    statement = page_statement(params['p'], after, 101, kinds=['trash', 'annotate'])
    plan = explain(conn, _sql(statement), {}, project=params['p'])
    _check(plan, 'ix_label_operations_recent', 'ix_label_operations_project_kind')


def test_the_count_by_kind_reads_the_kind_index(planner) -> None:
    conn, params = planner
    plan = explain(
        conn, _sql(count_statement(params['p'], kinds=['trash'])), {}, project=params['p']
    )
    _check(plan, 'ix_label_operations_project_kind')


def test_my_operations_find_their_claims_by_operation(planner) -> None:
    conn, params = planner
    plan = explain(
        conn, _sql(page_statement(params['p'], None, 101, user_key=PERSON)), {}, project=params['p']
    )
    _check(plan, 'ix_label_operations_recent')
    assert 'uq_claims_op_subject' in plan, plan


def test_the_photos_of_one_operation_read_the_operation_claims(planner) -> None:
    from src.db.queries.library_filter import LibraryScope
    from src.domain.library_filter import LibraryFilterSpec
    from src.services.library import query

    conn, params = planner
    found = conn.execute("SELECT md5('op-0-1')::uuid").fetchone()
    assert found is not None
    # the statement the detail runs: the list rules of ``query.build`` (the project and the locked folder) are its
    # conjuncts over ``photo_state s``
    view = query.build(
        LibraryScope(project_id=params['p'], location_policy='store'),
        query.ListSpec(LibraryFilterSpec(visibility='unlocked')),
    )
    compiled = photo_keys_statement(found[0], 0, 51, view.where).compile(
        dialect=postgresql.dialect()
    )
    plan = explain(conn, str(compiled), {**compiled.params, **view.params}, project=params['p'])
    _check(plan, 'uq_claims_op_subject')
    # each claim's photo is one keyed probe of its state row: the primary key, or ``ix_photo_state_added`` (project,
    # photo key), which the list rules' project conjunct lets the planner take with both columns as the condition
    assert 'pk_photo_state' in plan or 'ix_photo_state_added' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan


def _seed(conn: Any) -> dict[str, str]:
    return seed_planner(conn, SEEDED)


PG_MODULE_OWN_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg_module_own: Any) -> Any:
    yield from planner_frame(pg_module_own, PG_MODULE_OWN_SEED)
