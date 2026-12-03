"""Which functions and operators row-level security lets serve as an index condition (pending the wave run).

A policy qual is a security barrier: PostgreSQL pushes a user qual below it, or lets it be an index
condition, only if every function and operator in it is ``LEAKPROOF`` (https://www.postgresql.org/docs/18/ddl-rowsecurity.html,
``LEAKPROOF`` in https://www.postgresql.org/docs/18/sql-createfunction.html). A row comparison keyset
``(a, b) > (:a, :b)`` is checked operator by operator, so it is an index condition exactly when every column's
type compares with leakproof operators. This reads ``pg_operator`` and ``pg_proc.proleakproof`` of the server
the suite runs on, and pins what ``src/db`` relies on (read on PostgreSQL 18):

* the ordering of ``bigint``, ``integer``, ``timestamp``, ``timestamptz``, ``date``, ``uuid``, ``real``,
  ``double precision``, ``boolean``, ``text`` and ``xid8`` is leakproof, so a keyset over them can be an index condition;
* the ordering of ``numeric`` is not;
* ``timestamp +/- interval`` and ``make_interval`` are not, so a qual that holds one over a column is a filter
  (``scripts/codegen/check_rls_leakproof.py`` fails on a new one).
"""

from __future__ import annotations

from typing import Any

import psycopg
import pytest


pytestmark = pytest.mark.db

COMPARISONS = ('<', '<=', '>', '>=', '=')
LEAKPROOF_TYPES = (
    'bigint',
    'integer',
    'timestamp',
    'timestamptz',
    'date',
    'uuid',
    'real',
    'double precision',
    'boolean',
    'text',
    'xid8',
)
"""Types a keyset may mix in one row comparison: every operator is leakproof."""
NOT_LEAKPROOF_TYPES = ('numeric',)
"""Types whose ordering operators are not: a keyset holding one is a filter over the ordered index."""
INTERVAL_FUNCTIONS = (
    'timestamp_mi_interval',
    'timestamp_pl_interval',
    'timestamptz_mi_interval',
    'timestamptz_pl_interval',
    'make_interval',
)
"""The functions behind ``col - interval``, ``col + interval`` and ``make_interval(..)``."""

_OPERATORS = (
    'SELECT o.oprname, p.proleakproof FROM pg_operator o JOIN pg_proc p ON p.oid = o.oprcode '
    'WHERE o.oprleft = %(t)s::regtype AND o.oprright = %(t)s::regtype AND o.oprname = ANY(%(ops)s)'
)


@pytest.fixture(scope='module')
def conn(pg: Any):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        yield c


def _leakproof(conn: Any, type_name: str) -> dict[str, bool]:
    rows = conn.execute(_OPERATORS, {'t': type_name, 'ops': list(COMPARISONS)}).fetchall()
    return dict(rows)


@pytest.mark.parametrize('type_name', LEAKPROOF_TYPES)
def test_the_comparisons_of_a_keyset_type_are_leakproof(conn: Any, type_name: str) -> None:
    found = _leakproof(conn, type_name)
    assert set(found) == set(COMPARISONS), f'{type_name}: operators found {sorted(found)}'
    assert all(found.values()), (
        f'{type_name}: not leakproof {sorted(k for k, v in found.items() if not v)}'
    )


@pytest.mark.parametrize('type_name', NOT_LEAKPROOF_TYPES)
def test_an_ordering_of_the_other_types_is_not_leakproof(conn: Any, type_name: str) -> None:
    found = _leakproof(conn, type_name)
    ordering = [found[op] for op in ('<', '<=', '>', '>=') if op in found]
    assert ordering, f'{type_name}: no ordering operator found'
    assert not all(ordering), (
        f'{type_name}: its ordering is leakproof; move it to the allowed types'
    )


def test_interval_arithmetic_is_not_leakproof(conn: Any) -> None:
    rows = conn.execute(
        'SELECT proname, bool_and(proleakproof) FROM pg_proc WHERE proname = ANY(%s) GROUP BY proname',
        (list(INTERVAL_FUNCTIONS),),
    ).fetchall()
    found = dict(rows)
    assert set(found) == set(INTERVAL_FUNCTIONS), f'functions found {sorted(found)}'
    assert not any(found.values()), f'leakproof: {sorted(k for k, v in found.items() if v)}'
