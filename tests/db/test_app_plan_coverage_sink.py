"""The coverage sink of ``app_explain`` names what a plan test explained (pending the wave run: PostgreSQL 18)."""

from __future__ import annotations

from typing import Any

import _app_plan
import psycopg
import pytest
from _app_plan import app_explain


pytestmark = pytest.mark.db


def test_an_explained_statement_is_covered_and_one_only_executed_is_not(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, str]] = []
    monkeypatch.setattr(_app_plan, 'COVERAGE_SINK', seen)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        app_explain(conn, 'EXPLAIN SELECT 1 AS explained')
        conn.execute('SELECT 2 AS executed_only').fetchall()
    assert [r['text'] for r in seen] == ['SELECT 1 AS explained']
    assert 'test_an_explained_statement_is_covered' in seen[0]['node']
