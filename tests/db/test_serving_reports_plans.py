"""Plan of the one statement of ``serving_reports`` (pending the wave run: needs PostgreSQL 18).

``serving_reports`` holds one row per server, model and version, a few dozen at most; the read of the
capability document names the table and reads it whole, as the application role."""

from __future__ import annotations

from typing import Any

import psycopg
import pytest
from _site_plan import Statement, compiled, plan_nodes

from src.db.repos.serving_reports import MODEL_STATES


pytestmark = pytest.mark.db


def test_the_model_states_read_is_one_small_table_scan(pg: Any) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        plan = plan_nodes(conn, Statement(*compiled(MODEL_STATES)), None)[0]
    assert 'serving_reports' in str(plan)
    assert plan['Node Type'] in {'Aggregate', 'HashAggregate', 'Unique', 'Seq Scan', 'Sort'}
