"""The relations a set of events touches (a definer function over the edge index).

The statement runs as the application role; the body of ``op_relations_touching`` is planned too
(``app_plan_with_bodies``), and neither may read ``entity_relations`` in full.
"""

from __future__ import annotations

import re

import pytest
from _app_plan import app_plan_with_bodies
from _site_plans import LIBRARY_SEED, library, some

from src.db.repos import graph_relations


pytestmark = [pytest.mark.db]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']


def test_the_touched_relations_are_read_through_the_edge_index(library) -> None:
    conn, project = library
    events = some(conn, project, 'entity_key', 'event_details', 20)
    statement = re.sub(r'(?<!:):([a-z_][a-z_0-9]*)', r'%(\1)s', str(graph_relations.TOUCHED_SQL))
    plan = app_plan_with_bodies(
        conn, statement, {'relation': 'present_at', 'events': events}, project=project
    )
    assert 'Seq Scan on entity_relations' not in plan, plan
    assert 'Parallel Seq Scan on entity_relations' not in plan, plan
