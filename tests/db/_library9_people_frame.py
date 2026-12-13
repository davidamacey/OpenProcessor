"""The people plan frame of ``test_library9_plans.py``: what the grouping job and the owner leave on the
people of ``seed_people``'s library, and the settled ``entity_state`` the people list reads."""

from __future__ import annotations

import uuid
from typing import Any


NAMED_EVERY = 3
"""One person in three carries a name (the people a library's owner has named); the rest are groups of faces
no one has looked at."""


def count_and_name_people(conn: Any) -> None:
    """What the grouping job and the owner leave on a person: ``member_count`` (the faces it holds, which the
    people list filters on) and a name on one person in :data:`NAMED_EVERY`. The seed leaves both empty, so
    no person would be listed and the planner would be told so by the statistics."""
    conn.execute(
        'UPDATE entity_state e SET member_count = c.n FROM (SELECT person_entity_key, count(*) AS n '
        'FROM face_state WHERE person_entity_key IS NOT NULL GROUP BY 1) c '
        "WHERE e.entity_key = c.person_entity_key AND e.kind = 'person'"
    )
    conn.execute(
        "UPDATE entity_state SET name = 'Person ' || entity_key, name_key = 'person ' || entity_key "
        "WHERE kind = 'person' AND entity_key %% %s = 0",
        (NAMED_EVERY,),
    )


NEIGHBOUR_ENTITY_ROWS = 200_000
"""Rows of the neighbour's in ``entity_state``: a library is a small part of the table, as it is in a deployment."""


def settle_entity_state(conn: Any, project: uuid.UUID) -> None:
    """Make ``entity_state`` the table a deployment reads: the library's 2,000 people are about one row in a
    hundred of it, stored in the people list's order, and the statistics describe that.

    The seed's two updates rewrite every person's row, so the library's rows end up scattered through a table
    of 6,000 rows, where a sequential scan costs about what the index does and the plan the test asserts
    depends on the statistics of the run (it flipped under ``-n 3``). The neighbour's padding makes the index
    the cheaper plan by cost, ``CLUSTER`` puts the rows in index order, and ``VACUUM ANALYZE`` writes the
    statistics and the visibility map the planner reads."""
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, state, revision, updated_at) '
        "SELECT 1000000000 + g, n.project_id, 'person', 'active', 1, now() "
        'FROM generate_series(1, %s) g CROSS JOIN '
        '(SELECT DISTINCT project_id FROM entity_state WHERE project_id <> %s LIMIT 1) n',
        (NEIGHBOUR_ENTITY_ROWS, project),
    )
    conn.execute('RESET session_replication_role')
    conn.execute('CLUSTER entity_state USING ix_entity_state_list')
    conn.execute('VACUUM ANALYZE entity_state')
