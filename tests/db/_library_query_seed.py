"""The library of lane L-A3's plan tests: G0a's shared library seed plus what the query builder reads.

On top of ``_library_seed.seed_library`` (100,000 photos beside a neighbour's 200,000 and its own
library rows): about 3 percent of the photos lose their date (the ``undated`` bucket), the month
summary ``sum_timeline`` holds the counts of the rows (one visibility rule,
``src.domain.library_visibility``), and the tables are analysed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import _library_seed as seed
from _plan_seed import analyse

from src.domain.library_visibility import VISIBILITY_SQL


if TYPE_CHECKING:
    import uuid

UNDATED_EVERY = 29


def undated_and_summary(conn: Any, project: uuid.UUID) -> None:
    """Clear the date of one photo in :data:`UNDATED_EVERY` and write the month summary of the rows."""
    conn.execute(
        'UPDATE photo_state SET taken_local = NULL WHERE project_id = %s AND photo_key %% %s = 0',
        (project, UNDATED_EVERY),
    )
    conn.execute('DELETE FROM sum_timeline WHERE project_id = %s', (project,))
    conn.execute(
        'INSERT INTO sum_timeline (project_id, bucket, vis, n) SELECT project_id, '
        "COALESCE(date_trunc('month', taken_local)::date, DATE '0001-01-01'), "
        f'{VISIBILITY_SQL}, count(*) FROM photo_state WHERE project_id = %s GROUP BY 1, 2, 3',
        (project,),
    )
    analyse(conn, 'photo_state', 'sum_timeline')


def seed_library_query(conn: Any) -> uuid.UUID:
    """The library under test (its id), with its neighbour beside it."""
    project = seed.seed_library(conn)
    undated_and_summary(conn, project)
    return project


__all__ = ['UNDATED_EVERY', 'seed_library_query', 'undated_and_summary']
