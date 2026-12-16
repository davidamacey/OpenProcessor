"""The library of lane L-A3's plan tests: G0a's shared library seed plus what the query builder reads.

On top of ``_library_seed.seed_library`` (100,000 photos beside a neighbour's 200,000 and its own
library rows): about 3 percent of the photos lose their date (the ``undated`` bucket), the month
summary ``sum_timeline`` holds the counts of the rows (one visibility rule,
``src.domain.library_visibility``), and the tables are analysed. :func:`events_and_sharpness` adds, for the
tests that read them, :data:`EVENTS` events holding the photos (:data:`EVENT_ID` is one) and a sharpness
reading for every photo (one in :data:`BLURRY_EVERY` is below :data:`BLUR_MAX`).
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any

import _library_seed as seed
from _plan_seed import analyse
from _storage_seed import analyser
from fixtures.seed_cache import Seed

from src.domain.library_visibility import VISIBILITY_SQL


UNDATED_EVERY = 29
EVENTS = 200
EVENT_ID = uuid.UUID('00000000-0000-4000-8000-0000000000e1')
"""The event the plan tests list: photo ``n`` is in event ``n % EVENTS + 1``, so it holds a 200th of the library."""
BLURRY_EVERY = 10
BLUR_MAX = 100.0
CLOSED_EVERY = 10
SMILING_EVERY = 7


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


def events_and_sharpness(conn: Any, project: uuid.UUID) -> None:
    """:data:`EVENTS` events with every photo in one, and a sharpness reading for every photo."""
    conn.execute(
        "INSERT INTO entities (project_id, kind, entity_id) SELECT %s, 'event', "
        'CASE WHEN g = 1 THEN %s::uuid ELSE gen_random_uuid() END FROM generate_series(1, %s) AS g ORDER BY g',
        (project, EVENT_ID, EVENTS),
    )
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, member_count, '
        "revision, updated_at) SELECT entity_key, project_id, kind, 'event-' || entity_key, "
        "'event-' || entity_key, 'active', 0, 1, now() FROM entities "
        "WHERE project_id = %s AND kind = 'event' ORDER BY entity_key",
        (project,),
    )
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        "SELECT (k.keys)[1 + p.photo_key %% %s], p.project_id, 'photo', p.photo_key, 'human' "
        'FROM photo_state p CROSS JOIN (SELECT array_agg(entity_key ORDER BY entity_key) AS keys '
        "FROM entities WHERE project_id = %s AND kind = 'event') k WHERE p.project_id = %s "
        'ORDER BY p.photo_key',
        (EVENTS, project, project),
    )
    conn.execute(
        'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness) SELECT photo_key, '
        'project_id, %s, CASE WHEN photo_key %% %s = 0 THEN %s / 2 ELSE %s * 2 END '
        'FROM photo_state WHERE project_id = %s ORDER BY photo_key',
        (analyser(conn), BLURRY_EVERY, BLUR_MAX, BLUR_MAX, project),
    )
    analyse(conn, 'entities', 'entity_state', 'membership_state', 'photo_signals')


def face_traits(conn: Any, project: uuid.UUID) -> None:
    """An expressions row for every photo: two main faces judged on every photo, one in :data:`CLOSED_EVERY` with a
    closed face, one in :data:`SMILING_EVERY` with a smiling one (the partial indexes of the three filters)."""
    conn.execute(
        'INSERT INTO photo_face_traits (photo_key, project_id, analyser_id, judged_faces, closed_faces, '
        'smiling_faces) SELECT photo_key, project_id, %s, 2, (photo_key %% %s = 0)::int, '
        '(photo_key %% %s = 0)::int FROM photo_state WHERE project_id = %s ORDER BY photo_key',
        (analyser(conn, 'face_expressions'), CLOSED_EVERY, SMILING_EVERY, project),
    )
    analyse(conn, 'photo_face_traits')


def seed_library_query(conn: Any) -> uuid.UUID:
    """The library under test (its id), with its neighbour beside it."""
    project = seed.seed_library(conn)
    undated_and_summary(conn, project)
    return project


def library_query_recipe(conn: Any, handle: Mapping[str, Any]) -> dict[str, str]:
    """The recipe body of :data:`LIBRARY_QUERY_SEED`: what follows the library of its parent seed."""
    undated_and_summary(conn, uuid.UUID(handle['project']))
    return {'project': handle['project']}


LIBRARY_QUERY_SEED = Seed(library_query_recipe, on=seed.LIBRARY_SEED)
"""The library world the query builder reads, on :data:`_library_seed.LIBRARY_SEED`: the modules that read
it set ``PG_SEED = LIBRARY_QUERY_SEED`` and share one stored database, and the modules that add rows of
their own declare ``Seed(_extras, on=LIBRARY_QUERY_SEED)``."""


__all__ = [
    'BLUR_MAX',
    'CLOSED_EVERY',
    'EVENT_ID',
    'LIBRARY_QUERY_SEED',
    'SMILING_EVERY',
    'UNDATED_EVERY',
    'events_and_sharpness',
    'face_traits',
    'seed_library_query',
    'undated_and_summary',
]
