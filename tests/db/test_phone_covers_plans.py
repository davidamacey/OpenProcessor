"""Plan of the one statement the phone's cover read adds, as the application role (pending the wave run: needs
PostgreSQL 18).

``POST {L}/phone/photos/redaction`` reads the photos of up to ``MAX_COVER_IDS`` wire ids with
``photo_keys_by_image_id``, then the phone's view of their keys, then the boxes of the ones in view. The view and the
box reads are the feed's and the page's own statements, planned in ``test_phone_plans.py`` and
``test_redact_box_plans.py`` at the same call size; the statement of the ids is new here. It is the statement of the
code (``photos.photo_keys_by_image_id_statement``), explained for a full call at ``ROWS`` photos beside a neighbour
library of as many, and must name the unique index of the wire id and read a few rows per id.
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import app_explain, rows_read
from _item_read_support import new_project, seed_photos
from sqlalchemy.dialects import postgresql

from src.db.repos.photos import photo_keys_by_image_id_statement
from src.schemas.curation.phone_covers import MAX_COVER_IDS


if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.db

ROWS = 20_000
SMALL = 40 * MAX_COVER_IDS
"""Rows the photos table may be read for one call: a few per id."""


@pytest.fixture(scope='module')
def seeded(pg: Any) -> Iterator[tuple[psycopg.Connection[Any], uuid.UUID, list[uuid.UUID]]]:
    from _plan_seed import analyse

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project, other = new_project(conn), new_project(conn)
        seed_photos(conn, [project, other], ROWS)
        conn.execute(
            'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
            'SELECT photo_key, project_id, 1, now() FROM photos'
        )
        analyse(conn, 'photos', 'photo_state')
        ids = [
            r[0]
            for r in conn.execute(
                'SELECT image_id FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
                (project, MAX_COVER_IDS),
            )
        ]
        yield conn, project, ids


def test_the_photos_of_a_full_call_are_read_by_the_unique_wire_id_index(seeded: Any) -> None:
    conn, project, ids = seeded
    compiled = photo_keys_by_image_id_statement(project, sorted(ids)).compile(
        dialect=postgresql.dialect()
    )
    rows = app_explain(
        conn,
        'EXPLAIN (ANALYZE, FORMAT JSON) ' + compiled.string,
        compiled.params,
        project=project,
    ).fetchall()
    explained = rows[0][0]
    plan = (explained if isinstance(explained, list) else json.loads(explained))[0]['Plan']
    assert 'uq_photos_image_id' in str(plan), plan
    assert rows_read(plan, 'photos') <= SMALL, plan
