"""Plans of the statements the camera clocks run (plan 17 section 8, card CQ12; pending the wave run: needs PostgreSQL 18
and the library of ``_library_seed.seed_library``: 100,000 photos beside a neighbour's 40,000, a camera serial on 20 percent
and a model on 90).

Each statement is captured from the repository function that runs it (the SQL the product sends, not a copy), then
planned as the application role under row-level security (``_site_plan``). The cameras list is a loose scan of
``ix_photo_capture_camera_digest`` and the count of a body an index-only read of it, so no plan reads the photos of the
library or holds a sequential scan of a large table.
"""

from __future__ import annotations

import json

import _library_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _site_plan import capturing, check_captured, undone_session

from src.db.repos import camera_clocks as repo
from src.domain import camera_clock as clock


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'photo_capture', 'photo_state', 'photos'}
DIGEST = 'ix_photo_capture_camera_digest'
CAPPED = 200
"""A page of the cameras list: the plan test reads this many bodies."""


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library(conn)
        row = conn.execute(
            f'SELECT {clock.DIGEST_SQL}, p.image_id FROM photo_capture c JOIN photos p ON p.photo_key = c.photo_key '
            f'WHERE c.project_id = %s AND ({clock.PRESENT_SQL}) ORDER BY c.photo_key LIMIT 1',
            (project,),
        ).fetchone()
        assert row
        yield conn, project, row[0], row[1]


async def test_every_read_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project, digest, image_id = library
    key = clock.camera_key_of('SN0', 'Make0', 'Model0') or ''
    reads = [
        ('cameras list', DIGEST, lambda s: repo.bodies_after(s, project, '', CAPPED)),
        (
            'cameras list, next page',
            DIGEST,
            lambda s: repo.bodies_after(s, project, digest, CAPPED),
        ),
        ('body by digest', DIGEST, lambda s: repo.body_of(s, project, digest)),
        ('count of a body', DIGEST, lambda s: repo.photo_count(s, project, digest)),
        ('photos with their own time', DIGEST, lambda s: repo.own_time_count(s, project, digest)),
        ('chunk of a body', DIGEST, lambda s: repo.photo_keys_after(s, project, digest, 0, 500)),
        ('photo of a pair', 'uq_photos_image_id', lambda s: repo.photo_times(s, project, image_id)),
        ('clocks of the library', None, lambda s: repo.clocks_of_library(s, project)),
        ('clocks of bodies', None, lambda s: repo.clocks_for_keys(s, project, [key])),
        ('times of a chunk', 'pk_photo_state', lambda s: repo.taken_of(s, [1, 2, 3])),
    ]
    with capturing() as capture:
        async with undone_session(project) as session:
            for name, index, call in reads:
                await capture.read(name, index, call(session))
            # the lock and the writes are no read of the list: they send statements under no step, so none is planned
            await repo.lock_clocks(session, project)
            await repo.replace_segments(
                session, project, key, [clock.Segment(None, None, 60)], created_by='plan'
            )
            await repo.replace_segments(session, project, key, [], created_by='plan')
    check_captured(conn, capture, project=project, large=LARGE)


async def test_the_cameras_list_is_a_loose_scan_that_reads_a_few_buffers(library) -> None:
    """One probe per body: the buffers hit stay far below those of reading the library's 100,000 capture rows."""
    from _app_plan import buffers_touched

    conn, project, _digest, _image = library
    with capturing() as capture:
        capture.step('cameras list', None)
        async with undone_session(project) as session:
            await repo.bodies_after(session, project, '', CAPPED)
    [statement] = [
        s for s in capture.statements if s.text.lstrip().upper().startswith('WITH RECURSIVE')
    ]
    explained = app_explain(
        conn, 'EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) ' + statement.text, statement.params
    ).fetchone()[0]
    explained = explained if isinstance(explained, list) else json.loads(explained)
    touched = buffers_touched(explained[0]['Plan'])
    whole = conn.execute(
        'SELECT relpages FROM pg_class WHERE relname = %s', ('photo_capture',)
    ).fetchone()[0]
    assert touched < whole // 4, (touched, whole)
