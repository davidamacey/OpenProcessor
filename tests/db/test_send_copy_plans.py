"""Plans of the reads a send to a project adds at its copy (pending the wave run: needs PostgreSQL 18 and a
library of about 100,000 photos).

Each statement is captured from the repository function that runs it, then planned as the application role
under row-level security: it must name the index of the photo keys and scan no large table. The tables are
those of ``_library_seed.seed_library``.
"""

from __future__ import annotations

import uuid

import _library_seed as seed
import pytest
from _site_plan import capturing, check_captured, connect, undone_session
from fixtures.seed_cache import seed_handle

from src.db.repos import library_trash, photo_locks, photo_provenance


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = seed.LIBRARY_SEED


@pytest.fixture(scope='module')
def library(pg):
    project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
    with connect(pg) as conn:
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 3',
                (project,),
            )
        ]
        yield conn, project, keys


async def test_the_copy_holds_its_source_photos_by_key(library) -> None:
    conn, project, keys = library
    with capturing() as recorder:
        async with undone_session(project) as session:
            recorder.step('hold the photos', ('pk_photos', 'ix_photos_project_photo'))
            await photo_locks.hold_photos(session, keys)
    check_captured(conn, recorder, project=project, large={'photos'})


async def test_the_send_reads_which_photos_are_hidden_by_key(library) -> None:
    conn, project, keys = library
    with capturing() as recorder:
        async with undone_session(project) as session:
            recorder.step('hidden photos', ('pk_photo_state', 'ix_photo_state_added'))
            await library_trash.hidden_of(session, project, keys)
    check_captured(conn, recorder, project=project, large={'photos', 'photo_state'})


async def test_a_send_picks_the_photos_to_withdraw_by_their_keys(library) -> None:
    conn, project, keys = library
    with capturing() as recorder:
        async with undone_session(project) as session:
            recorder.step('photos of one origin', ('pk_photos', 'ix_photos_project_photo'))
            await photo_provenance.photos_only_of_origins(session, project, keys, 'run', [project])
    with conn.transaction(force_rollback=True):
        # the run of a send that brought one photo in ten: its tag names many more photos than a page holds
        conn.execute(
            "UPDATE photos SET ingest_run_tag = 'run' WHERE project_id = %s AND photo_key %% 10 = 0",
            (project,),
        )
        conn.execute('ANALYZE photos')
        check_captured(conn, recorder, project=project, large={'photos', 'photo_provenance'})
