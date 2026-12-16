"""Plans of the statements the media pass runs to tell a file it has stored from a new one (pending the
wave run: needs PostgreSQL 18 and a library of about 100,000 photos).

A listing of a source folder is checked against the database in pages of 500 files (``LISTING_PAGE``), so
a pass over a library costs one set of these reads per page and never reads a file's content for a file
the database holds. Each statement is captured from the code that runs it, then planned as the application
role under row-level security with the planner at its defaults: the videos by ``uq_library_videos_content_key``, the orphans by
``uq_orphan_files_storage_key``, the photos of the members by ``ix_photos_storage_key`` and their member
rows by the primary key of ``photo_files`` (``photo_key`` leads). No plan holds a sequential scan of a
large table.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import _library_seed as seed
import pytest
from _site_plan import capturing, check_captured, connect, undone_session
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import library_files, library_videos


if TYPE_CHECKING:
    import psycopg


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'photos', 'photo_files', 'orphan_files', 'library_videos'}
ORPHANS = 20_000


def _extras(conn: psycopg.Connection, handle: dict[str, str]) -> dict[str, str]:
    project = uuid.UUID(handle['project'])
    conn.execute(
        'INSERT INTO orphan_files (project_id, role, storage_key, size_bytes) '
        "SELECT %s, 'recipe', 'orphan/' || n || '.AAE', 10 FROM generate_series(1, %s) n",
        (project, ORPHANS),
    )
    conn.execute('VACUUM ANALYZE orphan_files')
    return handle


PG_SEED = Seed(_extras, on=seed.LIBRARY_SEED)


@pytest.fixture(scope='module')
def library(pg):
    project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
    with connect(pg) as conn:
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 500',
                (project,),
            )
        ]
        yield conn, project, keys


async def test_every_statement_of_a_page_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project, keys = library
    page = [f'side/{n}' for n in range(1, 501)]
    with capturing() as capture:
        async with undone_session(project) as session:
            capture.step('videos of a page', 'uq_library_videos_content_key')
            await library_videos.known_videos(session, project, page)
            capture.step('orphans of a page', 'uq_orphan_files_storage_key')
            await library_files.orphan_sizes(session, project, page)
            capture.step('members of the photos of a page', 'pk_photo_files')
            await library_files.member_sizes(session, keys, page)
    check_captured(conn, capture, project=project, large=LARGE)
