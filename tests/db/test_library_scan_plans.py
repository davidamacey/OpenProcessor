"""Plans of the statements the source scan runs (pending the wave run: needs PostgreSQL 18 and a
library of about 100,000 photos).

Each statement is captured from the code that runs it (the SQL the product sends, not a copy), then
planned as the application role under row-level security with the planner at its defaults. The stored keys of a root are read by
keyset on ``photo_key`` through ``ix_photos_project_photo`` with the key prefix as a filter and then by
primary key; the repoint finds a photo by ``uq_photos_sha256`` and writes it by primary key; no plan
holds a sequential scan of ``photos``.
"""

from __future__ import annotations

import uuid

import _library_seed as seed
import pytest
from _site_plan import capturing, check_captured, connect, undone_session
from fixtures.seed_cache import seed_handle

from src.db.repos import library_files, photos


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]


PG_SEED = seed.LIBRARY_SEED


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


async def test_every_statement_names_its_index_and_never_scans_photos(library) -> None:
    conn, project, keys = library

    def sha(i: int) -> bytes:
        return bytes([i]) * 32

    with capturing() as capture:
        async with undone_session(project) as session:
            capture.step('stored keys of a root, by keyset', 'ix_photos_project_photo')
            await library_files.photos_after(
                session, project, keys[10], key_prefix='k/1', limit=500
            )
            capture.step('stored photos, by primary key', 'pk_photos')
            await photos.load_photos(session, project, keys)
            capture.step('a photo by its content', 'uq_photos_sha256')
            await photos.photos_by_sha256(session, project, [sha(i) for i in range(1, 200)])
            capture.step('the repoint', 'pk_photos|ix_photos_storage_key')
            await photos.repoint_photos(
                session,
                project,
                [
                    photos.Repoint(k, f'source/k/none{k}', f'source/k/new{k}', '/x/none', '/x/new')
                    for k in keys
                ],
            )
            capture.step('the keys a repoint left', 'ix_photos_storage_key')
            await photos.keys_still_held(session, project, [f'source/k/none{k}' for k in keys])
            capture.step('a state change', 'pk_photos')
            await photos.set_source_state(session, project, keys, 'present')
    check_captured(conn, capture, project=project, large={'photos'})
