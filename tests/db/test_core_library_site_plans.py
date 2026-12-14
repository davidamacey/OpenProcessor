"""Plan of the one statement of ``core_library`` that reads a table: whether a project holds a photo.

The probe is an ``EXISTS``: for a library that holds photos the planner may start a scan and stop at the first
match (the rows actually read are bounded), and for a project with none it has no match to stop at, so only the
project's index keeps it from reading the table.
"""

from __future__ import annotations

import uuid

import pytest
from _research_seed import make_project
from _site_plan import LIBRARY_SEED, captured, check, library

from src.db.repos import core_library


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']


async def test_the_probe_of_a_library_with_photos_stops_at_the_first_match(library) -> None:
    conn, project = library
    statements = await captured(lambda s: core_library.project_has_photos(s, project), project)
    check(conn, statements, project, count=1, bounded={'photos': 1_000})


async def test_the_probe_of_a_project_without_photos_uses_the_project_photo_index(library) -> None:
    conn, _ = library
    empty = make_project(conn, f'empty-{uuid.uuid4().hex[:8]}')
    statements = await captured(lambda s: core_library.project_has_photos(s, empty), empty)
    check(
        conn,
        statements,
        empty,
        never_scanned=('photos',),
        indexes=('ix_photos_added_xid',),
        count=1,
    )
