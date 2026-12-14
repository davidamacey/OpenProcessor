"""The tombstones of erased originals.

Each statement is captured from the function that sends it (``_site_plans.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import uuid

import pytest
from _research_seed import make_project
from _site_plans import LIBRARY_SEED, captured, check, library

from src.db.repos import erased_originals


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


def _shas(n):
    return [bytes([i]) * 32 for i in range(1, n + 1)]


async def test_the_tombstone_calls_are_primary_key_statements(library) -> None:
    conn, project = library
    shas = _shas(30)
    ts = [erased_originals.Tombstone(sha, 100 + i) for i, sha in enumerate(shas)]
    for _name, call in (
        ('record', lambda s: erased_originals.record(s, project, ts)),
        ('tombstoned', lambda s: erased_originals.tombstoned(s, project, shas)),
        ('clear', lambda s: erased_originals.clear(s, project, shas)),
    ):
        st = await captured(call, project)
        check(conn, st, project, never_scanned=('erased_originals',), count=1)


async def test_the_sizes_of_a_few_tombstones_are_read_by_the_project_prefix_of_the_key(
    library,
) -> None:
    """A project holds a few tombstones (the neighbour here holds many): the read is the project's rows of the
    primary key."""
    conn, _ = library
    few = make_project(conn, f'few-{uuid.uuid4().hex[:8]}')
    conn.execute(
        'INSERT INTO erased_originals (project_id, content_sha256, size_bytes) '
        'SELECT %s, sha256(g::text::bytea), g FROM generate_series(1, 20) g',
        (few,),
    )
    st = await captured(lambda s: erased_originals.tombstoned_sizes(s, few), few)
    check(conn, st, few, never_scanned=('erased_originals',), count=1)
