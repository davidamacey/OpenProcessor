"""The dedup groups an edited copy joins.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills; no plan reads a large table in
full.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import library_edited_copies


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


def _run(conn, project):
    return conn.execute(
        'SELECT g.run_id, g.id FROM near_dup_groups g JOIN near_dup_runs r ON r.id = g.run_id '
        'WHERE r.project_id = %s ORDER BY g.id LIMIT 1',
        (project,),
    ).fetchone()


async def test_the_memberships_of_named_photos_are_read_by_run_and_member(library) -> None:
    conn, project = library
    run, _group = _run(conn, project)
    keys = some(conn, project, 'photo_key', 'photos', 50)
    st = await captured(lambda s: library_edited_copies.memberships(s, run, keys), project)
    check(
        conn,
        st,
        project,
        never_scanned=('near_dup_members', 'near_dup_groups'),
        indexes=('pk_near_dup_groups', 'pk_near_dup_members'),
        count=1,
    )


async def test_joining_a_group_writes_one_member_and_updates_the_group_by_key(library) -> None:
    conn, project = library
    run, group = _run(conn, project)
    key = conn.execute(
        'SELECT max(photo_key) FROM photos WHERE project_id = %s', (project,)
    ).fetchone()[0]
    st = await captured(
        lambda s: library_edited_copies.join_group(
            s, run, group, key, cosine_to_rep=0.9, pair_cosine=0.9, reset_top=True
        ),
        project,
    )
    check(
        conn,
        st[1:],
        project,
        never_scanned=('near_dup_groups',),
        indexes=('uq_near_dup_groups_id_project_id',),
        count=1,
    )
