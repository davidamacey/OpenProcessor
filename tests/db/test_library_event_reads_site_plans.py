"""The event and trip reads of the library: a page, its total, member summaries, one event and its days.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour; no plan reads a large table in full.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, view

from src.db.repos import library_event_reads


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']
BIG = ('photos', 'photo_state', 'items', 'item_state')


def _events(conn, project, n=5):
    return [
        r[0]
        for r in conn.execute(
            'SELECT entity_key FROM event_details WHERE project_id = %s ORDER BY entity_key LIMIT %s',
            (project, n),
        )
    ]


async def test_an_event_page_reads_the_event_details_in_start_order(library) -> None:
    conn, project = library
    where, params = view(project)
    after = (dt.datetime(2030, 1, 1, tzinfo=dt.UTC), 10**9)
    st = await captured(
        lambda s: library_event_reads.event_page(
            s, project, where, params, kind='event', after=after, limit=50
        ),
        project,
    )
    check(
        conn,
        st,
        project,
        never_scanned=BIG,
        indexes=(
            'ix_event_details_range',
            'ix_membership_state_weight',
            'pk_entities',
            'pk_photo_state',
        ),
        count=1,
    )


async def test_the_event_total_is_a_capped_count(library) -> None:
    conn, project = library
    where, params = view(project)
    st = await captured(
        lambda s: library_event_reads.event_total(s, project, where, params, kind=None), project
    )
    check(conn, st, project, never_scanned=BIG, count=1)


async def test_member_summaries_read_the_members_of_the_named_entities_only(library) -> None:
    conn, project = library
    where, params = view(project)
    keys = _events(conn, project)
    st = await captured(
        lambda s: library_event_reads.member_summaries(s, keys, where, params), project
    )
    check(
        conn,
        st,
        project,
        never_scanned=BIG,
        indexes=(
            'pk_membership_state',
            'pk_photo_state',
        ),
        count=1,
    )


async def test_one_event_is_found_by_its_public_id(library) -> None:
    conn, project = library
    entity_id = conn.execute(
        'SELECT e.entity_id FROM entities e JOIN event_details d USING (entity_key) '
        'WHERE e.project_id = %s LIMIT 1',
        (project,),
    ).fetchone()[0]
    st = await captured(lambda s: library_event_reads.event_row(s, project, entity_id), project)
    check(
        conn,
        st,
        project,
        never_scanned=('entities', 'event_details'),
        indexes=(
            'pk_event_details',
            'uq_entities_entity_id',
        ),
        count=1,
    )


async def test_the_days_of_an_event_read_its_members(library) -> None:
    conn, project = library
    where, params = view(project)
    key = _events(conn, project, 1)[0]
    st = await captured(lambda s: library_event_reads.day_counts(s, key, where, params), project)
    check(
        conn,
        st,
        project,
        never_scanned=BIG,
        indexes=(
            'pk_membership_state',
            'pk_photo_state',
        ),
        count=1,
    )
