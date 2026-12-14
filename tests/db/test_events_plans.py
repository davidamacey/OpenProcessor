"""The event stream: inserting rows, the cursor probe and the slug lookup.

Each statement is captured from the function that sends it and explained as the application role against the
library of 100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import pytest
from _site_plan import LIBRARY_SEED, app_engine, captured, captured_sync, check, library

from src.db.repos import events


pytestmark = [pytest.mark.db]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'app_engine', 'library']


def test_an_event_is_one_insert_returning_its_id(library, app_engine) -> None:
    conn, project = library
    st = captured_sync(
        app_engine, lambda s: events.insert_event(s, project, 'plan.event', {'n': 1}), project
    )
    check(
        conn,
        [x for x in st if x.text.lstrip().startswith('INSERT')],
        project,
        never_scanned=('events',),
        count=1,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_batch_of_events_is_one_insert(library) -> None:
    conn, project = library
    batch = [('plan.event', {'n': n}) for n in range(50)]
    st = await captured(lambda s: events.insert_events_async(s, project, batch), project)
    check(
        conn,
        [x for x in st if x.text.lstrip().startswith('INSERT')],
        project,
        never_scanned=('events',),
        count=1,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_cursor_probe_reads_no_table(library) -> None:
    conn, project = library
    st = await captured(lambda s: events.cursor_from_future(s, 1), project)
    check(conn, st, project, count=1)


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_slug_is_turned_into_its_project_by_the_unique_slug(library) -> None:
    conn, project = library
    st = await captured(lambda s: events.project_id_for_slug(s, 'nothing'), project)
    check(conn, st, project, never_scanned=('projects',), count=1)
