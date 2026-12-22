"""The calendar accounts, calendars and entries.

Each statement is captured from the function that sends it (``_site_plan.captured``: the SQL the product
sends, not a copy) and explained as the application role (``_app_plan.app_explain``) against the library of
100,000 photos beside its neighbour and the tables ``_library_extras_seed`` fills.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _site_plan import LIBRARY_SEED, captured, check, library, some

from src.db.repos import library_calendar, library_people_reads


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = LIBRARY_SEED
__all__ = ['PG_SEED', 'library']


def _account(conn, project):
    return conn.execute(
        'SELECT account_key, account_id FROM calendar_accounts WHERE project_id = %s ORDER BY 1 LIMIT 1',
        (project,),
    ).fetchone()


def _source(conn, project):
    return conn.execute(
        'SELECT source_key FROM calendar_sources WHERE project_id = %s ORDER BY 1 LIMIT 1',
        (project,),
    ).fetchone()[0]


async def test_the_accounts_of_a_project_are_read_by_the_project_and_by_public_id(library) -> None:
    conn, project = library
    key, public = _account(conn, project)
    for call in (
        lambda s: library_calendar.list_accounts(s, project),
        lambda s: library_calendar.get_account(s, project, public),
        lambda s: library_calendar.secret_of(s, project, key),
        lambda s: library_calendar.sync_target(s, project, public),
    ):
        st = await captured(call, project)
        check(conn, st, project, never_scanned=('calendar_accounts',), small=True, count=1)


async def test_the_google_identity_probe_leads_with_the_subject(library) -> None:
    conn, project = library
    st = await captured(
        lambda s: library_calendar.subject_is_held(s, 'sub-1', None, in_projects=[project]), project
    )
    check(conn, st, project, never_scanned=('calendar_accounts',), small=True, count=1)


async def test_the_account_writes_are_by_the_primary_key(library) -> None:
    conn, project = library
    key, _ = _account(conn, project)
    for call in (
        lambda s: library_calendar.claim_disconnect(s, project, key),
        lambda s: library_calendar.account_is_active(s, project, key),
        lambda s: library_calendar.drop_secret(s, project, key),
        lambda s: library_calendar.finish_account(s, project, key, None),
        lambda s: library_calendar.mark_needs_reauth(s, project, key, 'x'),
    ):
        st = await captured(call, project)
        check(conn, st[:1], project, never_scanned=('calendar_accounts',), small=True)


async def test_deleting_an_account_freezes_the_albums_of_its_entries_then_deletes_by_key(
    library,
) -> None:
    conn, project = library
    key, _ = _account(conn, project)
    st = await captured(lambda s: library_calendar.delete_account(s, project, key), project)
    assert st
    assert [s for s in st if s.text.lstrip().startswith('DELETE FROM calendar_accounts')]
    check(
        conn,
        [s for s in st if s.text.lstrip().startswith('DELETE FROM calendar_accounts')],
        project,
        never_scanned=('calendar_accounts',),
        small=True,
    )


async def test_the_calendar_reads_use_the_entry_indexes(library) -> None:
    conn, project = library
    source = _source(conn, project)
    st = await captured(lambda s: library_calendar.master_ids(s, project, source), project)
    check(
        conn,
        st,
        project,
        never_scanned=('calendar_events',),
        indexes=('ix_calendar_events_recurring',),
        count=1,
    )
    st = await captured(
        lambda s: library_calendar.finish_source(s, project, source, 'token'), project
    )
    check(conn, st, project, never_scanned=('calendar_sources',), small=True, count=1)


async def test_the_window_reads_walk_the_start_index(library) -> None:
    conn, project = library
    hi = dt.datetime.now(dt.UTC)
    lo = hi - dt.timedelta(days=30)
    st = await captured(
        lambda s: s.execute(
            library_calendar.window_statement(project, lo, hi, lo.date(), hi.date(), None, 100)
        ),
        project,
    )
    check(
        conn,
        st,
        project,
        never_scanned=('calendar_events',),
        indexes=('ix_calendar_events_start',),
        count=1,
    )
    st = await captured(
        lambda s: library_calendar.window_total(s, project, lo, hi, lo.date(), hi.date()), project
    )
    check(
        conn,
        st,
        project,
        never_scanned=('calendar_events',),
        indexes=('ix_calendar_events_start',),
        count=1,
    )
    keys = some(conn, project, 'calendar_event_key', 'calendar_events', 50)
    st = await captured(lambda s: library_calendar.entries_by_keys(s, project, keys), project)
    check(
        conn,
        st,
        project,
        never_scanned=('calendar_events',),
        indexes=('pk_calendar_events', 'pk_calendar_sources'),
        count=1,
    )


async def test_the_window_of_one_event_type_still_walks_the_start_index(library) -> None:
    conn, project = library
    hi = dt.datetime.now(dt.UTC)
    lo = hi - dt.timedelta(days=30)
    found = conn.execute(
        "SELECT count(*) FROM calendar_events WHERE project_id = %s AND event_type = 'birthday' "
        'AND start_at >= %s AND start_at < %s',
        (project, lo, hi),
    ).fetchone()[0]
    assert found > 0, 'the plan must be of a window that holds birthdays'
    page = library_calendar.window_statement(
        project, lo, hi, lo.date(), hi.date(), None, 100, event_type='birthday'
    )
    for call in (
        lambda s: s.execute(page),
        lambda s: library_calendar.window_total(
            s, project, lo, hi, lo.date(), hi.date(), event_type='birthday'
        ),
    ):
        st = await captured(call, project)
        check(
            conn,
            st,
            project,
            never_scanned=('calendar_events',),
            indexes=('ix_calendar_events_start',),
            count=1,
        )


async def test_the_people_of_entry_links_are_read_by_key(library) -> None:
    conn, project = library
    keys = some(conn, project, 'entity_key', 'entity_state', 50)
    st = await captured(lambda s: library_people_reads.persons_of_keys(s, project, keys), project)
    # This library holds 350 entities (keywords and albums), where a scan is the right plan for the merge
    # chains. Both statements are planned with the planner's defaults over 2,000 persons in
    # test_library_people_plans ('merge chains', 'person cards'); here: the calls read by the primary key.
    check(
        conn,
        st,
        project,
        never_scanned=('entity_state',),
        indexes=('pk_entity_state',),
        small=True,
        count=2,
    )


async def test_the_bulk_clear_of_descriptions_reads_the_described_entries_index(library) -> None:
    conn, project = library
    statement = library_calendar.clear_descriptions_statement(project)
    st = await captured(lambda s: s.execute(statement), project)
    check(
        conn,
        st,
        project,
        never_scanned=('calendar_events',),
        indexes=('ix_calendar_events_described',),
        count=1,
    )
    active = library_calendar.active_statement(project, _account(conn, project)[0])
    st = await captured(lambda s: s.execute(active), project)
    check(conn, st, project, never_scanned=('calendar_accounts',), small=True, count=1)
