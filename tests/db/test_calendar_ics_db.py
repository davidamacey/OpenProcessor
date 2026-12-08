"""ICS calendar accounts against a real PostgreSQL (pending the wave run: needs the test database).

* a new ICS account has one switched-on calendar; the tick picks a link and never a file or a disconnected link;
* the entries of a second pass replace the first (upsert by ``uq_calendar_events_source_external``, then
  the ones the file no longer lists go) and a confirmed match on an entry that stays survives the pass;
* ``count_accounts`` counts files and links only.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from _library_people_seed import PeopleWorld, new_people_world

from src.db.repos import library_calendar as repo, library_calendar_ics as ics_repo
from src.services.library.calendar import ics


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

NOW = dt.datetime(2026, 11, 24, tzinfo=dt.UTC)


@pytest.fixture
def w(pg) -> PeopleWorld:
    return new_people_world(pg)


def _calendar(*uids: str) -> bytes:
    body = ''.join(
        f'BEGIN:VEVENT\r\nUID:{u}\r\nDTSTAMP:20260101T000000Z\r\nSUMMARY:{u}\r\n'
        'DTSTART;VALUE=DATE:20260301\r\nEND:VEVENT\r\n'
        for u in uids
    )
    return f'BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//t//EN\r\n{body}END:VCALENDAR\r\n'.encode()


def _make(w: PeopleWorld, provider: str, name: str) -> tuple[Any, int]:
    async def go(session: Any) -> tuple[Any, int]:
        return await ics_repo.create_account(
            session,
            w.project,
            provider=provider,
            display_name=name,
            ciphertext=b'sealed' if provider == 'ics_url' else None,
            key_id='k' if provider == 'ics_url' else None,
            title=name,
            time_zone='UTC',
        )

    return w.run(go)


def test_the_tick_picks_a_link_and_never_a_file(w: PeopleWorld) -> None:
    link, _ = _make(w, 'ics_url', 'cal.example.org')
    _make(w, 'ics_file', 'holiday')

    async def due(session: Any) -> list[Any]:
        return await repo.syncable_account_ids(session, w.project)

    assert w.run(due) == [link.account_id]
    w.sql(
        "UPDATE calendar_accounts SET status = 'disabled' WHERE account_key = %s", link.account_key
    )
    assert w.run(due) == []


def test_a_new_account_has_one_switched_on_calendar(w: PeopleWorld) -> None:
    account, source_key = _make(w, 'ics_file', 'holiday')
    assert account.sources_enabled == 1
    assert w.sql(
        'SELECT external_id, enabled FROM calendar_sources WHERE source_key = %s', source_key
    ) == [('ics', True)]


def test_count_accounts_counts_files_and_links_only(w: PeopleWorld) -> None:
    _make(w, 'ics_file', 'a')
    _make(w, 'ics_url', 'b')
    w.sql(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status, provider_subject) '
        "VALUES (%s, 'google', 'g', 'active', 'sub-g')",
        w.project,
    )

    async def count(session: Any) -> int:
        return await ics_repo.count_accounts(session, w.project)

    assert w.run(count) == 2


def test_a_second_pass_replaces_the_entries_and_keeps_a_match_on_one_that_stays(
    w: PeopleWorld,
) -> None:
    _, source_key = _make(w, 'ics_url', 'cal.example.org')
    window = (dt.date(2025, 1, 1), dt.date(2027, 12, 31))

    def pass_over(*uids: str) -> None:
        feed = ics.parse(_calendar(*uids), window=window, keep_description=False, now=NOW)

        async def go(session: Any) -> None:
            await repo.upsert_events(session, w.project, source_key, feed.rows)
            await repo.delete_events_not_in(
                session, w.project, source_key, [r['external_id'] for r in feed.rows]
            )

        w.run(go)

    pass_over('a', 'b')
    event = w.sql(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'event') RETURNING entity_key",
        w.project,
    )[0][0]
    w.sql(
        'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, '
        "reasons, state) SELECT %s, calendar_event_key, %s, 0.9, '[]'::jsonb, 'accepted' "
        "FROM calendar_events WHERE source_key = %s AND external_id = 'a'",
        w.project,
        event,
        source_key,
    )
    pass_over('a', 'c')
    assert [
        r[0]
        for r in w.sql(
            'SELECT external_id FROM calendar_events WHERE source_key = %s ORDER BY external_id',
            source_key,
        )
    ] == ['a', 'c']
    assert w.sql('SELECT state FROM calendar_matches WHERE project_id = %s', w.project) == [
        ('accepted',)
    ]
