"""CalDAV accounts against a real PostgreSQL (pending the wave run: needs the test database).

* a connection is found again by server and user, in its own project only;
* ``count_accounts`` counts CalDAV accounts only, and a file or a link does not count against them;
* the tick picks an active CalDAV account that holds a secret and a switched-on calendar, and no other.
"""

from __future__ import annotations

from typing import Any

import pytest
from _library_people_seed import PeopleWorld, new_people_world

from src.db.repos import library_calendar as repo, library_calendar_caldav as caldav_repo
from src.domain.calendar_remote import RemoteCalendar


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

SUBJECT = 'dav.example.org|anna'


@pytest.fixture
def w(pg) -> PeopleWorld:
    return new_people_world(pg)


def _make(w: PeopleWorld, subject: str = SUBJECT) -> repo.AccountRow:
    async def go(session: Any) -> repo.AccountRow:
        return await caldav_repo.create_account(
            session,
            w.project,
            subject=subject,
            display_name='anna @ dav.example.org',
            ciphertext=b'sealed',
            key_id='k',
        )

    return w.run(go)


def _calendars(w: PeopleWorld, account: repo.AccountRow, *names: str) -> None:
    async def go(session: Any) -> None:
        await repo.upsert_sources(
            session,
            w.project,
            account.account_key,
            [RemoteCalendar(f'https://dav.example.org/{n}/', n, 'UTC', False) for n in names],
        )

    w.run(go)


def _due(w: PeopleWorld) -> list[Any]:
    async def go(session: Any) -> list[Any]:
        return await repo.syncable_account_ids(session, w.project)

    return w.run(go)


def test_a_new_account_is_active_sealed_and_has_no_calendar_until_they_are_listed(
    w: PeopleWorld,
) -> None:
    account = _make(w)
    assert (account.provider, account.status, account.sources_enabled) == ('caldav', 'active', 0)
    assert w.sql(
        'SELECT provider_subject, secret_ciphertext IS NOT NULL, scopes FROM calendar_accounts '
        'WHERE account_key = %s',
        account.account_key,
    ) == [(SUBJECT, True, [])]


def test_an_account_is_found_again_by_server_and_user_in_its_own_project_only(
    pg, w: PeopleWorld
) -> None:
    other = new_people_world(pg)
    mine = _make(w)

    def find(world: PeopleWorld, subject: str) -> repo.AccountRow | None:
        return world.run(lambda s: caldav_repo.find_by_subject(s, world.project, subject))

    found = find(w, SUBJECT)
    assert found is not None
    assert found.account_id == mine.account_id
    assert find(other, SUBJECT) is None
    assert find(w, 'dav.example.org|ben') is None


def test_count_accounts_counts_caldav_only(w: PeopleWorld) -> None:
    _make(w)
    _make(w, 'dav.example.org|ben')
    w.sql(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status, provider_subject) '
        "VALUES (%s, 'google', 'g', 'active', 'sub-g')",
        w.project,
    )
    w.sql(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
        "VALUES (%s, 'ics_file', 'f', 'active')",
        w.project,
    )

    async def count(session: Any) -> int:
        return await caldav_repo.count_accounts(session, w.project)

    assert w.run(count) == 2


def test_the_tick_picks_an_active_caldav_account_with_a_calendar_on(w: PeopleWorld) -> None:
    account = _make(w)
    assert _due(w) == []  # no calendar yet
    _calendars(w, account, 'family')
    assert _due(w) == []  # listed, switched off

    async def enable(session: Any) -> None:
        (source,) = await repo.sources_of(session, w.project, account.account_key)
        await repo.set_enabled(session, w.project, account.account_key, [source.source_id], True)

    w.run(enable)
    assert _due(w) == [account.account_id]
    w.sql(
        "UPDATE calendar_accounts SET status = 'needs_reauth' WHERE account_key = %s",
        account.account_key,
    )
    assert _due(w) == []
    w.sql(
        "UPDATE calendar_accounts SET status = 'active', secret_ciphertext = NULL "
        'WHERE account_key = %s',
        account.account_key,
    )
    assert _due(w) == []


def test_a_reconnect_keeps_the_calendars_and_their_switches(w: PeopleWorld) -> None:
    account = _make(w)
    _calendars(w, account, 'family')

    async def switch_on(session: Any) -> None:
        (source,) = await repo.sources_of(session, w.project, account.account_key)
        await repo.set_enabled(session, w.project, account.account_key, [source.source_id], True)

    w.run(switch_on)

    async def reconnect(session: Any) -> None:
        await repo.replace_secret(
            session,
            w.project,
            account.account_key,
            display_name='anna @ dav.example.org',
            ciphertext=b'sealed-2',
            key_id='k2',
            scopes=[],
        )

    w.run(reconnect)
    _calendars(w, account, 'family', 'work')
    assert w.sql(
        'SELECT s.external_id, s.enabled FROM calendar_sources s WHERE s.account_key = %s '
        'ORDER BY s.external_id',
        account.account_key,
    ) == [('https://dav.example.org/family/', True), ('https://dav.example.org/work/', False)]
    assert w.sql(
        'SELECT secret_ciphertext, secret_key_id FROM calendar_accounts WHERE account_key = %s',
        account.account_key,
    ) == [(b'sealed-2', 'k2')]
