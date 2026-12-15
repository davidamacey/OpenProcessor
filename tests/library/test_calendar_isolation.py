"""One library's calendar is invisible and untouchable from another (pending the wave run: the ``db`` marker).

Library A has a connected Google account with a calendar and an entry in the window. Library B calls the
service behind each of the seven calendar routes with A's ids: the accounts list holds only B's own, the
sources, the switches, the sync, the disconnect (dry run included) and the reconnect answer 404 for A's
account, a sign-in state of A is refused, and the events list holds nothing of A. A's rows are unchanged
after every call.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from functools import partial
from typing import TYPE_CHECKING, Any

import pytest
from _caldav_fakes import PASSWORD, SERVER, USER, DavWorld, ics
from _calendar_fakes import REFRESH_TOKEN, GoogleWorld, secrets_folder
from db._library_people_seed import PeopleWorld, new_people_world

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_calendar as repo
from src.db.session import async_session_factory
from src.domain.calendar_events import change_of
from src.domain.calendar_remote import RemoteCalendar
from src.schemas.curation.library_calendar import (
    BirthdayLinkRequest,
    CaldavRequest,
    CalendarEventsQuery,
    CalendarMatchesQuery,
    CalendarSourcesPatch,
    CalendarSourceToggle,
    HolidaysQuery,
)
from src.schemas.curation.library_create import LibrarySettingsPatch
from src.services.library import settings
from src.services.library.calendar import (
    accounts,
    birthdays,
    caldav_accounts,
    events,
    holiday_list,
    matching,
    secrets as calendar_secrets,
    sources,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

NOW = dt.datetime(2026, 11, 24, 12, 0, tzinfo=dt.UTC)


def call[T](w: PeopleWorld, fn: Callable[[Any], Awaitable[T]]) -> T:
    async def go() -> T:
        with w.bound():
            async with async_session_factory()() as session:
                return await fn(session)

    return asyncio.run(go())


@pytest.fixture
def libraries(pg) -> tuple[PeopleWorld, PeopleWorld]:
    return new_people_world(pg), new_people_world(pg)


def _seed_a(a: PeopleWorld) -> tuple[str, str]:
    """``(account_id, source_id)`` of A's account; its one calendar is on and holds one entry in June."""
    account = a.run(
        lambda s: repo.upsert_google_account(
            s,
            a.project,
            subject='sub-anna',
            display_name='anna@example.org',
            ciphertext=b'sealed',
            key_id='k',
            scopes=['s'],
        )
    )
    a.run(
        lambda s: repo.upsert_sources(
            s, a.project, account.account_key, [RemoteCalendar('family', 'Family', 'UTC', True)]
        )
    )
    (source,) = a.run(lambda s: repo.sources_of(s, a.project, account.account_key))
    a.run(lambda s: repo.set_enabled(s, a.project, account.account_key, [source.source_id], True))
    made = change_of(
        {
            'id': 'dinner',
            'summary': 'Dinner',
            'start': {'dateTime': '2026-06-13T20:00:00Z'},
            'end': {'dateTime': '2026-06-13T21:00:00Z'},
            'updated': '2026-06-01T10:00:00Z',
        },
        'UTC',
        keep_description=False,
        now=NOW,
    )
    assert made is not None
    assert made.row is not None
    a.run(lambda s: repo.upsert_events(s, a.project, source.source_key, [made.row]))
    return str(account.account_id), str(source.source_id)


def _held(a: PeopleWorld) -> list[tuple[Any, ...]]:
    return a.sql(
        'SELECT a.status, a.secret_ciphertext, s.enabled, s.sync_token, e.external_id '
        'FROM calendar_accounts a JOIN calendar_sources s ON s.account_key = a.account_key '
        'JOIN calendar_events e ON e.source_key = s.source_key WHERE a.project_id = %s',
        a.project,
    )


def _refused(w: PeopleWorld, fn: Callable[[Any], Awaitable[Any]], status: int) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        call(w, fn)
    assert caught.value.status_code == status


def test_another_librarys_account_is_not_found_by_any_calendar_route(
    libraries: tuple[PeopleWorld, PeopleWorld],
) -> None:
    a, b = libraries
    account_id, source_id = _seed_a(a)
    before = _held(a)
    assert before
    assert call(b, lambda s: accounts.list_accounts(s, b.project)).accounts == []
    _refused(b, lambda s: sources.list_sources(s, b.project, account_id), 404)
    patch = CalendarSourcesPatch(sources=[CalendarSourceToggle(source_id=source_id, enabled=False)])
    _refused(b, lambda s: sources.patch_sources(s, b.project, account_id, patch), 404)
    _refused(b, lambda s: sources.start_sync(s, b.project, account_id), 404)
    _refused(
        b, lambda s: accounts.disconnect(s, b.project, account_id, purge=True, dry_run=True), 404
    )
    _refused(
        b, lambda s: accounts.disconnect(s, b.project, account_id, purge=True, dry_run=False), 404
    )
    _refused(b, lambda s: accounts.start_google(s, b.project, 'library-b', account_id), 404)
    assert _held(a) == before


def _connect_anna(w: PeopleWorld, subject: str) -> repo.AccountRow:
    sealed = calendar_secrets.seal(REFRESH_TOKEN)
    return w.run(
        lambda s: repo.upsert_google_account(
            s,
            w.project,
            subject=subject,
            display_name='anna@example.org',
            ciphertext=sealed.ciphertext,
            key_id=sealed.key_id,
            scopes=['s'],
        )
    )


def test_a_disconnect_does_not_revoke_the_grant_the_same_person_holds_in_another_library(
    libraries: tuple[PeopleWorld, PeopleWorld], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets_folder(tmp_path, monkeypatch)
    google = GoogleWorld().install(monkeypatch)
    a, b = libraries
    person = f'sub-{uuid.uuid4()}'  # the test database keeps the accounts of earlier tests
    in_a, in_b = _connect_anna(a, person), _connect_anna(b, person)

    gone = call(
        a,
        lambda s: accounts.disconnect(
            s, a.project, str(in_a.account_id), purge=False, dry_run=False
        ),
    )

    assert gone.revoked is False  # Google's revoke would have ended library B's connection too
    assert google.revoked == []
    assert b.sql(
        'SELECT status, secret_ciphertext IS NOT NULL FROM calendar_accounts WHERE project_id = %s',
        b.project,
    ) == [('active', True)]
    last = call(
        b,
        lambda s: accounts.disconnect(
            s, b.project, str(in_b.account_id), purge=False, dry_run=False
        ),
    )
    assert last.revoked is True
    assert google.revoked == [REFRESH_TOKEN]


def test_a_caldav_connection_of_another_library_is_neither_replaced_nor_reached(
    libraries: tuple[PeopleWorld, PeopleWorld], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Library B connects the same server and user as library A: B gets an account of its own, A's sealed
    connection is untouched, and B's calls with A's account id (sync, sources, disconnect, dry run) are 404."""
    secrets_folder(tmp_path, monkeypatch)
    DavWorld().install(monkeypatch).family.put('a.ics', ics('uid-a', 'Dinner'))
    a, b = libraries
    body = CaldavRequest(server_url=SERVER, username=USER, password=PASSWORD)
    in_a = call(a, lambda s: caldav_accounts.connect(s, a.project, body))
    held = 'SELECT account_id, secret_ciphertext FROM calendar_accounts WHERE project_id = %s'
    before = a.sql(held, a.project)
    assert len(before) == 1

    in_b = call(b, lambda s: caldav_accounts.connect(s, b.project, body))

    assert in_b.account_id != in_a.account_id
    assert a.sql(held, a.project) == before
    assert [r[0] for r in b.sql(held, b.project)] == [uuid.UUID(in_b.account_id)]
    _refused(b, lambda s: sources.start_sync(s, b.project, in_a.account_id), 404)
    _refused(b, lambda s: sources.list_sources(s, b.project, in_a.account_id), 404)
    for dry_run in (True, False):
        _refused(
            b,
            partial(
                accounts.disconnect,
                project=b.project,
                account_id=in_a.account_id,
                purge=True,
                dry_run=dry_run,
            ),
            404,
        )
    assert a.sql(held, a.project) == before


def test_a_sign_in_state_of_another_library_is_refused_before_anything_is_read(
    libraries: tuple[PeopleWorld, PeopleWorld],
) -> None:
    _, b = libraries
    url = 'http://127.0.0.1:5184/?state=library-a.abc&code=4%2F0AUTH'
    _refused(b, lambda s: accounts.complete_google(s, b.project, 'library-b', url), 400)


def test_the_events_of_another_library_are_in_no_list(
    libraries: tuple[PeopleWorld, PeopleWorld],
) -> None:
    a, b = libraries
    _seed_a(a)
    query = CalendarEventsQuery.model_validate({'from': '2026-06-01', 'to': '2026-06-30'})
    mine = call(a, lambda s: events.list_events(s, a.project, query))
    theirs = call(b, lambda s: events.list_events(s, b.project, query))
    assert [e.summary for e in mine.events] == ['Dinner']
    assert (theirs.events, theirs.total) == ([], 0)


def _seed_match(a: PeopleWorld) -> str:
    """The ``match_id`` of a suggested match of A's entry to an event of A."""
    (event,) = a.sql(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'event') RETURNING entity_key",
        a.project,
    )[0]
    ((match_id,),) = a.sql(
        'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, '
        "reasons, state) SELECT project_id, calendar_event_key, %s, 0.5, '[]', 'suggested' "
        'FROM calendar_events WHERE project_id = %s RETURNING match_id',
        event,
        a.project,
    )
    return str(match_id)


def _held_match(a: PeopleWorld) -> list[tuple[Any, ...]]:
    return a.sql(
        'SELECT match_id, state, score FROM calendar_matches WHERE project_id = %s', a.project
    )


def _matches_of(w: PeopleWorld, state: str) -> Any:
    query = CalendarMatchesQuery.model_validate({'state': state})
    return call(w, lambda s: matching.list_matches(s, w.project, query))


def _linker(w: PeopleWorld, entry_id: str, person: str | None) -> Callable[[Any], Awaitable[Any]]:
    body = BirthdayLinkRequest(person_id=person)
    return lambda s: birthdays.link_person(s, w.project, entry_id, body)


def test_another_librarys_match_is_in_no_list_and_no_decision_reaches_it(
    libraries: tuple[PeopleWorld, PeopleWorld],
) -> None:
    a, b = libraries
    _seed_a(a)
    match_id = _seed_match(a)
    before = _held_match(a)
    assert [r[1] for r in before] == ['suggested']
    for state in ('suggested', 'accepted', 'rejected'):
        theirs = _matches_of(b, state)
        assert (theirs.matches, theirs.total) == ([], 0)
    _refused(b, lambda s: matching.decide(s, b.project, match_id, 'accepted'), 404)
    _refused(b, lambda s: matching.decide(s, b.project, match_id, 'rejected'), 404)
    assert _held_match(a) == before


def test_another_librarys_birthday_entry_cannot_be_linked_or_cleared(
    libraries: tuple[PeopleWorld, PeopleWorld],
) -> None:
    a, b = libraries
    _seed_a(a)
    a.sql("UPDATE calendar_events SET event_type = 'birthday' WHERE project_id = %s", a.project)
    ((entry_id,),) = a.sql(
        'SELECT calendar_event_id FROM calendar_events WHERE project_id = %s', a.project
    )
    held = (
        'SELECT calendar_event_id, event_type, person_entity_key FROM calendar_events '
        'WHERE project_id = %s'
    )
    before = a.sql(held, a.project)
    assert before[0][2] is None
    for person in (None, str(uuid.uuid4())):
        _refused(b, _linker(b, str(entry_id), person), 404)
    assert a.sql(held, a.project) == before


def test_the_holidays_of_a_library_are_those_of_its_own_settings(
    libraries: tuple[PeopleWorld, PeopleWorld],
) -> None:
    a, b = libraries
    start = a.run(lambda s: settings.read_values(s, a.project))
    patch = LibrarySettingsPatch(holiday_country='PT', expected_revision=start.revision)
    call(a, lambda s: settings.patch_settings(s, a.project, patch))
    query = HolidaysQuery(year=2026)
    mine = call(a, lambda s: holiday_list.holidays_of_year(s, a.project, query.year))
    theirs = call(b, lambda s: holiday_list.holidays_of_year(s, b.project, query.year))
    assert mine.country == 'PT'
    assert mine.holidays
    assert (theirs.country, theirs.holidays) == (None, [])
