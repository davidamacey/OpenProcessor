"""The birthday link: only a birthday entry, only a live person, the whole series, and a way to clear it."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

import pytest
from _calendar_fakes import NO_SESSION, PROJECT, FakeTx
from _route_helpers import api_routes

from src.core.exceptions import RequestRejectedError
from src.db.repos.calendar_birthdays import LinkTarget
from src.domain.calendar_events import change_of
from src.main import app
from src.schemas.curation.library_calendar import BirthdayLinkRequest
from src.services.library.calendar import birthdays, ics


# fixed ids: random ones in a parametrize list make xdist workers collect different test ids
ENTRY = uuid.UUID('00000000-0000-4000-8000-0000000000e1')
ANA = uuid.UUID('00000000-0000-4000-8000-0000000000a1')
GONE = uuid.UUID('00000000-0000-4000-8000-0000000000d1')
UNKNOWN = uuid.UUID('00000000-0000-4000-8000-0000000000f1')


class Repos:
    def __init__(self) -> None:
        self.target: LinkTarget | None = LinkTarget(11, 5, 'series-1', 'birthday')
        self.set: list[tuple[LinkTarget, int | None]] = []
        self.asked: list[uuid.UUID] = []

    async def target_of(self, session: Any, project: Any, event_id: uuid.UUID) -> LinkTarget | None:
        self.asked.append(event_id)
        return self.target if event_id == ENTRY else None

    async def set_person(
        self, session: Any, project: Any, target: LinkTarget, key: int | None
    ) -> int:
        self.set.append((target, key))
        return 4

    async def person_end_keys(
        self, session: Any, project: Any, ids: list[uuid.UUID]
    ) -> dict[uuid.UUID, int | None]:
        return {ANA: 77, GONE: None}


@pytest.fixture
def repos(monkeypatch: pytest.MonkeyPatch) -> Repos:
    made = Repos()
    monkeypatch.setattr(birthdays, 'repo', made)
    monkeypatch.setattr(birthdays, 'library_people_reads', made)
    monkeypatch.setattr(birthdays, 'project_tx', FakeTx())
    return made


def _link(event_id: str, person: str | None) -> Any:
    return asyncio.run(
        birthdays.link_person(NO_SESSION, PROJECT, event_id, BirthdayLinkRequest(person_id=person))
    )


def test_a_birthday_is_linked_to_a_person_for_its_whole_series(repos: Repos) -> None:
    answer = _link(str(ENTRY), str(ANA))
    assert (answer.calendar_event_id, answer.person_id, answer.n_entries) == (
        str(ENTRY),
        str(ANA),
        4,
    )
    assert repos.set == [(repos.target, 77)]


def test_a_null_person_clears_the_link(repos: Repos) -> None:
    answer = _link(str(ENTRY), None)
    assert answer.person_id is None
    assert repos.set == [(repos.target, None)]


@pytest.mark.parametrize('event_id', [str(UNKNOWN), 'not-a-uuid'])
def test_an_unknown_entry_is_404(repos: Repos, event_id: str) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        _link(event_id, str(ANA))
    assert raised.value.status_code == 404
    assert repos.set == []


def test_an_entry_that_is_not_a_birthday_is_refused(repos: Repos) -> None:
    repos.target = LinkTarget(11, 5, None, 'default')
    with pytest.raises(RequestRejectedError) as raised:
        _link(str(ENTRY), str(ANA))
    assert (raised.value.status_code, raised.value.detail['error']) == (422, 'validation_failed')
    assert repos.set == []


@pytest.mark.parametrize('person', [str(GONE), str(UNKNOWN), 'nobody'])
def test_a_person_the_library_does_not_hold_is_refused(repos: Repos, person: str) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        _link(str(ENTRY), person)
    assert raised.value.status_code == 422
    assert repos.set == []


def test_the_route_is_mounted() -> None:
    mounted = {
        (m, r.path)
        for r in api_routes(app)
        for m in r.original_route.methods
        if 'calendar/events' in r.path
    }
    assert (
        'PUT',
        '/curation/projects/{project}/library/calendar/events/{calendar_event_id}/person',
    ) in mounted


def test_the_rows_a_sync_writes_never_carry_the_link() -> None:
    """The upsert writes the columns of the row it is given, so a person's link survives every pass."""
    feed = ics.parse(
        (
            b'BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//t//EN\r\nBEGIN:VEVENT\r\nUID:b\r\n'
            b'DTSTAMP:20260101T000000Z\r\nDTSTART;VALUE=DATE:19900613\r\nRRULE:FREQ=YEARLY\r\n'
            b'END:VEVENT\r\nEND:VCALENDAR\r\n'
        ),
        window=(dt.date(2025, 1, 1), dt.date(2026, 12, 31)),
        keep_description=False,
        now=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
    )
    google = change_of(
        {'id': 'g1', 'start': {'date': '2026-06-13'}, 'end': {'date': '2026-06-14'}},
        'UTC',
        keep_description=False,
        now=dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
    )
    assert feed.rows
    assert google is not None
    assert google.row is not None
    assert all('person_entity_key' not in row for row in [*feed.rows, google.row])
