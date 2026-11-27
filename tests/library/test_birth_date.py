"""A person's birth date through the people service: set, change, clear, undo, the refusals, the age on a
photo and who today's birthdays leave out. Pending the wave run (``db`` marker)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_occasion_reads as occasions
from src.db.session import async_session_factory, project_tx
from src.domain.library_operations import OPERATION_SENTENCES
from src.schemas.curation.library_people import PersonPatch
from src.schemas.curation.library_today import BirthDate
from src.services.library.calendar.birthdays import BIRTHDAY
from src.services.library.people import edits, listing
from src.services.library.photo_detail import read_photo_detail
from src.services.record.human import undo_gallery_operation


MARKER = BirthDate(month=2, day=3, year=1901)
"""The date the privacy checks look for in operations, events and jobs."""


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _wire(w: PeopleWorld, key: int) -> str:
    return str(w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', key)[0][0])


def _call(w: PeopleWorld, call: Any) -> Any:
    with w.bound():
        return asyncio.run(call)


def _refused(w: PeopleWorld, call: Any) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as raised:
        _call(w, call)
    return raised.value


def _named(w: PeopleWorld, name: str = 'Ana') -> int:
    person = w.person()
    _edit(w, person, name=name)
    return person


def _edit(w: PeopleWorld, person: int, **patch: Any) -> Any:
    page = _call(w, _page(w, person))
    return _call(
        w,
        edits.edit_person(
            w.project, _wire(w, person), PersonPatch(expected_revision=page.revision, **patch)
        ),
    )


async def _page(w: PeopleWorld, person: int) -> Any:
    async with async_session_factory()() as session:
        return await listing.person_page(session, w.project, _wire(w, person))


def _stored(w: PeopleWorld, person: int) -> tuple[Any, ...] | None:
    rows = w.sql(
        'SELECT birth_month, birth_day, birth_year FROM person_details WHERE entity_key = %s',
        person,
    )
    return rows[0] if rows else None


# --- the edit ---------------------------------------------------------------------------------


@pytest.mark.db
def test_a_birth_date_is_set_changed_cleared_and_undone(world: PeopleWorld) -> None:
    w = world
    ana = _named(w)
    shown = _edit(w, ana, birth_date=BirthDate(month=3, day=14, year=2019))
    assert shown.birth_date == BirthDate(month=3, day=14, year=2019)
    assert shown.age_years is not None
    assert _stored(w, ana) == (3, 14, 2019)
    _edit(w, ana, birth_date=BirthDate(month=3, day=15, year=None))
    assert _stored(w, ana) == (3, 15, None)
    assert _call(w, _page(w, ana)).age_years is None  # no year, no age
    cleared = _edit(w, ana, birth_date=None)
    assert (cleared.birth_date, cleared.age_years) == (None, None)
    assert _stored(w, ana) is None
    op = w.sql(
        "SELECT id FROM label_operations WHERE project_id = %s AND kind = 'person_edit' "
        'ORDER BY created_at DESC LIMIT 1',
        w.project,
    )
    _call(w, undo_gallery_operation(w.project, uuid.UUID(str(op[0][0]))))
    assert _stored(w, ana) == (3, 15, None)


@pytest.mark.db
def test_a_patch_without_a_birth_date_leaves_it_alone(world: PeopleWorld) -> None:
    w = world
    ana = _named(w)
    _edit(w, ana, birth_date=BirthDate(month=3, day=14, year=2019))
    again = _edit(w, ana, hidden=True)
    assert again.birth_date == BirthDate(month=3, day=14, year=2019)
    assert _stored(w, ana) == (3, 14, 2019)


@pytest.mark.db
def test_an_unnamed_person_and_a_future_date_are_refused(world: PeopleWorld) -> None:
    w = world
    unnamed = w.person()
    page = _call(w, _page(w, unnamed))
    asked = PersonPatch(
        birth_date=BirthDate(month=3, day=14, year=2019), expected_revision=page.revision
    )
    refused = _refused(w, edits.edit_person(w.project, _wire(w, unnamed), asked))
    assert (refused.status_code, refused.detail['error']) == (422, 'validation_failed')
    assert 'Name this person first' in refused.detail['message']
    ana = _named(w)
    future = BirthDate(month=1, day=1, year=dt.datetime.now(dt.UTC).year + 1)
    page = _call(w, _page(w, ana))
    refused = _refused(
        w,
        edits.edit_person(
            w.project,
            _wire(w, ana),
            PersonPatch(birth_date=future, expected_revision=page.revision),
        ),
    )
    assert refused.status_code == 422
    assert _stored(w, ana) is None


@pytest.mark.db
def test_the_operation_and_its_events_hold_no_date(world: PeopleWorld) -> None:
    w = world
    ana = _named(w)
    _edit(w, ana, birth_date=MARKER)
    ops = w.sql(
        "SELECT params FROM label_operations WHERE project_id = %s AND kind = 'person_edit'",
        w.project,
    )
    asked = [p for (p,) in ops if 'birth_date' in p]
    assert len(asked) == 1
    assert asked[0]['birth_date'] == 'set'
    assert OPERATION_SENTENCES['person_edit'](asked[0]) == 'Set a birth date'
    for (params,) in ops:
        assert '1901' not in str(params)
        assert '-02-03' not in str(params)


# --- the age on a photo ---------------------------------------------------------------------


def _photo_of(w: PeopleWorld, person: int, n: int, taken: str | None) -> int:
    (face,) = put_faces(w, [(look(0), n)])
    w.assign(face, person)
    photo = w.photo(n)
    w.sql(
        'UPDATE photo_state SET taken_local = %s::timestamp WHERE photo_key = %s',
        taken,
        photo,
    )
    return photo


def _detail(w: PeopleWorld, photo: int) -> Any:
    async def read() -> Any:
        async with async_session_factory()() as session, project_tx(session, w.project):
            return await read_photo_detail(session, w.project, 'store', photo)

    return _call(w, read())


@pytest.mark.db
def test_the_viewer_serves_the_age_on_the_day_a_photo_was_taken(world: PeopleWorld) -> None:
    w = world
    ana = _named(w)
    _edit(w, ana, birth_date=BirthDate(month=3, day=14, year=2019))
    dated = _photo_of(w, ana, 1, '2022-03-14 10:00:00')
    day_before = _photo_of(w, ana, 2, '2022-03-13 10:00:00')
    before_birth = _photo_of(w, ana, 3, '2018-06-01 10:00:00')
    undated = _photo_of(w, ana, 4, None)
    ages = {
        n: _detail(w, p).people[0].age_years
        for n, p in ((1, dated), (2, day_before), (3, before_birth), (4, undated))
    }
    assert ages == {1: 3, 2: 2, 3: None, 4: None}


@pytest.mark.db
def test_a_person_without_a_birth_date_or_a_year_has_no_age_on_a_photo(world: PeopleWorld) -> None:
    w = world
    plain, no_year = _named(w, 'Bo'), _named(w, 'Cy')
    _edit(w, no_year, birth_date=BirthDate(month=3, day=14, year=None))
    one = _photo_of(w, plain, 1, '2022-03-14 10:00:00')
    two = _photo_of(w, no_year, 2, '2022-03-14 10:00:00')
    assert _detail(w, one).people[0].age_years is None
    assert _detail(w, two).people[0].age_years is None


# --- the birthday memory without a calendar -------------------------------------------------


def _birthday_entry(w: PeopleWorld, person: int, day: str) -> None:
    """A linked birthday entry of the calendar on ``day`` (its own account and source)."""
    w.sql(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
        "SELECT %s, 'ics_file', 'plan', 'active' WHERE NOT EXISTS "
        '(SELECT 1 FROM calendar_accounts WHERE project_id = %s)',
        w.project,
        w.project,
    )
    w.sql(
        'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone, enabled) '
        "SELECT %s, account_key, 'c1', 't', 'UTC', true FROM calendar_accounts WHERE project_id = %s "
        'AND NOT EXISTS (SELECT 1 FROM calendar_sources WHERE project_id = %s) LIMIT 1',
        w.project,
        w.project,
        w.project,
    )
    w.sql(
        'INSERT INTO calendar_events (project_id, source_key, external_id, summary, start_date, '
        'time_zone, event_type, status, visibility, updated_at, person_entity_key) SELECT %s, '
        "min(source_key), 'b' || %s::text, 'x', %s::date, 'UTC', %s, 'confirmed', 'default', now(), %s "
        'FROM calendar_sources WHERE project_id = %s',
        w.project,
        person,
        day,
        BIRTHDAY,
        person,
        w.project,
    )


def _days(w: PeopleWorld) -> list[Any]:
    async def read() -> Any:
        async with async_session_factory()() as session, project_tx(session, w.project):
            return await occasions.birthday_days(session, w.project, BIRTHDAY)

    return _call(w, read())


@pytest.mark.db
def test_a_birth_date_alone_gives_the_birthday_and_it_wins_over_a_calendar_entry(
    world: PeopleWorld,
) -> None:
    w = world
    ana, bo, cy = _named(w, 'Ana'), _named(w, 'Bo'), _named(w, 'Cy')
    _edit(w, ana, birth_date=BirthDate(month=3, day=14, year=2019))
    _edit(w, bo, birth_date=BirthDate(month=5, day=6, year=None))
    _birthday_entry(w, bo, '2020-07-08')
    _birthday_entry(w, cy, '2020-09-10')
    got = {d.person_key: (d.name, d.month, d.day, d.year) for d in _days(w)}
    assert got == {
        ana: ('Ana', 3, 14, 2019),
        bo: ('Bo', 5, 6, None),
        cy: ('Cy', 9, 10, None),
    }
    assert len(_days(w)) == 3  # one row per person
