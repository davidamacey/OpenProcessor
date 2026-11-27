"""A yearly exclusion rule given by a holiday name: stored with its days, hidden everywhere a date rule hides, refused
when the library's place cannot name it.

Every surface of the exclusion view reads a yearly rule through the same days (``subject_days``), so a holiday rule
that stores ``days`` is hidden in the photo list, the videos, the tracks and the hidden-set read exactly as the date
rule of those days is; the date rule is the one the surfaces' database tests prove (``test_exclusion_surfaces.py``).
"""

from __future__ import annotations

import asyncio
import datetime as dt
from types import SimpleNamespace
from typing import Any

import pytest
from _calendar_fakes import NO_SESSION, PROJECT

from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import exclusions as q
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_visibility import ActiveRule
from src.services.library import exclusion_holiday, exclusions


SCOPE = LibraryScope(project_id=PROJECT, location_policy='store')
DAYS = [101, 1225]


def _rule(subject: dict[str, Any]) -> ActiveRule:
    return ActiveRule(rule_key=9, subject_kind='annual_date', level='hide', subject=subject)


def _both(read: Any) -> tuple[tuple[str, dict[str, Any]], tuple[str, dict[str, Any]]]:
    out = []
    for subject in ({'holiday': 'X', 'days': DAYS}, {'month': 1, 'day': 1}):
        b = Binder()
        out.append((read(_rule(subject), b), dict(b.params)))
    return out[0], out[1]


def test_the_days_of_a_holiday_rule_are_the_days_it_stored() -> None:
    assert q.subject_days({'holiday': 'Christmas Day', 'days': [1225, 1225, 101]}) == [101, 1225]
    assert q.subject_days({'month': 12, 'day': 24, 'span_days': 1}) == [1224, 1225]


@pytest.mark.parametrize('subject', [{'holiday': 'X'}, {'holiday': 'X', 'days': []}])
def test_a_holiday_rule_without_its_days_is_refused_not_guessed(subject: dict[str, Any]) -> None:
    for read in (
        lambda r, b: q.predicate(r, SCOPE, b),
        lambda r, b: q.video_view_clauses([r], b),
        lambda r, b: q.track_view_clauses([r], SCOPE, b),
        lambda r, b: q.hidden_keys_sql([r], SCOPE, b),
    ):
        with pytest.raises(ValueError, match='holiday rule holds no days'):
            read(_rule(subject), Binder())


def test_a_holiday_rule_is_the_date_rule_of_its_days_in_the_photo_predicate() -> None:
    holiday, date = _both(lambda r, b: q.predicate(r, SCOPE, b))
    assert holiday[0] == date[0]
    assert list(holiday[1].values()) == [DAYS]
    assert list(date[1].values()) == [[101]]


def test_a_holiday_rule_hides_the_same_videos_tracks_and_hidden_set_as_its_days() -> None:
    reads = {
        'videos': lambda r, b: q.video_view_clauses([r], b),
        'tracks': lambda r, b: q.track_view_clauses([r], SCOPE, b),
        'hidden set': lambda r, b: q.hidden_keys_sql([r], SCOPE, b),
    }
    for name, read in reads.items():
        holiday, date = _both(read)
        assert holiday[0] == date[0], name
        assert DAYS in holiday[1].values() or ['01-01', '12-25'] in holiday[1].values(), name


# --- the service: working a name out for the library's country --------------------------------------


def _expand(monkeypatch: pytest.MonkeyPatch, name: str, **values: Any) -> dict[str, Any]:
    async def read_values(session: Any, project: Any) -> Any:
        return SimpleNamespace(
            holiday_country=values.get('country'),
            holiday_subdivision=values.get('subdivision'),
            time_zone=None,
        )

    monkeypatch.setattr(exclusion_holiday.settings, 'read_values', read_values)
    return asyncio.run(exclusion_holiday.holiday_subject(NO_SESSION, PROJECT, name))


def test_a_name_is_worked_out_for_the_country_with_every_date_it_falls_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed = _expand(monkeypatch, 'christmas day', country='PT')
    assert fixed == {'holiday': 'Christmas Day', 'days': [1225]}
    moving = _expand(monkeypatch, 'Good Friday', country='PT')
    assert moving['holiday'] == 'Good Friday'
    assert len(moving['days']) > 5
    assert all(300 <= d <= 430 for d in moving['days'])
    assert moving['days'] == sorted(set(moving['days']))


def test_the_days_cover_the_years_around_today(monkeypatch: pytest.MonkeyPatch) -> None:
    year = dt.datetime.now(dt.UTC).year
    asked: list[tuple[int, int]] = []

    def spy(country: str, subdivision: str | None, name: str, first: int, last: int) -> Any:
        asked.append((first, last))
        return ('X', [101])

    monkeypatch.setattr(exclusion_holiday, 'days_of', spy)
    _expand(monkeypatch, 'X', country='PT')
    assert asked == [(year - 29, year + 30)]
    assert 30 + 29 + 1 <= 60


def test_a_subdivision_adds_the_holidays_of_the_region(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _expand(monkeypatch, 'Epiphany', country='DE', subdivision='BY')['days'] == [106]
    with pytest.raises(RequestRejectedError) as raised:
        _expand(monkeypatch, 'Epiphany', country='DE')
    assert raised.value.status_code == 422


@pytest.mark.parametrize(
    ('values', 'status', 'code'),
    [
        ({}, 422, 'validation_failed'),
        ({'country': 'ZZ'}, 422, 'holiday_place_unsupported'),
        ({'country': 'PT'}, 422, 'validation_failed'),
    ],
)
def test_a_library_that_cannot_name_the_holiday_refuses_the_rule(
    monkeypatch: pytest.MonkeyPatch, values: dict[str, Any], status: int, code: str
) -> None:
    with pytest.raises(RequestRejectedError) as raised:
        _expand(monkeypatch, 'No Such Day', **values)
    assert (raised.value.status_code, raised.value.detail['error']) == (status, code)


def test_the_refusal_that_said_it_was_not_available_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A holiday is a rule subject the library makes (it used to be refused outright)."""
    made = _expand(monkeypatch, 'Christmas Day', country='PT')
    assert set(made) == {'holiday', 'days'}


def test_a_holiday_rule_is_served_without_its_days_and_labelled_by_its_name() -> None:
    stored = {'holiday': 'Christmas Day', 'days': [1225]}
    row = {'subject_kind': 'annual_date', 'subject': stored, 'entity_id': None}
    wire, label = exclusions._served(row, None, {})
    assert wire.model_dump(exclude_none=True) == {'holiday': 'Christmas Day', 'span_days': 0}
    assert label == 'Christmas Day'


def test_the_year_a_holiday_is_worked_out_for_is_the_libraries_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Auckland is already in 2027 while UTC is still on 31 December 2026."""
    seen: list[int] = []

    def days_of(country: Any, subdivision: Any, name: str, first: int, last: int) -> Any:
        seen.append(first)
        return name, [1225]

    now = dt.datetime(2026, 12, 31, 20, 0, tzinfo=dt.UTC)

    monkeypatch.setattr(exclusion_holiday, 'days_of', days_of)
    monkeypatch.setattr(
        exclusion_holiday.settings,
        'dt',
        SimpleNamespace(datetime=SimpleNamespace(now=lambda _tz=None: now), UTC=dt.UTC),
    )

    async def read_values(session: Any, project: Any) -> Any:
        return exclusion_holiday.settings.LibraryValues(
            holiday_country='NZ', time_zone='Pacific/Auckland'
        )

    monkeypatch.setattr(exclusion_holiday.settings, 'read_values', read_values)
    asyncio.run(exclusion_holiday.holiday_subject(NO_SESSION, PROJECT, 'Christmas Day'))
    assert seen == [2027 - exclusion_holiday.YEARS_BEHIND]
