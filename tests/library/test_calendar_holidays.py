"""``GET {L}/holidays?year=``: the holidays of the library's country and subdivision, or none while no country is set."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from _calendar_fakes import NO_SESSION, PROJECT, FakeTx
from _route_helpers import api_routes

from src.core.exceptions import RequestRejectedError
from src.main import app
from src.schemas.curation.library_calendar import Holiday
from src.services.library import settings
from src.services.library.calendar import holiday_list


def _read(monkeypatch: pytest.MonkeyPatch, **values: Any) -> FakeTx:
    async def read_values(session: Any, project: Any) -> settings.LibraryValues:
        return settings.LibraryValues(**values)

    tx = FakeTx()
    monkeypatch.setattr(holiday_list.settings, 'read_values', read_values)
    monkeypatch.setattr(holiday_list, 'project_tx', tx)
    return tx


def test_the_route_is_mounted() -> None:
    paths = {
        (m, r.path)
        for r in api_routes(app)
        for m in r.original_route.methods
        if 'holidays' in r.path
    }
    assert ('GET', '/curation/projects/{project}/library/holidays') in paths


def test_the_holidays_of_the_set_country(monkeypatch: pytest.MonkeyPatch) -> None:
    _read(monkeypatch, holiday_country='PT')
    answer = asyncio.run(holiday_list.holidays_of_year(NO_SESSION, PROJECT, 2026))
    assert (answer.country, answer.subdivision) == ('PT', None)
    assert Holiday(date='2026-04-25', name='Freedom Day') in answer.holidays
    assert answer.holidays == sorted(answer.holidays, key=lambda h: (h.date, h.name))


def test_a_subdivision_is_served_with_the_country(monkeypatch: pytest.MonkeyPatch) -> None:
    _read(monkeypatch, holiday_country='DE', holiday_subdivision='BY')
    answer = asyncio.run(holiday_list.holidays_of_year(NO_SESSION, PROJECT, 2026))
    assert answer.subdivision == 'BY'
    assert any(h.name == 'Epiphany' for h in answer.holidays)


def test_no_country_is_an_empty_list_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _read(monkeypatch)
    answer = asyncio.run(holiday_list.holidays_of_year(NO_SESSION, PROJECT, 2026))
    assert (answer.country, answer.subdivision, answer.holidays) == (None, None, [])


def test_a_country_the_package_lacks_is_refused_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _read(monkeypatch, holiday_country='ZZ')
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(holiday_list.holidays_of_year(NO_SESSION, PROJECT, 2026))
    assert raised.value.status_code == 422
    assert raised.value.detail['error'] == 'holiday_place_unsupported'
    assert 'ZZ' in raised.value.detail['message']


def test_no_transaction_is_open_while_the_names_are_worked_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tx = _read(monkeypatch, holiday_country='PT')
    seen: list[bool] = []
    real = holiday_list.holidays_in

    def spy(*args: Any) -> Any:
        seen.append(tx.open)
        return real(*args)

    monkeypatch.setattr(holiday_list, 'holidays_in', spy)
    asyncio.run(holiday_list.holidays_of_year(NO_SESSION, PROJECT, 2026))
    assert seen == [False]


def test_the_place_routes_are_mounted() -> None:
    paths = {
        (m, r.path)
        for r in api_routes(app)
        for m in r.original_route.methods
        if 'holiday-countries' in r.path
    }
    assert paths == {
        ('GET', '/curation/projects/{project}/library/holiday-countries'),
        ('GET', '/curation/projects/{project}/library/holiday-countries/{country}/regions'),
    }


def test_the_countries_are_named() -> None:
    served = {c.code: c.name for c in holiday_list.countries().countries}
    assert served['PT'] == 'Portugal'
    assert served['US'] == 'United States'


def test_the_regions_of_a_country_are_named() -> None:
    answer = asyncio.run(holiday_list.regions_of('US'))
    assert answer.country == 'US'
    assert {r.code: r.name for r in answer.regions}['CA'] == 'California'


def test_a_country_without_regions_is_an_empty_list() -> None:
    assert asyncio.run(holiday_list.regions_of('AL')).regions == []


def test_regions_of_an_unknown_country_are_refused() -> None:
    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(holiday_list.regions_of('ZZ'))
    assert (raised.value.status_code, raised.value.detail['error']) == (
        422,
        'holiday_place_unsupported',
    )
