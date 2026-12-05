"""The holiday calendar of a country: names and dates for a year range, and the dates of one named holiday."""

from __future__ import annotations

import datetime as dt

import holidays as holidays_lib
import pytest

from src.domain import holidays as hd


def test_a_year_lists_each_holiday_once_in_date_order() -> None:
    days = hd.holidays_in('PT', None, 2026, 2026)
    assert days == sorted(days, key=lambda d: (d.day, d.name))
    assert hd.HolidayDay(dt.date(2026, 4, 25), 'Freedom Day') in days
    assert hd.HolidayDay(dt.date(2026, 12, 25), 'Christmas Day') in days
    assert len({(d.day, d.name) for d in days}) == len(days)


def test_a_subdivision_adds_its_own_holidays() -> None:
    plain = {d.name for d in hd.holidays_in('DE', None, 2026, 2026)}
    bavaria = {d.name for d in hd.holidays_in('DE', 'BY', 2026, 2026)}
    assert plain < bavaria


def test_two_holidays_on_one_date_are_two_rows() -> None:
    days = [d for d in hd.holidays_in('DE', 'BY', 2026, 2026) if d.day == dt.date(2026, 12, 25)]
    assert len(days) >= 1
    assert all(';' not in d.name for d in days)


def test_names_are_english_whatever_the_server_language(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('LANGUAGE', 'pt_PT')
    monkeypatch.setenv('LANG', 'pt_PT.UTF-8')
    names = {d.name for d in hd.holidays_in('PT', None, 2026, 2026)}
    assert 'Christmas Day' in names


def test_a_range_of_years_covers_each_year() -> None:
    days = hd.holidays_in('PT', None, 2024, 2026)
    assert {d.day.year for d in days} == {2024, 2025, 2026}


@pytest.mark.parametrize(('country', 'subdivision'), [('ZZ', None), ('PT', 'NOPE')])
def test_an_unknown_place_is_refused_by_name(country: str, subdivision: str | None) -> None:
    with pytest.raises(hd.UnknownPlaceError):
        hd.holidays_in(country, subdivision, 2026, 2026)


def test_the_days_of_a_named_holiday_follow_the_years_it_falls_on() -> None:
    assert hd.days_of('PT', None, 'christmas day', 2024, 2026) == ('Christmas Day', [1225])
    name, days = hd.days_of('PT', None, 'Good Friday', 2025, 2026) or ('', [])
    assert (name, days) == ('Good Friday', [403, 418])


def test_a_name_the_place_has_no_holiday_of_has_no_days() -> None:
    assert hd.days_of('PT', None, 'Nothing Day', 2026, 2026) is None


def test_a_backwards_range_is_refused() -> None:
    with pytest.raises(ValueError, match='years'):
        hd.holidays_in('PT', None, 2027, 2026)


def test_the_range_is_bounded() -> None:
    with pytest.raises(ValueError, match='years'):
        hd.holidays_in('PT', None, 1900, 2200)


def test_the_countries_are_served_with_names_and_in_name_order() -> None:
    countries = hd.holiday_countries()
    by_code = {c.code: c.name for c in countries}
    assert by_code['PT'] == 'Portugal'
    assert by_code['XK'] == 'Kosovo'
    assert by_code['TW'] == 'Taiwan'
    assert [c.name for c in countries] == sorted((c.name for c in countries), key=str.casefold)
    assert all(c.name and c.name != c.code for c in countries)


def test_every_served_country_has_holidays_and_every_region_is_accepted() -> None:
    assert {c.code for c in hd.holiday_countries()} == set(
        holidays_lib.list_supported_countries(include_aliases=False)
    )
    for region in hd.holiday_regions('DE'):
        hd.holidays_in('DE', region.code, 2026, 2026)


def test_regions_carry_names_from_the_package_or_iso_3166_2() -> None:
    names = {r.code: r.name for r in hd.holiday_regions('US')}
    assert names['CA'] == 'California'
    assert {r.code: r.name for r in hd.holiday_regions('DE')}['BY'] == 'Bayern'
    assert [r.name for r in hd.holiday_regions('US')] == sorted(
        (r.name for r in hd.holiday_regions('US')), key=str.casefold
    )


def test_a_region_the_standard_does_not_name_is_shown_by_its_own_code() -> None:
    assert {r.code: r.name for r in hd.holiday_regions('FR')}['Zone A'] == 'Zone A'


def test_a_country_without_regions_has_none_and_an_unknown_one_is_refused() -> None:
    assert hd.holiday_regions('AL') == []
    with pytest.raises(hd.UnknownPlaceError):
        hd.holiday_regions('ZZ')
