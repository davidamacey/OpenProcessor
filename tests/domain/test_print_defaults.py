"""First weekday and paper size by country (CLDR 49, as ``print_defaults`` cites)."""

from __future__ import annotations

import calendar

import pytest

from src.domain import print_defaults as d


def test_the_lists_have_the_sizes_of_the_cited_file() -> None:
    assert len(d.SUNDAY_FIRST) == 56
    assert len(d.SATURDAY_FIRST) == 14
    assert {'MV'} == d.FRIDAY_FIRST
    assert len(d.LETTER_PAPER) == 14
    assert not d.SUNDAY_FIRST & d.SATURDAY_FIRST


@pytest.mark.parametrize('code', sorted(d.SUNDAY_FIRST))
def test_sunday_territories(code: str) -> None:
    assert d.first_weekday_of(code) == calendar.SUNDAY


@pytest.mark.parametrize('code', sorted(d.SATURDAY_FIRST))
def test_saturday_territories(code: str) -> None:
    assert d.first_weekday_of(code) == calendar.SATURDAY


def test_the_maldives_start_on_friday() -> None:
    assert d.first_weekday_of('MV') == calendar.FRIDAY


@pytest.mark.parametrize('code', ['DE', 'FR', 'GB', 'AU', 'NZ', 'CN', 'AO', 'CV', 'ZZ', 'xx'])
def test_every_other_territory_starts_on_monday(code: str) -> None:
    assert d.first_weekday_of(code) == calendar.MONDAY


def test_no_country_and_a_blank_country_start_on_monday_and_use_a4() -> None:
    for code in (None, '', '  '):
        assert d.first_weekday_of(code) == calendar.MONDAY
        assert d.paper_size_of(code) == 'a4'


def test_a_code_is_read_in_any_case_and_with_spaces() -> None:
    assert d.first_weekday_of(' us ') == calendar.SUNDAY
    assert d.paper_size_of('ca') == 'letter'


@pytest.mark.parametrize('code', sorted(d.LETTER_PAPER))
def test_letter_territories(code: str) -> None:
    assert d.paper_size_of(code) == 'letter'


@pytest.mark.parametrize('code', ['DE', 'GB', 'AU', 'JP', 'BR', 'IN'])
def test_every_other_territory_uses_a4(code: str) -> None:
    assert d.paper_size_of(code) == 'a4'
