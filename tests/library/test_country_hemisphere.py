"""The southern-hemisphere country list: derived from GeoNames, one copy, every language reads it."""

from __future__ import annotations

from scripts.library import country_hemisphere as gen
from src.domain.country_hemisphere import SOUTHERN_COUNTRIES
from src.domain.country_names import COUNTRY_NAMES


def _info(*rows: tuple[str, str]) -> str:
    cells = ['x'] * 17
    out = ['# comment']
    for code, capital in rows:
        out.append('\t'.join([code, *cells[1:5], capital, *cells[6:]]))
    return '\n'.join(out)


def _city(country: str, name: str, lat: float, pop: int) -> str:
    cells = ['0'] * 19
    cells[1] = cells[2] = name
    cells[4], cells[8], cells[14] = str(lat), country, str(pop)
    return '\t'.join(cells)


def test_a_country_is_south_when_its_capital_is() -> None:
    info = _info(('AU', 'Canberra'), ('NO', 'Oslo'))
    cities = [
        _city('AU', 'Sydney', -33.9, 5_000_000),  # bigger than the capital, same side
        _city('AU', 'Canberra', -35.3, 400_000),
        _city('NO', 'Oslo', 59.9, 700_000),
    ]
    assert gen.southern_countries(info, cities) == ['AU']


def test_the_capital_decides_not_the_biggest_town() -> None:
    info = _info(('ID', 'Jakarta'), ('KE', 'Nairobi'))
    cities = [
        _city('ID', 'Medan', 3.6, 2_000_000),  # north of the equator, bigger than Jakarta
        _city('ID', 'Jakarta', -6.2, 1_000_000),
        _city('KE', 'Nairobi', -1.3, 4_000_000),
    ]
    assert gen.southern_countries(info, cities) == ['ID', 'KE']


def test_a_territory_with_no_capital_in_the_table_takes_its_biggest_place() -> None:
    info = _info(('TK', ''), ('XX', 'Nowhere'))
    cities = [_city('TK', 'Nukunonu', -9.2, 531), _city('TK', 'Atafu', -8.5, 500)]
    assert gen.southern_countries(info, cities) == ['TK']


def test_the_territories_the_old_hand_list_missed_are_south() -> None:
    assert {'NC', 'PF', 'RE', 'YT', 'CK', 'AS', 'FK', 'SH', 'NF', 'NU', 'TK', 'WF', 'PN'} <= (
        SOUTHERN_COUNTRIES
    )
    assert {'BR', 'AU', 'ZA', 'NZ', 'ID', 'KE'} <= SOUTHERN_COUNTRIES
    assert not {'US', 'NO', 'IT', 'IN', 'MY', 'SG'} & SOUTHERN_COUNTRIES


def test_every_code_is_a_country_the_place_names_know() -> None:
    assert set(COUNTRY_NAMES) >= SOUTHERN_COUNTRIES
