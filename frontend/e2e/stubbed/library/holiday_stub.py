"""The holiday places the library settings can name (`GET {L}/holiday-countries` and
`GET {L}/holiday-countries/{country}/regions`), as the contract serves them: the wire examples with
a few countries, and regions for the United States only."""

from __future__ import annotations

from typing import Any

from fixtures.wire import library_model


COUNTRIES = [
    {'code': 'PT', 'name': 'Portugal'},
    {'code': 'ES', 'name': 'Spain'},
    {'code': 'US', 'name': 'United States'},
]
REGIONS = {'US': [{'code': 'CA', 'name': 'California'}, {'code': 'TX', 'name': 'Texas'}]}


def serve_holiday_places(stub: Any) -> None:
    stub.on(
        'GET',
        r'/library/holiday-countries$',
        lambda _request, _match: library_model('HolidayCountries', countries=COUNTRIES),
    )
    stub.on(
        'GET',
        r'/library/holiday-countries/([^/]+)/regions$',
        lambda _request, match: library_model(
            'HolidayRegions',
            country=match.group(1),
            regions=REGIONS.get(match.group(1), []),
        ),
    )
