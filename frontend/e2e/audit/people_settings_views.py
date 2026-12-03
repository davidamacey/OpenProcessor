"""Views of the screens that gain the birth date, the ranking that learns and the collections of a
search: a person with and without a birth date and the dialog, library settings' ranking section
in each state, and a search that finds collections. `build()` is called by `states.all_views()`;
it imports `states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    people = load('library.people_stub')
    data = load('library.stub_data')
    places = load('library.stub_places_search')
    cal = load('library.calendar_stub')
    url = data.LIBRARY_URL

    def person(**kw: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            served = people.serve_people(stub)
            if kw.get('born'):
                served.person('Ana').birth = {'day': 12, 'month': 3, 'year': 2020}

        return run

    def press(test_id: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(test_id).first.click()
            page.locator(shows).first.wait_for(state='visible', timeout=states.STEP_TIMEOUT_MS)

        return run

    def refused(page: Any) -> None:
        press('person-birth', '[data-testid=birth-day]')(page)
        page.get_by_test_id('birth-day').fill('31')
        page.get_by_test_id('birth-month').select_option('4')
        page.get_by_test_id('birth-save').click()
        page.get_by_test_id('birth-error').wait_for(state='visible', timeout=states.STEP_TIMEOUT_MS)

    ana = f'{url}/people/person-000'
    birth = '[data-testid=person-birth]'
    person_states = (
        State('full', person(born=True), birth),
        State('no-birth-date', person(), birth),
        State('dialog', person(), birth, press('person-birth', '[data-testid=birth-day]')),
        State(
            'dialog-change',
            person(born=True),
            birth,
            press('person-birth', '[data-testid=birth-remove]'),
        ),
        State('dialog-refused', person(), birth, refused, refusals=(422,)),
    )

    def ranking(state: str) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            cal.serve_calendar(stub)
            data.serve_ranking(stub, state)

        return run

    def ranking_held(*, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            ranking('off')(stub)
            places.hold(stub, r'/library/memories_ranking$', fail=fail)

        return run

    # Not the reason: it is served only for the two states that explain themselves.
    status = '[data-testid=ranking-kind-sentence]'
    settings_states = (
        State('ranking-off', ranking('off'), status),
        State('ranking-offered', ranking('offered'), status),
        State('ranking-on', ranking('on'), status),
        State(
            'ranking-loading',
            ranking_held(fail=False),
            '[data-testid=ranking-status] [role=status]',
        ),
        State(
            'ranking-failed',
            ranking_held(fail=True),
            '[data-testid=ranking-status] [data-testid=error-state]',
            expects_failures=True,
        ),
    )

    def collections(hits: list[dict[str, Any]]) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            data.serve_library(stub)
            places.serve_search(stub)

            def search(_request: Any, _m: Any) -> dict[str, Any]:
                photos = [places.search_tile(i) for i in range(12)]
                return {
                    'photos': photos,
                    'total': 12,
                    'total_capped': False,
                    'total_unknown': False,
                    'next_cursor': None,
                    'query_echo': 'lisbon',
                    'collections': hits,
                }

            stub.on('GET', r'/library/search$', search)

        return run

    hits = [
        {
            'kind': 'trip',
            'kind_word': 'Trip',
            'collection_id': 'trip-1',
            'title': 'Lisbon 2024',
            'match_line': 'Sunset at the miradouro with the whole family',
        },
        {
            'kind': 'memory',
            'kind_word': 'Memory',
            'collection_id': 'mem-1',
            'title': 'Summer by the sea',
            'match_line': None,
        },
    ]
    found = '[data-testid=collection-hit]'
    return [
        View('library-person-birth', ana, person_states),
        View('library-settings-ranking', f'{url}/settings', settings_states),
        View(
            'library-search-collections',
            f'{url}/search?q=lisbon',
            (
                State('full', collections(hits), found),
                State('none', collections([]), '[data-testid=search-echo]'),
            ),
        ),
    ]
