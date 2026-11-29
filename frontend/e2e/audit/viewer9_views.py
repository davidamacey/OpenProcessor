"""Views of chapter 9's people, text and viewer screens: People with pinned people and the review
banner in each state, a pinned person's page, a photo with its text laid over it in each state,
the face-drawing layer and its dialog, and the people sections of the library settings.
`build()` is called by `states.all_views()`; it imports `states` at call time because `states`
imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


MD_WIDTH = 768  # Tailwind md: below it the viewer's toolbar buttons move into the More menu


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    v9 = load('library.viewer9_stub')
    data = load('library.stub_data')
    places = load('library.stub_places_search')
    cal = load('library.calendar_stub')
    url = data.LIBRARY_URL
    first = '2024-12'
    photo = f'{url}/photo/{data.photo_id(first, 3)}'
    timeout = states.STEP_TIMEOUT_MS

    def serve(**kw: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            served = v9.serve_viewer9(stub)
            for pinned in kw.get('pinned', ()):
                served.pinned.append(served.people.person(pinned).id)
            served.review.update(kw.get('review', {}))
            if kw.get('faces_off'):
                served.turn_faces_off(server=kw['faces_off'] == 'server')
            if kw.get('no_people'):
                served.people.people.clear()
            if 'text' in kw:
                served.text[data.photo_id(first, 3)] = kw['text']
            if kw.get('no_vector'):
                served.engine_finds_face = False
            if kw.get('refuse'):
                stub.on(
                    'POST',
                    r'/library/photos/[^/]+/faces$',
                    (422, {'detail': v9.SENTENCE_BOX_OUTSIDE}),
                )

        return run

    def also(base: Callable[[Any], None], extra: Callable[[Any], None]) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            base(stub)
            extra(stub)

        return run

    def hold(regex: str, *, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            places.hold(stub, regex, fail=fail)

        return run

    def press(test_id: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(test_id).first.click()
            page.locator(shows).first.wait_for(state='visible', timeout=timeout)

        return run

    def select_people(page: Any) -> None:
        page.get_by_test_id('people-select').click()
        page.get_by_role('button', name='Select Ana').first.click()
        page.get_by_test_id('people-bulk').wait_for(state='visible', timeout=timeout)

    def person_menu(page: Any) -> None:
        press('person-menu', '[data-testid=person-menu-pin]')(page)

    def toolbar_act(page: Any, test_id: str, menu_item: str) -> None:
        """The toolbar button, or on a phone (below md) the item of the More menu that holds it."""
        if page.viewport_size['width'] < MD_WIDTH:
            page.get_by_test_id('viewer-more').click()
            page.get_by_role('menuitem', name=menu_item).click()
        else:
            page.get_by_test_id(test_id).click()

    def text_on(shows: str = 'text-layer') -> Callable[[Any], None]:
        def run(page: Any) -> None:
            toolbar_act(page, 'viewer-text', 'Select text')
            page.locator(f'[data-testid={shows}]').first.wait_for(state='visible', timeout=timeout)

        return run

    def start_drawing(page: Any) -> None:
        toolbar_act(page, 'viewer-draw-face', 'Add a face')
        page.locator('[data-testid=draw-face]').first.wait_for(state='visible', timeout=timeout)

    def draw_dialog(page: Any) -> None:
        toolbar_act(page, 'viewer-draw-face', 'Add a face')
        page.get_by_test_id('draw-confirm').click()
        page.get_by_role('dialog', name='Who is this?').wait_for(state='visible', timeout=timeout)

    def draw_chosen(page: Any) -> None:
        draw_dialog(page)
        page.get_by_role('dialog').get_by_label('Ana').check()
        page.get_by_test_id('draw-save').click()
        page.get_by_test_id('draw-error').wait_for(state='visible', timeout=timeout)

    def purge_dialog(page: Any) -> None:
        press('faces-off-purge', '[data-testid=purge-counts]')(page)

    off = '[data-testid=faces-off-acts]'
    # The photo is loaded when its More menu can be opened (the text and face buttons are in it on a phone).
    loaded = '[data-testid=viewer-more]:not([disabled]):not([aria-disabled=true])'
    banner = '[data-testid=review-banner]'
    tile = '[data-testid=person-tile]'
    people_states = (
        State('full', serve(pinned=('Hugo', 'Ana')), banner),
        State('selecting', serve(pinned=('Hugo',)), banner, select_people),
        State(
            'banner-capped',
            serve(review={'review_faces': 10000, 'review_faces_capped': True}),
            banner,
        ),
        State(
            'banner-unknown',
            serve(review={'review_faces_unknown': True, 'unnamed_people_unknown': True}),
            banner,
        ),
        State('nothing-waits', serve(review={'review_faces': 0, 'unnamed_people': 0}), tile),
        State(
            'banner-loading',
            also(serve(), hold(r'/library/people/review_counts$', fail=False)),
            '[data-testid=review-loading]',
        ),
        State(
            'banner-failed',
            also(serve(), hold(r'/library/people/review_counts$', fail=True)),
            '[data-testid=review-failed]',
            expects_failures=True,
        ),
        State('empty', serve(no_people=True), '[data-testid=empty-state]'),
        State('banner-link', serve(review={'review_person_id': 'person-000'}), banner),
        State('faces-off', serve(faces_off='library'), off, expects_failures=True),
        State('faces-off-server', serve(faces_off='server'), off, expects_failures=True),
        State(
            'faces-off-purge', serve(faces_off='library'), off, purge_dialog, expects_failures=True
        ),
        State(
            'faces-off-settings-unread',
            also(serve(faces_off='library'), hold(r'/library/settings$', fail=True)),
            '[data-testid=faces-off-unread]',
            expects_failures=True,
        ),
    )
    ana = f'{url}/people/person-000'
    person_states = (
        State('pinned', serve(pinned=('Ana',)), '[data-testid=person-menu]'),
        State('menu', serve(), '[data-testid=person-menu]', person_menu),
    )
    full_text = serve()
    text_states = (
        State('photo', full_text, loaded),
        State('text-on', full_text, loaded, text_on()),
        State(
            'text-loading',
            also(serve(), hold(r'/library/photos/[^/]+/text$', fail=False)),
            loaded,
            text_on('text-loading'),
        ),
        State(
            'text-failed',
            also(serve(), hold(r'/library/photos/[^/]+/text$', fail=True)),
            loaded,
            text_on('text-failed'),
            expects_failures=True,
        ),
        State(
            'text-empty',
            also(
                serve(),
                lambda stub: stub.on(
                    'GET', r'/library/photos/[^/]+/text$', {'image_id': 'x', 'lines': []}
                ),
            ),
            loaded,
            text_on('text-empty'),
        ),
    )
    draw_states = (
        State('drawing', serve(), loaded, start_drawing),
        State('who-is-this', serve(), loaded, draw_dialog),
        State('no-match-data', serve(no_vector=True), loaded, draw_dialog),
        State('refused', serve(refuse=True), loaded, draw_chosen, expects_failures=True),
    )

    def settings(stub: Any) -> None:
        cal.serve_calendar(stub)
        data.serve_ranking(stub, 'off')

    def settings_faces_off(stub: Any) -> None:
        cal.serve_calendar(stub).settings['faces_enabled'] = False
        data.serve_ranking(stub, 'off')

    people_sections = '[data-testid=setting-faces-enabled]'
    return [
        View('library-people-pinned', f'{url}/people', people_states),
        View('library-person-pinned', ana, person_states),
        View('library-photo-text', photo, text_states),
        View('library-photo-draw-face', photo, draw_states),
        View(
            'library-settings-people',
            f'{url}/settings',
            (
                State('full', settings, people_sections),
                State('faces-off', settings_faces_off, '[data-testid=setting-faces-purge]'),
            ),
        ),
    ]
