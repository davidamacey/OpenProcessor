"""Views of the library's confirmations and what follows them (UX audit, tooling pass).

The states a person meets after pressing a destructive or editing act, which a list screen's own
`full`/`empty`/`failed` pictures never show: the Empty trash confirm and its result message, the
restore message with its Undo, forgetting a person while it runs and when it fails, the album
delete confirm and edit dialog, the keyword Edit menu and New keyword dialog, the smart album
delete confirm, and the selection bar on search. Each is served from the stub of its screen.
`build()` is called by `states.all_views()`; it imports `states` at call time because `states`
imports this module.
"""

from __future__ import annotations

import importlib
import json
import re
from typing import Any


STEP_TIMEOUT_MS = 15_000
FORGET_FAILED = 'Forgetting this person did not start. Try again in a moment.'


def _wait(page: Any, selector: str) -> None:
    page.locator(selector).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)


def _dialog(page: Any) -> Any:
    dialog = page.get_by_role('dialog')
    dialog.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)
    return dialog


def press_in_dialog(page: Any, name: str) -> None:
    _dialog(page).get_by_role('button', name=name).click()


def forget_answer(*, hold: bool) -> Any:
    """A route handler for the forget write: the dry run (the count) is the stub's own; the real
    erasure waits forever (`hold`) or answers 500, so the dialog shows its busy or failed state."""

    def handle(route: Any) -> None:
        if route.request.post_data_json.get('dry_run'):
            route.fallback()
        elif not hold:
            route.fulfill(
                status=500,
                content_type='application/json',
                body=json.dumps({'detail': FORGET_FAILED}),
            )

    return handle


def build() -> list[Any]:
    states = importlib.import_module('states')
    load = states.load
    data = load('library.stub_data')
    collections = load('collections_stub')
    people = load('library.people_stub')
    State, View = states.State, states.View
    url = data.LIBRARY_URL
    tile = '[data-testid=photo-tile]'
    trash_grid = '[data-testid=trash-grid]'
    ana = f'{url}/people/person-000'

    def serve_collections(stub: Any) -> None:
        collections.serve_collections(stub)

    def serve_ana(stub: Any) -> None:
        # A photo on a person's page opens the viewer, so its reads are served as well.
        load('library.viewer_stub').serve_viewer(stub)
        people.serve_people(stub, kept_photos=5)

    def forgetting(*, hold: bool) -> Any:
        def run(stub: Any) -> None:
            serve_ana(stub)
            stub.page.route(
                re.compile(r'/library/people/person-\d+/forget$'), forget_answer(hold=hold)
            )

        return run

    def open_trash_confirm(page: Any) -> None:
        page.get_by_test_id('empty-trash').click()
        _wait(page, '[data-testid=empty-dialog]')

    def emptied(page: Any) -> None:
        open_trash_confirm(page)
        press_in_dialog(page, 'Empty trash')
        page.get_by_text('Erasing').first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def restored(page: Any) -> None:
        page.get_by_test_id('trash-photo').first.click()
        page.get_by_test_id('restore').click()
        _wait(page, '[data-testid=toast-action]')

    def open_forget(page: Any) -> None:
        page.get_by_test_id('person-menu').click()
        page.get_by_test_id('person-menu-forget').click()
        _wait(page, '[data-testid=forget-counts]')

    def forgetting_now(page: Any) -> None:
        open_forget(page)
        press_in_dialog(page, 'Forget Ana')
        page.get_by_text('Forgetting…').first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def forget_failed(page: Any) -> None:
        open_forget(page)
        press_in_dialog(page, 'Forget Ana')
        page.get_by_text(FORGET_FAILED).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def clicking(testid: str) -> Any:
        def run(page: Any) -> None:
            page.get_by_test_id(testid).first.click()
            _dialog(page)

        return run

    def keyword_menu(page: Any) -> None:
        page.get_by_test_id('keyword-menu').first.click()
        page.get_by_role('menu').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def selecting_on_search(page: Any) -> None:
        page.get_by_test_id('photo-tile-box').first.hover()
        page.get_by_test_id('photo-check').first.click()
        _wait(page, '[data-testid=library-bulk-bar]')

    def single(view_id: str, path: str, ready: str, reveal: Any, **names: Any) -> Any:
        serve = names.pop('serve', serve_collections)
        name = names.pop('name', 'full')
        return View(view_id, path, (State(name, serve, ready, reveal, **names),))

    return [
        single('library-trash-empty-confirm', f'{url}/trash', trash_grid, open_trash_confirm),
        single('library-trash-emptied', f'{url}/trash', trash_grid, emptied),
        single('library-trash-restored', f'{url}/trash', trash_grid, restored),
        single(
            'library-person-forget-busy',
            ana,
            tile,
            forgetting_now,
            serve=forgetting(hold=True),
            name='loading',
        ),
        single(
            'library-person-forget-failed',
            ana,
            tile,
            forget_failed,
            serve=forgetting(hold=False),
            name='failed',
        ),
        single('library-album-delete', f'{url}/albums/a-portugal', tile, clicking('delete-album')),
        single('library-album-edit', f'{url}/albums/a-portugal', tile, clicking('edit-album')),
        single(
            'library-keyword-menu', f'{url}/keywords', '[data-testid=keyword-tree]', keyword_menu
        ),
        single(
            'library-keyword-new',
            f'{url}/keywords',
            '[data-testid=keyword-tree]',
            clicking('new-keyword'),
        ),
        single(
            'library-smart-album-delete',
            f'{url}/smart-albums/s-summer',
            tile,
            clicking('delete-smart-album'),
        ),
        single(
            'library-search-selecting',
            f'{url}/search?q=beach',
            tile,
            selecting_on_search,
            serve=lambda _stub: None,
        ),
    ]
