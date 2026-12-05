"""Views of the public link page (`/s`, chapter 15 lane F15c), on `sharing/link_stub.py`: the
three addresses of a link (`/s#<key>`, `/s/<slug>`, `/s/l/<link_id>`) and what each shows: the
gallery in every state, the viewer, "Download all", the password step and its lock, a guest's
upload form, and the refusals. `build()` is called by `states.all_views()`; it imports `states` at
call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable
from typing import Any


STEP_TIMEOUT_MS = 15_000


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    link = load('sharing.link_stub')
    key_path = f'/s#{link.KEY}'
    slug_path = '/s/portugal-2019'
    visit_path = f'/s/l/{link.LINK_ID}'
    photo = '[data-testid=link-photo]'
    gallery = '[data-testid=link-gallery]'

    def served(**options: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            link.serve_link(stub, **options)

        return run

    def refusing(status: int, text: str, *, resume: bool = False) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            site = link.serve_link(stub)
            if resume:
                site.cookie_gone = (status, text)
            else:
                site.open_refusal = (status, text)

        return run

    def photos_held(*, fail: bool) -> Callable[[Any], None]:
        # Only the photo list waits or fails, so the link's own frame shows its skeleton or error.
        def run(stub: Any) -> None:
            link.serve_link(stub)

            def handle(route: Any) -> None:
                if fail:
                    route.fulfill(
                        status=500,
                        content_type='application/json',
                        body=json.dumps({'detail': 'The photos could not be read. Try again.'}),
                    )

            stub.page.route(re.compile(rf'/s/{link.LINK_ID}/photos(\?.*)?$'), handle)

        return run

    def locked(stub: Any) -> None:
        link.serve_link(stub, needs_password=True)
        link.retry_after(stub, 900)

    def wait(page: Any, selector: str) -> None:
        page.locator(selector).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def view_photo(page: Any) -> None:
        page.get_by_test_id('link-photo').first.click()
        # Beside the photo from the medium width on; on a phone the details sit behind a toggle.
        wait(page, '[data-testid=link-viewer-details-toggle]')
        if not page.get_by_test_id('link-viewer-details').is_visible():
            page.get_by_test_id('link-viewer-details-toggle').click()
        wait(page, '[data-testid=link-viewer-details]')

    def zip_ready(page: Any) -> None:
        page.get_by_test_id('zip-start').click()
        wait(page, '[data-testid=zip-download]')

    def wrong_password(page: Any) -> None:
        page.get_by_test_id('link-password').fill('not it')
        page.get_by_role('button', name='Open the link').click()
        wait(page, '[data-testid=link-password-lock]')

    def adding(page: Any) -> None:
        page.get_by_test_id('link-add').click()
        wait(page, '[data-testid=guest-upload]')

    def clicking_through(*steps: Callable[[Any], None]) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            for step in steps:
                step(page)

        return run

    refusal = '[data-testid=link-refusal]'
    password = '[data-testid=link-password-form]'
    return [
        View(
            'share-link-key',
            key_path,
            (
                State('full', served(), photo),
                State('empty', served(n_photos=0), '[data-testid=empty-state]'),
                State('loading', photos_held(fail=False), None),
                State('failed', photos_held(fail=True), '[data-testid=error-state]', None, True),
                State(
                    'refused',
                    refusing(404, 'This link is not available. Ask the person who sent it.'),
                    refusal,
                    refusals=(404,),
                ),
                State(
                    'expired',
                    refusing(410, 'This link ended on December 31, 2026. Ask Sam for a new one.'),
                    refusal,
                    refusals=(410,),
                ),
                State('viewer', served(), photo, view_photo),
            ),
        ),
        View('share-link-no-key', '/s', (State('full', served(), '[data-testid=link-no-key]'),)),
        View(
            'share-link-slug',
            slug_path,
            (
                State('full', served(), photo),
                State('password', served(needs_password=True), password),
                State('password-locked', locked, password, wrong_password, True),
                State(
                    'adding-name',
                    served(
                        allow_upload=True, upload_files_left=188, upload_bytes_left=2_000_000_000
                    ),
                    photo,
                    adding,
                ),
                State(
                    'adding-photos',
                    served(
                        allow_upload=True,
                        guest_name='Grandma',
                        upload_files_left=188,
                        upload_bytes_left=2_000_000_000,
                    ),
                    photo,
                    adding,
                ),
            ),
        ),
        View(
            'share-link-visit',
            visit_path,
            (
                State('full', served(), photo),
                State('zip-ready', served(), photo, clicking_through(zip_ready)),
                State(
                    'no-downloads',
                    served(allow_download=False),
                    gallery,
                ),
                State(
                    'gone',
                    refusing(404, 'Open the link you were sent again.', resume=True),
                    refusal,
                    refusals=(404,),
                ),
            ),
        ),
    ]
