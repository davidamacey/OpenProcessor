"""Views of the recipient's sharing screens of chapter 15 (lane F15b), on
`stubbed/sharing/recipient_stub.py`: Shared with me, a shared album (as a viewer, a contributor and
an editor, with its viewer, activity, contribute dialog and select and arrange modes) and a
partner's library. Each screen has its loading, empty, failed and full states; panels and dialogs are
states of their screen, shown by a reveal. `build()` is called by `states.all_views()`; it imports
`states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load, degraded = states.State, states.View, states.load, states.degraded
    stub_mod = load('sharing.recipient_stub')
    wire = load('fixtures.wire')

    def served(**scenario: Any) -> Callable[[Any], None]:
        return lambda stub: stub_mod.serve_recipient(stub, **scenario)

    def empty_lists(stub: Any) -> None:
        stub_mod.serve_recipient(stub)
        stub.on(
            'GET',
            r'/shared$',
            {'albums': [], 'sentence': 'Nobody has shared an album with you yet.'},
        )
        stub.on('GET', r'/shared/partners$', {'partners': [], 'sentence': None})

    def many_albums(stub: Any) -> None:
        recipient = stub_mod.serve_recipient(stub)
        albums = [
            {**recipient.album, 'share_id': f'share-{i}', 'owner_name': f'Owner {i % 4}'}
            for i in range(24)
        ]
        stub.on('GET', r'/shared$', {'albums': albums, 'sentence': None})

    def no_photos(stub: Any) -> None:
        recipient = stub_mod.serve_recipient(stub, role='editor', n_photos=0)
        recipient.album['photo_count'] = 0

    def with_activity(stub: Any) -> None:
        recipient = stub_mod.serve_recipient(stub)
        recipient.activity.extend(
            wire.library_model(
                'ShareActivityItem', activity_id=f'a{i}', body=f'Comment {i}', can_delete=i == 0
            )
            for i in range(4)
        )

    def click(test_id: str, then: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(test_id).first.click()
            page.locator(then).first.wait_for(state='visible', timeout=states.STEP_TIMEOUT_MS)

        return run

    def contribute_device(page: Any) -> None:
        click('add-photos', '[data-testid=contribute-dialog]')(page)
        click('contribute-device', '[data-testid=contribute-choose]')(page)

    def select_mode(page: Any) -> None:
        click('select-photos', '[data-testid=select-bar]')(page)

    # Only the sharing reads are held or refused: the session and the project list still answer.
    SHARED = r'/shared(/|$)'
    album = f'/shared/albums/{stub_mod.SHARE_ID}'
    partner = f'/shared/partners/{stub_mod.PARTNER_ID}'
    tiles = '[data-testid=shared-tile]'
    shared_ready = '[data-testid=shared-album]'
    month = '[data-testid=partner-month]'

    return [
        View(
            'shared-with-me',
            '/shared',
            (
                State('full', served(), shared_ready),
                State('empty', empty_lists, '[data-testid=empty-state]'),
                State('loading', degraded(served(), fail=False, only=SHARED)),
                State(
                    'failed',
                    degraded(served(), fail=True, only=SHARED),
                    '[data-testid=error-state]',
                ),
                State('many', many_albums, shared_ready),
            ),
        ),
        View(
            'shared-album',
            album,
            (
                State('full', served(), tiles),
                State('viewer-role', served(role='viewer'), tiles),
                State('editor', served(role='editor'), tiles),
                State('empty', no_photos, '[data-testid=empty-state]'),
                State('loading', degraded(served(), fail=False, only=SHARED)),
                State(
                    'failed',
                    degraded(served(), fail=True, only=SHARED),
                    '[data-testid=error-state]',
                ),
                State(
                    'many',
                    served(n_photos=40, can_remove=True),
                    tiles,
                ),
                State(
                    'photo-open',
                    served(),
                    tiles,
                    click('shared-photo', '[data-testid=viewer-facts]'),
                ),
                State(
                    'activity-open',
                    with_activity,
                    tiles,
                    click('open-activity', '[data-testid=activity-panel]'),
                ),
                State(
                    'comments-off',
                    served(comments_enabled=False),
                    tiles,
                    click('open-activity', '[data-testid=comments-off]'),
                ),
                State(
                    'contribute-choose',
                    served(),
                    tiles,
                    click('add-photos', '[data-testid=contribute-dialog]'),
                ),
                State('contribute-device', served(), tiles, contribute_device),
                State('select-mode', served(role='editor', can_remove=True), tiles, select_mode),
                State(
                    'arrange-mode',
                    served(role='editor'),
                    tiles,
                    click('arrange-photos', '[data-testid=move-later]'),
                ),
                State(
                    'edit-dialog',
                    served(role='editor'),
                    tiles,
                    click('edit-album', '[data-testid=album-edit]'),
                ),
            ),
        ),
        View(
            'shared-partner',
            partner,
            (
                State('full', served(), month),
                State('loading', degraded(served(), fail=False, only=SHARED)),
                State(
                    'failed',
                    degraded(served(), fail=True, only=SHARED),
                    '[data-testid=error-state]',
                ),
                State(
                    'photo-open',
                    served(),
                    month,
                    click('shared-photo', '[data-testid=viewer-facts]'),
                ),
            ),
        ),
    ]
