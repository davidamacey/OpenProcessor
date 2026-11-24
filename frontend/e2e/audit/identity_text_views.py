"""Views of text on objects (lane PT-F), served from the stubbed tests of its screens
(`stubbed/test_identity_text.py`). Only this area's own reads are held or failed in `loading` and
`failed`, so the shell mounts first. `build()` is called by `states.all_views()`; it imports
`states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


OWN_READS = r'/identity_text/|/crops$'


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load, degraded = states.State, states.View, states.load, states.degraded
    screens = load('test_identity_text')
    wire = load('fixtures.wire')
    base = '/p/default/identity_text'

    def served(**kw: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            screens.serve(stub, **kw)

        return run

    def many_groups() -> dict[str, Any]:
        groups = [
            wire.identity_text_group(f'AB{n:04d}XYZ', 200 - n, f'crop-{n}') for n in range(40)
        ]
        return wire.identity_text_groups(
            groups, total=10_000, total_capped=True, next_cursor='page-2'
        )

    def many_photos(query: dict[str, list[str]]) -> dict[str, Any]:
        return screens.photos_page(
            *(f'crop-{n}' for n in range(60)), total=10_000, next_cursor='page-2'
        )

    def search(text: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id('text-search-input').fill(text)
            page.get_by_test_id('text-search-submit').click()

        return run

    def with_loading_and_failed(
        serve: Any, ready: str | None, *extra: Any, reveal: Any = None
    ) -> tuple[Any, ...]:
        return (
            State('full', serve, ready, reveal),
            *extra,
            State('loading', degraded(serve, fail=False, only=OWN_READS), reveal=reveal),
            State(
                'failed',
                degraded(serve, fail=True, only=OWN_READS),
                reveal=reveal,
                expects_failures=True,
            ),
        )

    card = '[data-testid=group-card]'
    tile = '[data-testid=photo-tile]'
    group_url = f'{base}/group?same_text_as=crop-a%3Ab2'
    no_groups = wire.identity_text_groups([])

    return [
        View(
            'identity-text-groups',
            base,
            with_loading_and_failed(
                served(),
                card,
                State('empty', served(groups=no_groups), '[data-testid=empty-state]'),
                State('many', served(groups=many_groups()), card),
            ),
        ),
        View(
            'identity-text-off',
            base,
            (
                State(
                    'full',
                    served(
                        policy=wire.identity_text_off(),
                        groups=wire.identity_text_groups([], effective_mode='off'),
                    ),
                    '[data-testid=identity-text-open-privacy]',
                ),
            ),
        ),
        View(
            'identity-text-group',
            group_url,
            with_loading_and_failed(
                served(),
                tile,
                State(
                    'empty',
                    served(photos=lambda _q: screens.photos_page()),
                    '[data-testid=empty-state]',
                ),
                State('many', served(photos=many_photos), tile),
            ),
        ),
        View(
            'identity-text-search',
            f'{base}/search',
            (
                State('full', served(), '[data-testid=text-search-input]'),
                State(
                    'full-results',
                    served(),
                    '[data-testid=text-search-input]',
                    lambda page: (search('AB01')(page), page.locator(tile).first.wait_for()),
                ),
                State(
                    'empty',
                    served(),
                    '[data-testid=text-search-input]',
                    lambda page: (
                        search('NOTHING')(page),
                        page.get_by_test_id('empty-state').wait_for(),
                    ),
                ),
                State(
                    'loading',
                    degraded(served(), fail=False, only=r'/crops$'),
                    '[data-testid=text-search-input]',
                    lambda page: (
                        search('AB01')(page),
                        page.get_by_test_id('photos-loading').wait_for(),
                    ),
                ),
                State(
                    'failed',
                    degraded(served(), fail=True, only=r'/crops$'),
                    '[data-testid=text-search-input]',
                    lambda page: (
                        search('AB01')(page),
                        page.get_by_test_id('error-state').wait_for(),
                    ),
                    expects_failures=True,
                ),
            ),
        ),
        View(
            'identity-text-privacy',
            f'{base}/privacy',
            with_loading_and_failed(served(), '[data-testid=privacy-mode]'),
        ),
        View(
            'identity-text-privacy-ceiling',
            f'{base}/privacy',
            (
                State(
                    'full',
                    served(
                        policy=wire.identity_text_policy(
                            mode='off', ceiling='off', effective_mode='off'
                        )
                    ),
                    '[data-testid=privacy-mode]',
                ),
            ),
        ),
    ]
