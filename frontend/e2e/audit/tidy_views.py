"""Views of the tidy and in-and-out screens (lane F9b), on `library/tidy_stub.py`: Clean up (the
categories, the merge dialog, the files list, the moved-aside files), Rules (the list, the editor,
the runs), Imports, and the library settings sections for the quarantine and the readable folder
tree. Each view has its full, empty, loading and failed states where it has them; "many" is the
long lists. `build()` is called by `states.all_views()`; it imports `states` at call time because
`states` imports this module.
"""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable
from typing import Any


STEP_TIMEOUT_MS = 15_000
SLUG_URL = '/p/holiday/library'


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    stub_mod = load('library.tidy_stub')

    def served(*, hold: str | None = None, fail: bool = False, **kw: Any) -> Callable[[Any], None]:
        """The tidy stub, with the reads matching `hold` waiting forever or failing."""

        def run(stub: Any) -> None:
            stub_mod.serve_tidy(stub, **kw)
            if hold:
                pattern = re.compile(hold)

                def handle(route: Any) -> None:
                    if not pattern.search(route.request.url):
                        route.fallback()
                    elif fail:
                        route.fulfill(
                            status=500,
                            content_type='application/json',
                            body=json.dumps({'detail': 'The list could not be read. Try again.'}),
                        )

                stub.page.route(f'**{stub.api_prefix}/**', handle)

        return run

    def press(testid: str, shows: str, nth: int = 0) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(testid).nth(nth).click()
            page.locator(shows).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

        return run

    def merge(page: Any) -> None:
        page.locator('[data-kind=near_copies]').get_by_test_id('category-merge').click()
        page.get_by_test_id('merge-count').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def files(page: Any) -> None:
        page.locator('[data-kind=duplicate_files]').get_by_test_id('category-files').click()
        page.get_by_test_id('files-row').first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def new_rule(page: Any) -> None:
        page.get_by_test_id('rule-new').click()
        page.get_by_test_id('rule-editor').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def rule_preview(page: Any) -> None:
        new_rule(page)
        page.get_by_test_id('rule-title').fill('Favorites to Family')
        page.get_by_test_id('rule-action-kind').first.select_option('set_favourite')
        page.get_by_test_id('rule-preview').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def refused_merge(stub: Any) -> None:
        stub_mod.serve_tidy(stub)

        def refuse(request: Any, _match: Any) -> Any:
            if request.post_data_json['dry_run']:
                return {
                    'dry_run': True,
                    'n_photos': 123,
                    'changes': {},
                    'op_id': None,
                    'job_id': None,
                    'n_stacks': 41,
                    'n_trashed': 82,
                    'n_skipped': 0,
                    'capped': False,
                    'skipped': [],
                    'sentence': 'Would keep the best of 41 stacks; 82 photos go to the trash.',
                }
            return (409, {'detail': stub_mod.SENTENCE_MERGE_REFUSED})

        stub.on('POST', r'/library/cleanup/merge$', refuse)

    def confirm_merge(page: Any) -> None:
        merge(page)
        page.get_by_test_id('merge-confirm').click()
        page.get_by_test_id('merge-error').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def zip_dialog(page: Any) -> None:
        page.get_by_test_id('select-month').first.click()
        page.get_by_test_id('bulk-more').click()
        page.get_by_test_id('bulk-zip').click()
        page.get_by_test_id('zip-start').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def zip_started(page: Any) -> None:
        zip_dialog(page)
        page.get_by_test_id('zip-start').click()
        page.get_by_test_id('zip-download').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def read_only_folder(stub: Any) -> None:
        data = stub_mod.serve_tidy(stub, quarantine=False)
        data.quarantine['read_only'] = True

    def turn_on_quarantine(page: Any) -> None:
        page.get_by_test_id('setting-quarantine').check()
        page.get_by_test_id('settings-error').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    cards = '[data-testid=cleanup-category]'
    rows = '[data-testid=rule-row]'
    cleanup_reads = r'/library/cleanup$'
    rules_reads = r'/library/automations(\?|$)'
    imports_reads = r'/library/imports(\?|$)'

    def failed_states(ready: str, reads: str, **empty: Any) -> tuple[Any, ...]:
        out = [
            State('full', served(), ready),
            State('loading', served(hold=reads), None),
            State(
                'failed',
                served(hold=reads, fail=True),
                '[data-testid=error-state]',
                expects_failures=True,
            ),
        ]
        if empty:
            out.insert(1, State('empty', served(**empty), '[data-testid=empty-state]'))
        return tuple(out)

    return [
        View(
            'library-cleanup',
            f'{SLUG_URL}/cleanup',
            (
                *failed_states(cards, cleanup_reads, empty=True),
                State('many', served(many=True), cards),
                State('no-quarantine', served(quarantine=False), cards),
                State('merge', served(), cards, merge),
                State('merge-refused', refused_merge, cards, confirm_merge, expects_failures=True),
                State('files', served(many=True), cards, files),
            ),
        ),
        View(
            'library-rules',
            f'{SLUG_URL}/rules',
            (
                *failed_states(rows, rules_reads, no_rules=True),
                State('editor', served(), rows, new_rule),
                State('editor-preview', served(), rows, rule_preview),
                State('runs', served(), rows, press('rule-runs', '[data-testid=run-row]')),
            ),
        ),
        View(
            'library-settings-tidy',
            f'{SLUG_URL}/settings',
            (
                State('full', served(), '[data-testid=setting-quarantine]'),
                State('off', served(quarantine=False), '[data-testid=setting-quarantine]'),
                State(
                    'refused',
                    read_only_folder,
                    '[data-testid=setting-quarantine]',
                    turn_on_quarantine,
                    expects_failures=True,
                ),
            ),
        ),
        View(
            'library-photos-zip',
            SLUG_URL,
            (
                State('dialog', served(), '[data-testid=photo-tile]', zip_dialog),
                State('started', served(), '[data-testid=photo-tile]', zip_started),
            ),
        ),
        View(
            'library-imports',
            f'{SLUG_URL}/imports',
            (
                *failed_states('[data-testid=import-row]', imports_reads, no_imports=True),
                State('many', served(many=True), '[data-testid=import-row]'),
            ),
        ),
    ]
