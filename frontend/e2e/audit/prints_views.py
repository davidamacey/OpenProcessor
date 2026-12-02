"""Views of the print screens (lane F12a), on `library/prints_stub.py`: the list, the create dialog
and the page editor with its photo, crop, layout and removal dialogs. `build()` is called by
`states.all_views()`; it imports `states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    prints = load('library.prints_stub')
    places = load('library.stub_places_search')

    def served(**kw: Any) -> Callable[[Any], None]:
        return lambda stub: prints.serve_prints(stub, **kw)

    def held(reads: str, *, fail: bool, **kw: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            prints.serve_prints(stub, **kw)
            places.hold(stub, reads, fail=fail)

        return run

    def emptied(stub: Any) -> None:
        prints.serve_prints(stub, prints.default_prints(n=0))

    card = '[data-testid=print-card]'
    list_reads = r'/library/prints$'
    list_states = (
        State('full', served(), card),
        State('empty', emptied, '[data-testid=empty-state]'),
        State('loading', held(list_reads, fail=False), '[data-testid=collections-loading]'),
        State('failed', held(list_reads, fail=True), '[data-testid=error-state]'),
        State('many', served(n=48), card),
    )

    def press(test_id: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(test_id).first.click()
            page.locator(shows).first.wait_for(state='visible', timeout=states.STEP_TIMEOUT_MS)

        return run

    def pick(kind: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            press('print-new', '[data-testid=print-kind]')(page)
            page.locator(f'[data-testid=print-kind][data-kind={kind}]').click()

        return run

    dialog = '[data-testid=print-create-dialog]'
    dialog_states = (
        *(State(kind, served(), card, pick(kind)) for kind in prints_kinds(prints)),
        State(
            'choices-failed',
            held(r'/library/prints/profiles$', fail=True),
            card,
            press('print-new', f'{dialog} [data-testid=error-state]'),
            expects_failures=True,
        ),
    )

    base = '/p/holiday/library/prints'
    page_view = '[data-testid=page-view]'

    def second_spread(page: Any) -> None:
        page.get_by_test_id('editor-next').click()

    def with_stale(stub: Any) -> None:
        data = prints.serve_prints(stub)
        doc = data.docs['print-1']
        slot = doc['pages'][0]['slots'][0]
        slot.update(
            stale=True, image_id=None, thumb_url=None, ppi=None, ppi_level=None, ppi_words=None
        )
        doc['warnings'] = [
            load('fixtures.wire').library_model(
                'PrintWarning',
                code='print_slot_stale',
                sentence='A photo of this page can no longer be printed.',
                page_id=doc['pages'][0]['page_id'],
                slot_id=slot['slot_id'],
            )
        ]

    def laying_out(stub: Any) -> None:
        data = prints.serve_prints(stub)
        data.layout_script = ['laying_out'] * 50
        doc = prints.make_document('print-4', 'book', 'Lisbon 2026', data.aspects)
        data.docs['print-4'] = doc
        data.order.append('print-4')

    def layout_failed(stub: Any) -> None:
        data = prints.serve_prints(stub)
        doc = data.docs['print-1']
        doc.update(state='failed', pages=[])
        doc['warnings'] = [
            load('fixtures.wire').library_model(
                'PrintWarning',
                code='print_too_few_photos',
                sentence='Only 3 photos: a book needs at least 20.',
                page_id=None,
                slot_id=None,
            )
        ]

    def many_pages(stub: Any) -> None:
        data = prints.default_prints(n=0)
        doc = prints.make_document(
            'print-1', 'book', 'Every day of the year', data.aspects, spreads=90
        )
        data.docs['print-1'] = doc
        data.order.append('print-1')
        prints.serve_prints(stub, data)

    def conflict(stub: Any) -> None:
        data = prints.serve_prints(stub)
        data.docs['print-1']['revision'] += 1

    def save_text(page: Any) -> None:
        page.get_by_test_id('editor-next').click()
        page.get_by_test_id('text-field').first.fill('Changed')
        page.get_by_test_id('text-save').first.click()
        page.get_by_test_id('print-edit-error').wait_for(
            state='visible', timeout=states.STEP_TIMEOUT_MS
        )

    editor_states = (
        State('full', served(), page_view),
        State('spread', served(), page_view, second_spread),
        State('loading', held(r'/library/prints/print-1$', fail=False)),
        State(
            'failed',
            held(r'/library/prints/print-1$', fail=True),
            '[data-testid=error-state]',
        ),
        State('laying-out', laying_out, '[data-testid=print-laying-out]'),
        State('layout-failed', layout_failed, '[data-testid=print-layout-failed]'),
        State('stale-photo', with_stale, '[data-testid=slot-warning]'),
        State('many-pages', many_pages, page_view),
        State(
            'swap-dialog',
            served(),
            page_view,
            press('slot-swap', '[data-testid=add-photo-mark]'),
        ),
        State(
            'crop-dialog',
            served(),
            page_view,
            press('slot-crop', '[data-testid=crop-photo]'),
        ),
        State(
            'layout-dialog',
            served(),
            page_view,
            press('page-layout', '[data-testid=template-choice]'),
        ),
        State(
            'add-page-dialog',
            served(),
            page_view,
            press('page-add', '[data-testid=template-choice]'),
        ),
        State(
            'remove-dialog',
            served(),
            page_view,
            press('page-remove', '[data-testid=remove-dialog]'),
        ),
        State('changed-elsewhere', conflict, page_view, save_text, refusals=(409,)),
    )
    return [
        View('prints-list', base, list_states),
        View('prints-create-dialog', base, dialog_states),
        View('prints-editor', f'{base}/print-1', editor_states),
        View('prints-editor-calendar', f'{base}/print-2', (State('full', served(), page_view),)),
    ]


def prints_kinds(prints: Any) -> list[str]:
    """The kinds the stub's profiles serve, so every kind's form is shown."""
    return [k['kind'] for k in prints.profiles_body()['kinds']]
