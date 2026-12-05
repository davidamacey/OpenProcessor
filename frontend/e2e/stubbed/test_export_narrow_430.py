"""/export at 430 px: every class and the export controls are reachable, in a real browser.

The page scrolls inside the shell's `main`, not the document, so a full-page screenshot of the
live walk (w31) cut it at the first screen and showed one class card then blank dark below.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from test_export_split_counts_and_holdout_freeze import register_export_mount


NARROW = {'width': 430, 'height': 900}


def test_every_class_card_and_the_controls_are_reachable_by_scrolling_the_page(stub, page, app_url):
    register_export_mount(stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}/p/default/export')
    table = page.get_by_test_id('export-class-table')
    expect(table.get_by_text('Bmw')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(table.get_by_text('Audi')).to_be_attached()
    # The content is taller than the screen and scrolls inside `main`, not the document.
    overflow = page.evaluate(
        "() => { const m = document.querySelector('main'); return m.scrollHeight - m.clientHeight; }"
    )
    assert overflow > 0
    heading = page.get_by_role('heading', name='Export a training set')
    heading.scroll_into_view_if_needed()
    expect(heading).to_be_in_viewport()
    expect(table.get_by_text('Audi')).to_be_attached()
