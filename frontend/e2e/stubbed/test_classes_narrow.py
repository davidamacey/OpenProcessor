"""The class registry at 430 px: the table stacks (one block per class) instead of running past
its card, so Validated, Items and the row menu are all reachable without a sideways scroll. At
desktop width it stays a table with every column in view. Measured in a real browser.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_paint


CLASSES = [
    {
        'class_id': i,
        'class_name': f'class_{i:02d}',
        'group': 'unknown',
        'hotkey_letter': None,
        'sample_count': i,
        'validated_count': 0,
        'deprecated': False,
    }
    for i in range(1, 42)
]

EMPTY_PROPOSALS = {
    'total_pending': 0,
    'without_term': 0,
    'top_terms': [],
    'flagged_terms': [],
    'term_rules': None,
}


def _open(stub, page, app_url, width):
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on('GET', r'/review/new_class_proposals/summary(\?|$)', EMPTY_PROPOSALS)
    stub.on('GET', r'/test_holdout/stats(\?|$)', {'total': 0, 'by_class': []})
    page.set_viewport_size({'width': width, 'height': 900})
    page.goto(f'{app_url}/p/default/classes')
    page.get_by_test_id('class-row-1').wait_for(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)


def _inside_viewport(page, locator) -> bool:
    box = locator.bounding_box()
    width = page.viewport_size['width']
    return box is not None and box['x'] >= 0 and box['x'] + box['width'] <= width


def test_430_rows_stack_and_every_act_is_reachable(stub, page, app_url):
    _open(stub, page, app_url, 430)
    assert page.evaluate(
        'document.documentElement.scrollWidth <= document.documentElement.clientWidth'
    ), 'the page scrolls sideways'
    row = page.get_by_test_id('class-row-1')
    menu = row.get_by_role('button', name='More actions for class_01')
    assert _inside_viewport(page, menu)
    assert _inside_viewport(page, row.get_by_test_id('item-count'))
    # The column labels are drawn by CSS (data-label), so they are asserted on the cells.
    assert row.locator('td[data-label="Validated"]').is_visible()
    assert row.locator('td[data-label="Objects"]').is_visible()
    last = page.get_by_test_id('class-row-41')
    last.scroll_into_view_if_needed()
    assert _inside_viewport(page, last.get_by_role('button', name='More actions for class_41'))


def test_1440_stays_a_table_with_every_column_in_view(stub, page, app_url):
    _open(stub, page, app_url, 1440)
    for name in ('Name', 'Group', 'Hotkey', 'Validated', 'Objects', 'Added', 'Actions'):
        header = page.get_by_role('columnheader', name=name)
        assert header.is_visible(), name
        assert _inside_viewport(page, header), name
