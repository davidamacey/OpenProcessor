"""UX audit findings on /export and its training-set section (gate row 10, 22 November):
one primary act per state, a disabled Export that says why, plain words in the freeze dialog,
and a singular class count.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from test_export_split_counts_and_holdout_freeze import register_export_mount
from test_training_set_screen import serve as serve_training_set


REASON = 'nothing to export: 0 items are class_validated'


def _open(stub, page, app_url, status=None, holdout=None):
    serve_training_set(stub)
    register_export_mount(stub)
    if status is not None:
        stub.on('GET', r'/export/status(\?|$)', status)
    if holdout is not None:
        stub.on('GET', r'/test_holdout/stats(\?|$)', holdout)
    page.goto(f'{app_url}/p/default/export')
    expect(page.get_by_test_id('training-set-total-in')).to_contain_text(
        '3', timeout=ACTION_TIMEOUT_MS
    )


def test_only_the_export_button_is_primary_before_the_test_set_is_frozen(stub, page, app_url):
    _open(stub, page, app_url)
    expect(page.get_by_role('button', name='Freeze test set', exact=True)).to_be_visible()
    primary = page.locator('button.btn-primary:visible')
    expect(primary).to_have_count(1)
    expect(primary).to_have_text('Re-export')


def test_a_blocked_export_button_says_why_in_its_tooltip(stub, page, app_url):
    status = {
        'status': 'idle',
        'last_run': None,
        'can_export': False,
        'blocking_reasons': [REASON],
    }
    _open(stub, page, app_url, status=status)
    export = page.get_by_role('button', name='Export', exact=True)
    expect(export).to_be_disabled()
    expect(export).to_have_attribute('title', REASON)


def test_the_freeze_dialog_uses_plain_words_and_says_what_the_percent_is_of(stub, page, app_url):
    _open(stub, page, app_url)
    page.get_by_role('button', name='Freeze test set', exact=True).click()
    dialog = page.get_by_role('dialog')
    expect(dialog).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    text = dialog.inner_text()
    for jargon in ('SHA1', 'seed', 'Refreeze'):
        assert jargon not in text, (jargon, text)
    expect(dialog.get_by_test_id('freeze-percent-help')).to_be_visible()


def test_one_frozen_class_reads_as_one_class(stub, page, app_url):
    holdout = {
        'total': 5,
        'by_class': [{'key': 1, 'doc_count': 5, 'deficient': False}],
        'min_test_per_class': 5,
    }
    _open(stub, page, app_url, holdout=holdout)
    expect(page.get_by_text('5 test objects across 1 class.', exact=False)).to_be_visible()


def test_a_training_set_card_offers_no_button_that_does_nothing(stub, page, app_url):
    _open(stub, page, app_url)
    grid = page.get_by_test_id('training-set-grid-in')
    expect(grid.locator('button[data-crop-id]')).to_have_count(3)
    expect(grid.get_by_role('button', name='Show crop details')).to_have_count(0)
    expect(grid.get_by_role('button', name='Accept VLM suggestion')).to_have_count(0)
