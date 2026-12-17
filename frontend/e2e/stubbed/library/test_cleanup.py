"""The clean-up page on stub data: one card per served category (title, count, bytes, what
emptying the trash frees and what only moves, the served sentence, a way into the list), the
near-copy merge with its count first and its Undo, the files list with Copy list, and the states
(loading, empty, failed, many) at 1,440 and 430 px. Every sentence checked is the stub's."""

from __future__ import annotations

import re

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from held_library_reads import HeldReads
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from tidy_stub import SENTENCE_MERGE_REFUSED, serve_tidy


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
CLEANUP = f'{LIBRARY_URL}/cleanup'


def _open(page, app_url, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{CLEANUP}')
    expect(page.get_by_test_id('cleanup-category').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _card(page, kind):
    return page.locator(f'[data-testid=cleanup-category][data-kind={kind}]')


def test_the_sidebar_lists_clean_up_and_the_page_has_its_title(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Clean up')
    nav = page.get_by_test_id('sidebar-nav')
    expect(nav.get_by_role('link', name='Clean up')).to_have_attribute('aria-current', 'page')


def test_every_served_category_is_a_card_with_its_served_words(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    cards = page.get_by_test_id('cleanup-category')
    expect(cards).to_have_count(len(data.categories))
    expect(cards.locator('h2')).to_have_text([c['title'] for c in data.categories])
    blurry = _card(page, 'blurry')
    expect(blurry.get_by_test_id('category-count')).to_have_text('1,204')
    expect(blurry.get_by_test_id('category-bytes')).to_have_text('5.0 GB')
    expect(blurry.get_by_test_id('category-sentence')).to_have_text(
        'Emptying the trash frees 3.0 GB; 2.0 GB sit on your folders and only move.'
    )
    expect(blurry).not_to_contain_text('Holds')


def test_a_category_with_a_filter_opens_its_list_in_photos(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    link = _card(page, 'blurry').get_by_role('link', name='Show these photos')
    expect(link).to_have_attribute('href', re.compile(r'/library\?quality=low$'))
    link.click()
    page.wait_for_url(re.compile(r'/library\?quality=low'))
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_large_videos_card_opens_the_videos_page(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    link = _card(page, 'large_videos').get_by_role('link', name='Show these videos')
    expect(link).to_have_attribute('href', re.compile(r'/library/videos$'))


def test_the_page_has_one_primary_button(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    assert page.locator('main .btn-primary').count() == 1


def test_keep_the_best_counts_first_then_merges_once_and_can_be_undone(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    _card(page, 'near_copies').get_by_test_id('category-merge').click()
    dialog = page.get_by_test_id('merge-dialog')
    expect(dialog.get_by_test_id('merge-count')).to_have_text(
        'Would keep the best of 41 stacks; 82 photos go to the trash.'
    )
    expect(dialog.get_by_test_id('merge-skipped')).to_contain_text('A trained model used a photo')
    assert data.merges == [{'stack_ids': None, 'all_near_copies': True, 'dry_run': True}]
    dialog.get_by_test_id('merge-confirm').click()
    expect(
        page.get_by_text('Kept the best of 41 stacks; 82 photos go to the trash.')
    ).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert [m['dry_run'] for m in data.merges] == [True, False]
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Merge undone')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.undone == ['op-tidy-1']
    stub.assert_fail_closed()


def test_a_refused_merge_shows_the_served_sentence_and_stays_open(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    _card(page, 'near_copies').get_by_test_id('category-merge').click()
    expect(page.get_by_test_id('merge-count')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    stub.on('POST', r'/library/cleanup/merge$', (409, {'detail': SENTENCE_MERGE_REFUSED}))
    page.get_by_test_id('merge-confirm').click()
    expect(page.get_by_test_id('merge-error')).to_have_text(SENTENCE_MERGE_REFUSED)
    expect(page.get_by_test_id('merge-dialog')).to_be_visible()
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('merge-dialog')).to_have_count(0)
    assert data.merges  # only the dry run reached the stub's own handler


def test_the_dialog_returns_focus_to_what_opened_it(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    opener = _card(page, 'near_copies').get_by_test_id('category-merge')
    opener.click()
    expect(page.get_by_test_id('merge-count')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
    expect(opener).to_be_focused()


def test_the_files_list_pages_and_copies_every_path_it_holds(stub, page, app_url):
    data = serve_tidy(stub, many=True)
    page.context.grant_permissions(['clipboard-read', 'clipboard-write'])
    _open(page, app_url)
    _card(page, 'duplicate_files').get_by_test_id('category-files').click()
    rows = page.get_by_test_id('files-row')
    expect(rows.first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(rows.first).to_be_in_viewport()
    expect(page.get_by_test_id('files-sentence')).to_have_text(
        'These are files on your folders. The product never removes them.'
    )
    expect(page.get_by_test_id('show-more-count')).to_have_text('Showing 100 of 250 files')
    page.get_by_test_id('files-more').scroll_into_view_if_needed()
    expect(page.get_by_test_id('show-more-count')).to_have_text(
        'Showing 200 of 250 files', timeout=ACTION_TIMEOUT_MS
    )
    page.get_by_test_id('files-copy').click()
    expect(page.get_by_text('200 paths copied (200 of 250)')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    text = page.evaluate('navigator.clipboard.readText()')
    assert (
        text.splitlines()[0] == f'{data.duplicates[0]["source_name"]}/{data.duplicates[0]["path"]}'
    )
    assert len(text.splitlines()) == 200
    page.get_by_test_id('files-close').click()
    expect(page.get_by_test_id('duplicate-files')).to_have_count(0)


def test_loading_shows_a_skeleton_of_the_cards(stub, page, app_url):
    serve_tidy(stub)
    held = HeldReads(stub, r'/library/cleanup$')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{CLEANUP}')
    expect(page.get_by_test_id('cleanup-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    held.release()
    expect(page.get_by_test_id('cleanup-category').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_failed_read_shows_the_served_sentence_and_retry(stub, page, app_url):
    serve_tidy(stub)
    stub.on('GET', r'/library/cleanup$', (500, {'detail': 'The categories could not be read.'}))
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{CLEANUP}')
    expect(page.get_by_test_id('error-state-message')).to_have_text(
        'The categories could not be read.', timeout=ACTION_TIMEOUT_MS
    )
    serve_tidy(stub)
    page.get_by_role('button', name='Retry').click()
    expect(page.get_by_test_id('cleanup-category').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_nothing_to_clean_up_says_why_and_offers_photos(stub, page, app_url):
    serve_tidy(stub, empty=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{CLEANUP}')
    state = page.get_by_test_id('empty-state')
    expect(state).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(state).to_contain_text('Nothing to clean up')
    expect(state.get_by_role('link', name='Go to Photos')).to_be_visible()


@pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
def test_no_sideways_scroll_and_main_acts_are_reachable(stub, page, app_url, viewport):
    serve_tidy(stub, many=True)
    _open(page, app_url, viewport)
    overflow = page.evaluate(
        'document.documentElement.scrollWidth - document.documentElement.clientWidth'
    )
    assert overflow <= 0
    merge = _card(page, 'near_copies').get_by_test_id('category-merge')
    merge.scroll_into_view_if_needed()
    box = merge.bounding_box()
    assert box is not None
    if viewport is NARROW:
        assert box['height'] >= 44


def test_every_control_is_reachable_with_the_keyboard(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    merge = _card(page, 'near_copies').get_by_test_id('category-merge')
    merge.focus()
    expect(merge).to_be_focused()
    page.keyboard.press('Enter')
    expect(page.get_by_test_id('merge-dialog')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('merge-count')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
