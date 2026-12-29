"""The stack and culling screens on stub data: the stack size on a Photos tile, the stack and
quality switches of the Photos list, the stack list and one stack (reasons, making another photo
the top, keeping the top, breaking the stack, the duplicate dialog), and culling (counts,
suggestions with their values, the counted apply with Undo, the profile drawer, the hide-low-
quality setting). Every sentence checked here is the stub's served one."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import reach_end, wait_for_url_state
from playwright.sync_api import expect
from stacks_stub import serve_stacks
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
STACKS_URL = f'{LIBRARY_URL}/stacks'
CULLING_URL = f'{STACKS_URL}/culling'
AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _open(page, app_url, path, ready, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _writes(stub):
    return [(m, p.split('/library/')[-1], b) for m, p, b in stub.calls]


# --- the Photos list: the badge and the two terms ---------------------------------------------


def test_a_stacked_tile_shows_its_served_size_once(stub, page, app_url):
    data = serve_stacks(stub)
    _open(page, app_url, LIBRARY_URL, 'photo-tile')
    badges = page.get_by_test_id('stack-badge')
    expect(badges.first).to_be_visible()
    assert badges.count() > 0
    expect(badges.first).to_have_attribute('title', re.compile(r'^Stack of \d+ photos$'))
    # The served `stack` badge has no registry icon, so no tile draws a second one.
    assert page.locator('[data-badge=stack]').count() == badges.count()
    assert data.stacks


def test_the_photos_list_asks_for_stacks_and_quality_by_the_address(stub, page, app_url):
    serve_stacks(stub)
    _open(page, app_url, LIBRARY_URL, 'photo-tile')
    bar = page.get_by_test_id('library-filter-bar')
    expect(bar.get_by_role('radio', name='Collapsed')).to_be_checked()
    with page.expect_request(
        lambda r: '/timeline/buckets' in r.url and 'collapse_stacks=false' in r.url
    ):
        bar.get_by_role('radio', name='Open').click()
    wait_for_url_state(page, has=['collapse_stacks=false'])
    with page.expect_request(lambda r: '/timeline/buckets' in r.url and 'quality=low' in r.url):
        bar.get_by_role('radio', name='Low quality', exact=True).click()
    wait_for_url_state(page, has=['quality=low'])
    bar.get_by_role('radio', name='Default').click()
    page.wait_for_function("() => !location.search.includes('quality')")
    bar.get_by_role('radio', name='Collapsed').click()
    page.wait_for_function("() => !location.search.includes('collapse_stacks')")


def test_a_list_that_does_not_read_the_terms_does_not_show_them(stub, page, app_url):
    serve_stacks(stub)
    _open(page, app_url, f'{LIBRARY_URL}/hidden', 'photo-tile')
    expect(page.get_by_role('radio', name='Collapsed')).to_have_count(0)
    # A filler that draws nothing leaves no empty toolbar behind.
    expect(page.get_by_test_id('library-filter-bar')).to_be_hidden()


def test_the_sidebar_has_a_curate_group_with_stacks(stub, page, app_url):
    serve_stacks(stub)
    _open(page, app_url, LIBRARY_URL, 'photo-tile')
    nav = page.get_by_role('navigation', name=re.compile('library', re.I)).first
    expect(nav.get_by_text('Curate', exact=True)).to_be_visible()
    nav.get_by_role('link', name='Stacks').click()
    expect(page).to_have_url(re.compile(r'/library/stacks$'))
    expect(page.get_by_role('heading', level=1)).to_have_text('Stacks')


# --- the list of stacks -----------------------------------------------------------------------


def test_stacks_are_listed_with_the_served_size_and_say_only_when_you_chose_the_top(
    stub, page, app_url
):
    data = serve_stacks(stub)
    data.first().top_source = 'human'
    _open(page, app_url, STACKS_URL, 'stack-card')
    expect(page.get_by_text('12 stacks').first).to_be_visible()
    cards = page.get_by_test_id('stack-card')
    expect(cards).to_have_count(12)
    expect(cards.first).to_contain_text('3 photos')
    expect(cards.first).to_contain_text('Top photo chosen by you')
    expect(cards.nth(1)).not_to_contain_text('Top photo chosen')


def test_each_stack_card_says_the_served_reason(stub, page, app_url):
    data = serve_stacks(stub)
    edited = data.first()
    edited.reason, edited.reason_label = 'edited_copy', 'Edited copy'
    _open(page, app_url, STACKS_URL, 'stack-card')
    cards = page.get_by_test_id('stack-card')
    expect(cards.first.get_by_test_id('stack-reason')).to_have_text('Edited copy')
    expect(cards.nth(1).get_by_test_id('stack-reason')).to_have_text('Near copies')


def test_more_stacks_are_read_by_cursor(stub, page, app_url):
    serve_stacks(stub, n_stacks=75)
    _open(page, app_url, STACKS_URL, 'stack-card')
    expect(page.get_by_test_id('show-more-count')).to_have_text('Showing 60 of 75 stacks')
    reach_end(page, page.get_by_role('feed', name='Stacks'), 75)
    expect(page.get_by_test_id('load-more')).to_have_count(0)


def test_no_stacks_says_why_and_offers_the_one_next_step(stub, page, app_url):
    data = serve_stacks(stub, n_stacks=0)
    _open(page, app_url, STACKS_URL, 'empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No stacks yet')
    with page.expect_request(lambda r: r.url.endswith('/near_duplicates/runs')):
        page.get_by_role('button', name='Find near copies').click()
    page.wait_for_function('() => true')
    assert data.runs == 1


def test_the_stack_list_failure_is_the_served_sentence_with_a_retry(stub, page, app_url):
    serve_stacks(stub)
    stub.on('GET', r'/library/stacks(\?|$)', (500, {'detail': 'The stacks could not be read.'}))
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{STACKS_URL}')
    expect(page.get_by_test_id('error-state-message')).to_contain_text(
        'The stacks could not be read.'
    )
    expect(page.get_by_role('button', name='Retry')).to_be_visible()


# --- one stack --------------------------------------------------------------------------------


def _open_first(stub, page, app_url, **kw):
    data = serve_stacks(stub, **kw)
    _open(page, app_url, f'{STACKS_URL}/{data.first().group_id}', 'stack-member')
    return data


def test_a_stack_shows_its_members_best_first_with_the_served_reasons(stub, page, app_url):
    _open_first(stub, page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Stack of 3 photos')
    members = page.get_by_test_id('stack-member')
    expect(members).to_have_count(3)
    expect(members.first).to_contain_text('Top')
    expect(members.first).to_contain_text('No. 1 of 3')
    expect(members.first).not_to_contain_text('Score')
    expect(page.get_by_test_id('keep-top')).to_have_text('Keep the top, trash 2 other photos')
    expect(members.nth(1).get_by_test_id('reasons')).to_contain_text('Sharper faces')
    assert members.first.get_by_test_id('make-top').count() == 0
    expect(members.nth(1).get_by_test_id('make-top')).to_have_attribute(
        'aria-label', 'Make this the top, photo 2 of 3'
    )


def test_a_stack_says_the_served_reason_it_was_made(stub, page, app_url):
    data = serve_stacks(stub)
    data.first().reason, data.first().reason_label = 'edited_copy', 'Edited copy'
    _open(page, app_url, f'{STACKS_URL}/{data.first().group_id}', 'stack-member')
    expect(page.get_by_test_id('stack-screen')).to_contain_text('Edited copy.')


def test_making_another_photo_the_top_is_written_against_the_revision(stub, page, app_url):
    data = _open_first(stub, page, app_url)
    row = data.first()
    second = row.members[1]
    with page.expect_request(lambda r: r.url.endswith('/top') and r.method == 'POST') as sent:
        page.get_by_test_id('make-top').first.click()
    assert json.loads(sent.value.post_data) == {'image_id': second, 'expected_revision': 1}
    expect(page.get_by_test_id('stack-member').first).to_have_attribute('data-top', 'true')
    expect(page.get_by_text('Top photo chosen by you').first).to_be_visible()


def test_a_stale_top_change_says_why_and_shows_the_stack_again(stub, page, app_url):
    data = _open_first(stub, page, app_url)
    data.first().revision = 5
    page.get_by_test_id('make-top').first.click()
    expect(page.get_by_text('This stack was changed since you opened it.').first).to_be_visible()


def test_keeping_the_top_trashes_the_rest_with_the_served_count_and_undo(stub, page, app_url):
    data = _open_first(stub, page, app_url)
    gid = data.first().group_id
    with page.expect_request(lambda r: r.url.endswith('/keep_top')) as sent:
        page.get_by_test_id('keep-top').click()
    assert json.loads(sent.value.post_data) == {'dry_run': False, 'image_id': None}
    expect(page).to_have_url(re.compile(r'/library/stacks$'))
    toast = page.get_by_text('2 photos moved to trash, the top photo kept')
    expect(toast).to_be_visible()
    page.get_by_test_id('toast-action').click()
    page.wait_for_function('() => document.querySelector("[data-testid=toast-action]") === null')
    assert data.undone == ['op-stack-1']
    # An Undo brings the person back to the stack they got back.
    expect(page).to_have_url(re.compile(gid + r'$'))
    expect(page.get_by_test_id('stack-member')).to_have_count(3)


def test_breaking_a_stack_takes_it_off_the_list_and_can_be_undone(stub, page, app_url):
    data = _open_first(stub, page, app_url)
    gid = data.first().group_id
    with page.expect_request(lambda r: r.method == 'DELETE'):
        page.get_by_test_id('break-stack').click()
    expect(page).to_have_url(re.compile(r'/library/stacks$'))
    expect(page.get_by_text('Stack broken apart, 3 photos are no longer stacked')).to_be_visible()
    page.get_by_test_id('toast-action').click()
    page.wait_for_function('() => document.querySelector("[data-testid=toast-action]") === null')
    assert data.undone == ['op-stack-1']
    # An Undo brings the person back to the stack they got back.
    expect(page).to_have_url(re.compile(gid + r'$'))
    expect(page.get_by_test_id('stack-member')).to_have_count(3)


def test_changing_what_is_in_a_stack_opens_the_duplicate_dialog(stub, page, app_url):
    _open_first(stub, page, app_url)
    page.get_by_test_id('change-members').click()
    modal = page.get_by_test_id('near-dup-group-modal')
    expect(modal).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(modal.get_by_test_id('near-dup-member')).to_have_count(3)
    page.keyboard.press('Escape')
    expect(modal).to_have_count(0)
    expect(page.get_by_test_id('change-members')).to_be_focused()


def test_a_stack_that_is_gone_says_so(stub, page, app_url):
    serve_stacks(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{STACKS_URL}/2c8f4b06-7a1e-4d52-9f0a-6a1d0b7cffff')
    expect(page.get_by_test_id('error-state-message')).to_contain_text(
        'This stack was not found. It may have been broken apart.'
    )


# --- culling ----------------------------------------------------------------------------------


def test_a_page_of_suggestions_with_more_behind_it_counts_as_at_least_that_many(
    stub, page, app_url
):
    # 150 suggestions, the first page holds 100: the counts are the page's, so they read "N+".
    _open_culling(stub, page, app_url, n_suggestions=150)
    counts = page.get_by_test_id('culling-counts')
    expect(counts).to_contain_text(re.compile(r'\d+\+ suggested picks'))
    expect(counts).to_contain_text(re.compile(r'\d+\+ suggested rejects'))


def test_a_count_of_zero_carries_no_cap_marker_while_the_other_count_does(stub, page, app_url):
    # The first 100 suggestions are all rejects and more follow: "100+" rejects, but "0" picks, not "0+".
    _open_culling(stub, page, app_url, n_suggestions=150, rejects_first=100)
    counts = page.get_by_test_id('culling-counts')
    expect(counts).to_contain_text('100+ suggested rejects')
    expect(counts).to_contain_text(re.compile(r'(?<![\d+])0 suggested picks'))
    expect(counts).not_to_contain_text('0+ suggested picks')


def test_culling_shows_the_served_counts_and_a_plain_reason_for_each_suggestion(
    stub, page, app_url
):
    _open_culling(stub, page, app_url)
    counts = page.get_by_test_id('culling-counts')
    expect(counts).to_contain_text('3 suggested picks')
    expect(counts).to_contain_text('6 suggested rejects')
    expect(counts).to_contain_text('9,000 with no suggestion')
    reject = page.locator('[data-suggest=reject]').first
    expect(reject).to_contain_text('Suggested reject')
    expect(reject.get_by_test_id('culling-reasons')).to_contain_text(
        'Blurry: it is less sharp than your culling limit allows'
    )
    expect(reject.get_by_test_id('culling-reasons')).not_to_contain_text('0.13')
    pick = page.locator('[data-suggest=pick]').first
    expect(pick.get_by_test_id('culling-reasons')).to_contain_text('Sharpest of its stack')


def _open_culling(stub, page, app_url, viewport=DESKTOP, **kw):
    data = serve_stacks(stub, **kw)
    _open(page, app_url, CULLING_URL, 'culling-suggestion', viewport)
    return data


def test_apply_counts_first_then_writes_once_and_can_be_undone(stub, page, app_url):
    data = _open_culling(stub, page, app_url)
    page.get_by_role('radio', name='Rejects only').click()
    expect(page.get_by_test_id('culling-apply')).to_have_text('Mark 6 suggestions')
    page.get_by_test_id('culling-apply').click()
    expect(page.get_by_test_id('culling-preview')).to_contain_text('This marks 6 photos')
    assert data.applied == []
    with page.expect_request(
        lambda r: r.url.endswith('/culling/apply') and not json.loads(r.post_data)['dry_run']
    ) as sent:
        page.get_by_test_id('culling-confirm').click()
    body = json.loads(sent.value.post_data)
    assert body['accept'] == 'reject' and body['dry_run'] is False
    expect(page.get_by_text('6 photos marked')).to_be_visible()
    page.get_by_test_id('toast-action').click()
    page.wait_for_function('() => document.querySelector("[data-testid=toast-action]") === null')
    assert data.undone == ['op-cull-1']


def test_changing_what_to_apply_forgets_the_count(stub, page, app_url):
    _open_culling(stub, page, app_url)
    page.get_by_test_id('culling-apply').click()
    expect(page.get_by_test_id('culling-preview')).to_be_visible()
    page.get_by_role('radio', name='Picks only').click()
    expect(page.get_by_test_id('culling-preview')).to_have_count(0)
    expect(page.get_by_test_id('culling-apply')).to_be_visible()


def test_the_profile_drawer_saves_against_its_revision(stub, page, app_url):
    data = _open_culling(stub, page, app_url)
    page.get_by_test_id('culling-settings').click()
    form = page.get_by_test_id('culling-profile')
    expect(form).to_contain_text('Photos blurrier than this are suggested as rejects.')
    expect(form.get_by_test_id('profile-save')).to_be_disabled()
    field = form.get_by_test_id('profile-thresholds-blur_max')
    field.fill('0.5')
    with page.expect_request(lambda r: r.method == 'PUT') as sent:
        form.get_by_test_id('profile-save').click()
    body = json.loads(sent.value.post_data)
    assert body['expected_revision'] == 2
    assert body['thresholds'] == {'blur_max': 0.5, 'duplicate_of_top': True}
    expect(page.get_by_test_id('culling-profile')).to_have_count(0)
    assert data.profile['revision'] == 3


def test_a_stale_profile_save_shows_the_served_sentence_and_keeps_the_drawer(stub, page, app_url):
    data = _open_culling(stub, page, app_url)
    data.profile['revision'] = 9
    page.get_by_test_id('culling-settings').click()
    form = page.get_by_test_id('culling-profile')
    form.get_by_test_id('profile-weights-exposure').fill('0.7')
    form.get_by_test_id('profile-save').click()
    expect(form.get_by_test_id('profile-error')).to_contain_text(
        'The culling settings were changed since you opened them.'
    )


def test_the_hide_low_quality_switch_is_written_against_the_settings_revision(stub, page, app_url):
    data = _open_culling(stub, page, app_url)
    switch = page.get_by_test_id('hide-low-quality-switch')
    expect(switch).not_to_be_checked()
    expect(page.get_by_label('Hide low-quality photos')).to_have_count(1)
    expect(page.get_by_test_id('hide-low-quality')).not_to_contain_text('blur limit')
    with page.expect_request(lambda r: r.method == 'PATCH') as sent:
        switch.check()
    assert json.loads(sent.value.post_data) == {'hide_low_quality': True, 'expected_revision': 4}
    expect(switch).to_be_checked()
    assert data.settings['hide_low_quality'] is True


def test_nothing_to_cull_says_why(stub, page, app_url):
    serve_stacks(stub, n_suggestions=0)
    _open(page, app_url, CULLING_URL, 'empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('Nothing to cull')
    expect(page.get_by_test_id('culling-apply')).to_be_disabled()


def test_culling_failure_is_the_served_sentence(stub, page, app_url):
    serve_stacks(stub)
    stub.on(
        'GET',
        r'/library/culling/suggestions(\?|$)',
        (500, {'detail': 'The suggestions could not be read.'}),
    )
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{CULLING_URL}')
    expect(page.get_by_test_id('error-state-message')).to_contain_text(
        'The suggestions could not be read.', timeout=ACTION_TIMEOUT_MS
    )


# --- both widths ------------------------------------------------------------------------------


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize(
    ('which', 'ready'),
    [
        ('', 'stack-card'),
        ('/culling', 'culling-suggestion'),
        ('/first', 'stack-member'),
        ('/photos', 'photo-tile'),
    ],
)
def test_every_screen_fits_the_width_and_has_no_axe_violations(
    stub, page, app_url, width, which, ready
):
    data = serve_stacks(stub)
    path = {
        '/first': f'{STACKS_URL}/{data.first().group_id}',
        '/photos': LIBRARY_URL,
    }.get(which, f'{STACKS_URL}{which}')
    _open(page, app_url, path, ready, {'width': width, 'height': 900})
    page.wait_for_load_state('networkidle')
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        f'{v["id"]} ({v["impact"]}): {[n["target"] for n in v["nodes"]][:3]}'
        for v in result['violations']
        if v['impact'] in ('serious', 'critical')
    ]
    assert found == []
