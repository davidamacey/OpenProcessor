"""The Backup page on stub data: every state of a target in the server's own words, the facts of
a target, the restore points that load as you scroll, Back up now and Check now, the editors, the empty,
loading and failed states, at 1440 and 430 px. Pictures go to `$OP_E2E_SHOT_DIR` when it is set."""

from __future__ import annotations

import re

import pytest
from backup_stub import COPIES_UNAVAILABLE, STATES, URL, serve_backup
from fixtures.wire import session_info, user_self
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from harness.waits import wait_for_paint, wait_for_write
from playwright.sync_api import expect
from running_stub import hold_reads


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
PAGE_SIZE = 20
VIEWPORTS = pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])


def _open(page, app_url, viewport=DESKTOP, ready='backup-target'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _no_sideways_scroll(page):
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')


@VIEWPORTS
@pytest.mark.parametrize('state', list(STATES))
def test_each_state_shows_the_sentence_the_server_served(stub, page, app_url, viewport, state):
    data = serve_backup(stub, states=(state,))
    _open(page, app_url, viewport)
    card = page.get_by_test_id('backup-target')
    expect(card).to_have_attribute('data-state', state)
    expect(card.get_by_test_id('target-state')).to_contain_text(data.targets[0]['state_message'])
    expect(page.get_by_role('heading', level=1)).to_have_text('Backup')
    _no_sideways_scroll(page)
    shot(page, f'backup-{state}', widths=(viewport['width'],))
    stub.assert_fail_closed()


@VIEWPORTS
def test_a_target_shows_its_facts_includes_and_restore_points(stub, page, app_url, viewport):
    data = serve_backup(stub, n_points=3)
    _open(page, app_url, viewport)
    expect(page.get_by_test_id('target-last-good')).not_to_have_text('Not tested yet')
    expect(page.get_by_test_id('target-next')).not_to_have_text('Not scheduled')
    expect(page.get_by_test_id('target-not-included')).to_contain_text(
        data.targets[0]['not_included'][0]
    )
    expect(page.get_by_test_id('restore-point')).to_have_count(3)
    first = data.points[0]
    expect(page.get_by_test_id('restore-point').first).to_contain_text(first['summary'])
    _no_sideways_scroll(page)
    stub.assert_fail_closed()


def test_a_target_that_never_ran_says_so(stub, page, app_url):
    serve_backup(stub, states=('never_run',), n_points=0)
    _open(page, app_url)
    expect(page.get_by_test_id('target-last-run')).to_have_text('No backup yet')
    expect(page.get_by_test_id('target-last-good')).to_have_text('Not tested yet')
    expect(page.get_by_test_id('empty-state')).to_be_visible()
    stub.assert_fail_closed()


def _scroll_box_to_end(page):
    box = page.get_by_test_id('restore-points-box')
    for _ in range(12):
        if page.get_by_test_id('restore-points-total').count():
            return
        box.evaluate('el => { el.scrollTop = el.scrollHeight; }')
        wait_for_paint(page)
    raise AssertionError('the restore points never reached their end')


def test_restore_points_load_by_themselves_by_the_served_cursor(stub, page, app_url):
    serve_backup(stub, n_points=25)
    _open(page, app_url)
    _scroll_box_to_end(page)
    expect(page.get_by_test_id('restore-point')).to_have_count(25)
    stub.assert_fail_closed()


@VIEWPORTS
@pytest.mark.parametrize('state', list(COPIES_UNAVAILABLE))
def test_the_acts_that_cannot_work_are_off_with_the_served_reason(
    stub, page, app_url, viewport, state
):
    serve_backup(stub, states=(state,), n_points=0 if state == 'never_run' else 3)
    _open(page, app_url, viewport)
    reason = COPIES_UNAVAILABLE[state]
    for test_id in ('target-check', 'target-read'):
        button = page.get_by_test_id(test_id)
        expect(button).to_have_attribute('aria-disabled', 'true')
        expect(button).to_have_attribute('title', reason)
    for button in page.get_by_test_id('restore-open').all():
        expect(button).to_have_attribute('aria-disabled', 'true')
        expect(button).to_have_attribute('title', reason)
    # Back up now stays on: it is how a place that is back is tried again.
    expect(page.get_by_test_id('target-run')).not_to_have_attribute('aria-disabled', 'true')
    if viewport == NARROW:
        for test_id in ('target-run', 'target-check', 'target-read'):
            assert page.get_by_test_id(test_id).bounding_box()['height'] >= 43
    stub.assert_fail_closed()


def test_a_copy_that_can_be_used_keeps_its_acts_on(stub, page, app_url):
    serve_backup(stub, n_points=2)
    _open(page, app_url)
    for test_id in ('target-check', 'target-read', 'restore-open'):
        expect(page.get_by_test_id(test_id).first).not_to_have_attribute('aria-disabled', 'true')
    stub.assert_fail_closed()


def test_a_copy_that_was_never_checked_makes_check_now_the_main_act(stub, page, app_url):
    serve_backup(stub, states=('not_verified',))
    _open(page, app_url)
    expect(page.get_by_test_id('target-check')).to_have_class(re.compile(r'btn-primary'))
    expect(page.get_by_test_id('target-run')).not_to_have_class(re.compile(r'btn-primary'))
    stub.assert_fail_closed()


@VIEWPORTS
def test_a_place_that_went_wrong_links_to_the_runs(stub, page, app_url, viewport):
    serve_backup(stub, states=('failing',), n_runs=3)
    _open(page, app_url, viewport)
    see = page.get_by_test_id('target-see-runs')
    expect(see).to_have_text('See the recent backups')
    see.click()
    expect(page.get_by_test_id('backup-run')).to_have_count(3)
    stub.assert_fail_closed()


def test_every_restore_button_is_named_by_its_copy(stub, page, app_url):
    serve_backup(stub, n_points=3)
    _open(page, app_url)
    expect(page.get_by_test_id('restore-open')).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    names = [b.get_attribute('aria-label') for b in page.get_by_test_id('restore-open').all()]
    assert len(set(names)) == 3
    assert all(n.startswith('Restore the copy of ') for n in names)
    expect(page.get_by_role('button', name=names[1], exact=True)).to_have_count(1)
    stub.assert_fail_closed()


@VIEWPORTS
def test_sixty_copies_scroll_in_a_box_of_their_own_and_load_by_the_served_cursor(
    stub, page, app_url, viewport
):
    serve_backup(stub, n_points=60)
    _open(page, app_url, viewport, ready='restore-point')
    box = page.get_by_test_id('restore-points-box')
    expect(page.get_by_test_id('restore-point')).to_have_count(PAGE_SIZE)
    expect(page.get_by_test_id('restore-points-more')).to_contain_text('Showing 20 of 60 copies')
    assert box.bounding_box()['height'] < 0.75 * page.viewport_size['height']
    assert page.evaluate('document.documentElement.scrollHeight') < 3 * page.viewport_size['height']
    _scroll_box_to_end(page)
    expect(page.get_by_test_id('restore-point')).to_have_count(60)
    expect(page.get_by_test_id('restore-points-total')).to_have_text('Showing 60 of 60 copies')
    _no_sideways_scroll(page)
    shot(page, 'backup-restore-points-many', widths=(viewport['width'],))
    stub.assert_fail_closed()


def test_back_up_now_starts_the_job_follows_it_and_reads_the_page_again(stub, page, app_url):
    data = serve_backup(stub)
    _open(page, app_url)
    reads = data.overview_reads
    page.get_by_test_id('target-run').click()
    expect(page.get_by_text('Backup started')).to_be_visible()
    expect(page.get_by_text('Backup finished')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert [w for w in data.writes if w[0] == 'run'] == [
        ('run', (data.targets[0]['target_id'], None))
    ]
    assert data.overview_reads > reads
    stub.assert_fail_closed()


def test_a_job_that_did_not_finish_says_why_in_the_served_words(stub, page, app_url):
    data = serve_backup(stub)
    data.job_status = 'failed'
    data.job_error = 'The backup disk is full.'
    _open(page, app_url)
    page.get_by_test_id('target-run').click()
    expect(page.get_by_text('The backup disk is full.')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()


def test_check_now_asks_for_the_newest_copy(stub, page, app_url):
    data = serve_backup(stub)
    _open(page, app_url)
    page.get_by_test_id('target-check').click()
    expect(page.get_by_text('Check finished')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert (
        'verify',
        (data.targets[0]['target_id'], {'run_id': None, 'mode': 'restore'}),
    ) in data.writes
    stub.assert_fail_closed()


def test_the_editors_send_only_what_changed_and_show_the_answer(stub, page, app_url):
    data = serve_backup(stub)
    _open(page, app_url)
    page.get_by_text('Schedule and what is copied').click()
    page.get_by_test_id('settings-keep-daily').fill('30')
    page.get_by_test_id('settings-save').click()
    expect(page.get_by_text('Settings of This server saved')).to_be_visible()
    wait_for_write(
        page,
        data.writes,
        lambda w: w == ('patch', (data.targets[0]['target_id'], {'keep_daily': 30})),
    )
    expect(page.get_by_test_id('target-state')).to_contain_text('Saved.')
    stub.assert_fail_closed()


def test_recent_runs_are_read_when_opened(stub, page, app_url):
    serve_backup(stub, n_runs=3)
    _open(page, app_url)
    page.get_by_text('Recent backups').click()
    expect(page.get_by_test_id('backup-run')).to_have_count(3)
    expect(page.get_by_test_id('backup-run').first).to_contain_text('Backed up on day 1.')
    stub.assert_fail_closed()


@VIEWPORTS
def test_no_target_says_how_to_add_one_in_the_served_words(stub, page, app_url, viewport):
    serve_backup(stub, states=())
    _open(page, app_url, viewport, ready='empty-state')
    empty = page.get_by_test_id('empty-state')
    expect(empty).to_contain_text('run this on the server')
    expect(page.get_by_test_id('add-target-command')).to_have_text(
        './openprocessor backup target add NAME --repository URL'
    )
    expect(empty.get_by_role('button', name='Copy the command')).to_be_visible()
    shot(page, 'backup-empty', widths=(viewport['width'],))
    stub.assert_fail_closed()


@VIEWPORTS
def test_the_page_shows_a_skeleton_while_loading(stub, page, app_url, viewport):
    serve_backup(stub)
    hold_reads(stub, r'/backup$')
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('backup-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    shot(page, 'backup-loading', widths=(viewport['width'],))
    stub.assert_fail_closed()


@VIEWPORTS
def test_a_failed_read_shows_the_served_sentence_and_retries(stub, page, app_url, viewport):
    serve_backup(stub)
    hold_reads(
        stub,
        r'/backup$',
        fail=True,
        detail='The backup page could not be read. Try again in a moment.',
    )
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('error-state-message')).to_have_text(
        'The backup page could not be read. Try again in a moment.'
    )
    expect(page.get_by_test_id('error-state')).to_contain_text('The backup page did not load')
    shot(page, 'backup-failed', widths=(viewport['width'],))
    stub.assert_fail_closed()


@VIEWPORTS
def test_a_member_is_told_only_an_administrator_manages_backups(stub, page, app_url, viewport):
    """The backup routes answer an administrator only: a member who opens the address sees a sentence, not
    the failed-read panel, and the sidebar and the narrow select name the screen they are on, not a blank."""
    serve_backup(stub)
    hold_reads(stub, r'/backup$', fail=True, detail='Only an administrator can do this.')
    stub.on(
        'GET',
        r'/auth/session$',
        session_info(user=user_self(role='user', role_label='Member', is_owner=False)),
    )
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('backup-admin-only')).to_contain_text(
        'Only an administrator can manage backups', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('error-state')).to_have_count(0)
    if viewport is DESKTOP:
        expect(
            page.get_by_test_id('sidebar-nav').get_by_role('link', name='Backup')
        ).to_have_attribute('aria-current', 'page')
        expect(
            page.get_by_test_id('sidebar-nav').get_by_role('link', name='Health')
        ).to_be_visible()
    else:
        expect(page.get_by_test_id('sidebar-select')).to_have_value('backup')
    _no_sideways_scroll(page)
    stub.assert_fail_closed()


def test_an_administrator_sees_the_backup_entry_in_the_sidebar(stub, page, app_url):
    serve_backup(stub)
    _open(page, app_url)
    expect(page.get_by_test_id('sidebar-nav').get_by_role('link', name='Backup')).to_be_visible()
