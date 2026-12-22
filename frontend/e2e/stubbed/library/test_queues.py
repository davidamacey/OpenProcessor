"""The jobs screen on stub data: one row per served queue, pause with Undo and resume, clear
failed after the served count, failed jobs with Retry, running a stage again with the served
count, and the loading, empty and failed states at 1440 and 430 px."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from running_stub import COUNT_LABELS, hold_reads, serve_running
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
URL = f'{LIBRARY_URL}/jobs'


def _open(page, app_url, viewport=DESKTOP, ready='queue-row'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


@VIEWPORTS
def test_one_row_per_served_queue_and_the_served_sentence(stub, page, app_url, viewport):
    data = serve_running(stub)
    _open(page, app_url, viewport)
    expect(page.get_by_test_id('queue-row')).to_have_count(len(data.queues))
    expect(
        page.get_by_text('A pause holds the queue for every library on this server.')
    ).to_be_visible()
    expect(page.get_by_test_id('queue-row').first).to_contain_text('Library work')
    first = data.queues[0]['counts']
    for key, word in COUNT_LABELS.items():
        expect(page.get_by_test_id('queue-row').first).to_contain_text(f'{word} {first[key]}')
    expect(page.get_by_test_id('failed-job')).to_have_count(len(data.failed))
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    stub.assert_fail_closed()


def test_pause_holds_a_queue_and_undo_resumes_it(stub, page, app_url):
    data = serve_running(stub)
    _open(page, app_url)
    page.get_by_test_id('queue-pause-library').click()
    expect(page.get_by_test_id('queue-resume-library')).to_be_visible()
    assert ('pause', 'library') in data.writes
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('queue-pause-library')).to_be_visible()
    assert ('resume', 'library') in data.writes
    stub.assert_fail_closed()


@VIEWPORTS
def test_a_queue_the_gpu_sequencer_holds_says_why(stub, page, app_url, viewport):
    serve_running(stub, gpu_hold=True)
    _open(page, app_url, viewport)
    expect(page.get_by_test_id('queue-gpu-hold-library')).to_contain_text(
        'Paused while training uses the GPU.'
    )
    expect(page.get_by_test_id('queue-gpu-hold-places')).to_have_count(0)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    stub.assert_fail_closed()


def test_a_paused_queue_can_be_resumed(stub, page, app_url):
    data = serve_running(stub, paused=True)
    _open(page, app_url)
    page.get_by_test_id('queue-resume-places').click()
    expect(page.get_by_test_id('queue-pause-places')).to_be_visible()
    assert ('resume', 'places') in data.writes
    stub.assert_fail_closed()


def test_clear_failed_asks_once_with_the_served_count(stub, page, app_url):
    data = serve_running(stub)
    _open(page, app_url)
    page.get_by_test_id('queue-clear-library').click()
    dialog = page.get_by_test_id('clear-dialog')
    expect(dialog).to_contain_text('2 failed jobs')
    page.keyboard.press('Escape')
    expect(dialog).to_be_hidden()
    assert not [w for w in data.writes if w[0] == 'clear_failed']
    page.get_by_test_id('queue-clear-library').click()
    page.get_by_test_id('clear-confirm').click()
    expect(page.get_by_test_id('failed-job')).to_have_count(0)
    assert ('clear_failed', ('library', 2)) in data.writes
    stub.assert_fail_closed()


def test_retry_starts_a_new_job_for_a_failed_one(stub, page, app_url):
    data = serve_running(stub)
    _open(page, app_url)
    page.get_by_test_id('failed-retry').first.click()
    expect(page.get_by_text('Places started again')).to_be_visible()
    assert ('retry', 'fail-0') in data.writes
    expect(page.get_by_test_id('failed-job')).to_have_count(1)
    stub.assert_fail_closed()


def test_a_stage_dialog_says_how_many_photos_miss_the_stage(stub, page, app_url):
    serve_running(stub)
    _open(page, app_url)
    page.get_by_test_id('stage-run-places').click()
    dialog = page.get_by_test_id('stage-dialog')
    expect(dialog.get_by_test_id('stage-scope-missing')).to_have_count(0)
    expect(dialog.get_by_test_id('stage-scope-all')).to_have_count(0)
    expect(dialog.get_by_test_id('stage-count')).to_contain_text('120')
    stub.assert_fail_closed()


def test_running_a_stage_starts_its_job_without_a_scope(stub, page, app_url):
    data = serve_running(stub)
    _open(page, app_url)
    page.get_by_test_id('stage-run-places').click()
    page.get_by_test_id('stage-dialog').get_by_test_id('stage-confirm').click()
    expect(page.get_by_text('Places started')).to_be_visible()
    expect(page.get_by_test_id('followed-job')).to_contain_text('Places finished')
    assert ('stage', ('places', None)) in data.writes
    stub.assert_fail_closed()


@VIEWPORTS
def test_a_started_job_shows_its_state_and_then_why_it_failed(stub, page, app_url, viewport):
    data = serve_running(stub)
    data.job_status = 'running'
    _open(page, app_url, viewport)
    page.get_by_test_id('failed-retry').first.click()
    line = page.get_by_test_id('followed-job')
    expect(line).to_contain_text('Running 40 of 120')
    data.job_status, data.job_error = 'failed', 'The places index is missing.'
    expect(line.get_by_role('alert')).to_contain_text(
        'The places index is missing.', timeout=ACTION_TIMEOUT_MS
    )
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    stub.assert_fail_closed()


def test_no_failed_jobs_says_so(stub, page, app_url):
    serve_running(stub, n_failed=0)
    _open(page, app_url)
    expect(page.get_by_test_id('failed-none')).to_have_text('No job has failed.')
    stub.assert_fail_closed()


def test_the_screen_shows_a_skeleton_while_loading(stub, page, app_url):
    serve_running(stub)
    hold_reads(stub, r'/library/queues')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('jobs-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()


def test_a_failed_read_shows_the_served_sentence(stub, page, app_url):
    serve_running(stub)
    hold_reads(stub, r'/library/queues', fail=True)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_text('This list could not be read. Try again.')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    stub.assert_fail_closed()


def test_every_control_is_reached_by_the_keyboard(stub, page, app_url):
    serve_running(stub)
    _open(page, app_url)
    for testid in (
        'queue-pause-library',
        'queue-clear-library',
        'stage-run-places',
        'failed-retry',
    ):
        page.get_by_test_id(testid).first.focus()
        expect(page.get_by_test_id(testid).first).to_be_focused()
    stub.assert_fail_closed()
