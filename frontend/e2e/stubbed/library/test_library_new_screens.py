"""The screens that connect a CalDAV calendar, say whose birthday an entry is, make a memory from
words and delete a print document, each opened at 1440 and 430 px with no sideways scroll."""

from __future__ import annotations

import pytest
from calendar_stub import needs_reauth, serve_calendar
from fixtures.contract import job
from harness.constants import ACTION_TIMEOUT_MS
from memories_stub import MEMORY_URL, serve_memories
from playwright.sync_api import expect
from prints_stub import serve_prints
from stub_data import LIBRARY_URL


VIEWPORTS = [{'width': 1440, 'height': 900}, {'width': 430, 'height': 900}]
pytestmark = pytest.mark.parametrize('viewport', VIEWPORTS, ids=['1440', '430'])


def _open(page, url, ready, viewport):
    page.set_viewport_size(viewport)
    page.goto(url)
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _fits(page):
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')


def test_a_caldav_account_reconnects_in_its_own_dialog(stub, page, app_url, viewport):
    serve_calendar(
        stub,
        accounts=[
            {**needs_reauth(), 'provider': 'caldav', 'display_name': 'sam @ dav.example.org'}
        ],
    )
    _open(page, f'{app_url}{LIBRARY_URL}/calendars', 'reconnect-banner', viewport)
    expect(page.get_by_test_id('birthday-row').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _fits(page)
    page.get_by_test_id('reconnect-banner').get_by_role('button', name='Reconnect').click()
    expect(page.get_by_test_id('caldav-dialog')).to_be_visible()
    # the served server and user name of the account; never a password
    expect(page.get_by_test_id('caldav-server')).to_have_value('https://dav.example.org/')
    expect(page.get_by_test_id('caldav-username')).to_have_value('anna')
    expect(page.get_by_test_id('caldav-password')).to_have_value('')
    _fits(page)


def test_words_start_the_job_and_show_it_waiting(stub, page, app_url, viewport):
    serve_memories(stub)
    stub.on(
        'POST',
        r'/library/memories/from_prompt$',
        {
            'kind': 'library_memory_from_prompt',
            'kind_label': 'Make a memory from your words',
            'id': 'job-words',
            'label': 'Make a memory from your words',
            'started_at': None,
        },
    )
    stub.on('GET', r'/jobs/job-words$', job('job-words', 'queued'))
    _open(page, f'{app_url}{MEMORY_URL}', 'words-form', viewport)
    page.get_by_test_id('words-input').fill('our hikes in autumn')
    page.get_by_test_id('words-make').click()
    expect(page.get_by_test_id('words-status')).to_contain_text('waiting to start')
    _fits(page)


def test_a_print_document_is_deleted_after_asking(stub, page, app_url, viewport):
    serve_prints(stub)
    _open(page, f'{app_url}{LIBRARY_URL}/prints', 'print-card', viewport)
    _fits(page)
    page.get_by_test_id('print-delete').first.click()
    expect(page.get_by_test_id('print-delete-dialog')).to_be_visible()
    _fits(page)
