"""The maintenance screen on stub data: the cover while the server is offline, the slim banner
while only reads are served (and the acts that are off with the served sentence), and the page
that comes back by itself when the server is open again."""

from __future__ import annotations

import pytest
from backup_stub import OFFLINE_WORDS, READ_ONLY_WORDS, URL, serve_backup
from fixtures.wire import maintenance_state
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
SINCE = '2026-11-30T03:12:00Z'


@VIEWPORTS
def test_offline_covers_the_page_with_the_served_words_step_and_time(stub, page, app_url, viewport):
    state = maintenance_state('offline', step=6, steps_total=11, since=SINCE, **OFFLINE_WORDS)
    serve_backup(stub, maintenance=state)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    screen = page.get_by_test_id('maintenance-screen')
    expect(screen).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(screen).to_contain_text(OFFLINE_WORDS['label'])
    expect(screen).to_contain_text(OFFLINE_WORDS['message'])
    expect(screen).to_contain_text('Step 6 of 11')
    expect(screen).to_contain_text('Working for')
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    shot(page, 'maintenance-offline', widths=(viewport['width'],))
    stub.assert_fail_closed()


@VIEWPORTS
def test_read_only_is_a_slim_banner_and_the_acts_say_why_they_are_off(
    stub, page, app_url, viewport
):
    state = maintenance_state('read_only', step=2, steps_total=11, since=SINCE, **READ_ONLY_WORDS)
    serve_backup(stub, maintenance=state)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    banner = page.get_by_test_id('maintenance-banner')
    expect(banner).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(banner).to_contain_text(READ_ONLY_WORDS['label'])
    expect(banner).to_contain_text(READ_ONLY_WORDS['message'])
    expect(page.get_by_test_id('maintenance-screen')).to_have_count(0)
    run = page.get_by_test_id('target-run')
    expect(run).to_have_attribute('aria-disabled', 'true')
    expect(run).to_have_attribute('title', READ_ONLY_WORDS['message'])
    run.focus()
    expect(run).to_be_focused()
    shot(page, 'maintenance-read-only', widths=(viewport['width'],))
    stub.assert_fail_closed()


def test_the_page_comes_back_by_itself_when_the_server_is_open_again(stub, page, app_url):
    offline = maintenance_state('offline', step=9, steps_total=11, since=SINCE, **OFFLINE_WORDS)
    data = serve_backup(stub, maintenance=offline)
    data.maintenance_script = [offline, maintenance_state()]
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('maintenance-screen')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('maintenance-screen')).to_have_count(
        0, timeout=ACTION_TIMEOUT_MS * 2
    )
    expect(page.get_by_test_id('backup-target')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()


@VIEWPORTS
def test_the_page_under_the_offline_cover_is_out_of_reach(stub, page, app_url, viewport):
    state = maintenance_state('offline', step=6, steps_total=11, since=SINCE, **OFFLINE_WORDS)
    serve_backup(stub, maintenance=state)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('maintenance-screen')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # The refused overview leaves the page's own Retry underneath: it must not be reachable.
    assert page.evaluate(
        """() => {
          const under = [...document.querySelectorAll('button')]
            .filter((b) => b.textContent.trim() === 'Retry');
          return under.length > 0 && under.every((b) => !!b.closest('[inert]'));
        }"""
    )
    for _ in range(6):
        page.keyboard.press('Tab')
        assert not page.evaluate("() => document.activeElement?.textContent?.trim() === 'Retry'")
    stub.assert_fail_closed()
