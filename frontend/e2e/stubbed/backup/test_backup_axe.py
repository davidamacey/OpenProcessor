"""axe-core on the Backup page in the states a fix changed: acts that are off with their reason, the
one filled button, the link to the runs, the restore list in its own box, the restore and delete
dialogs, and the cover with the page made inert behind it. At 1440 and 430 px."""

from __future__ import annotations

from pathlib import Path

import pytest
from backup_stub import OFFLINE_WORDS, URL, serve_backup
from fixtures.wire import maintenance_state
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'
DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])


def _violations(page):
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    return [(v['id'], [n['target'] for n in v['nodes']]) for v in result['violations']]


def _open(stub, page, app_url, viewport, ready='backup-target', **serve):
    data = serve_backup(stub, **serve)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return data


@VIEWPORTS
@pytest.mark.parametrize(
    ('states', 'n_points'),
    [
        (('never_run',), 0),
        (('target_missing',), 3),
        (('wrong_password',), 3),
        (('failing',), 3),
        (('not_verified',), 3),
    ],
    ids=['never_run', 'target_missing', 'wrong_password', 'failing', 'not_verified'],
)
def test_the_target_states_have_no_axe_violations(stub, page, app_url, viewport, states, n_points):
    _open(stub, page, app_url, viewport, states=states, n_points=n_points)
    assert _violations(page) == []


@VIEWPORTS
def test_sixty_copies_in_their_box_have_no_axe_violations(stub, page, app_url, viewport):
    _open(stub, page, app_url, viewport, ready='restore-point', n_points=60)
    assert _violations(page) == []


@VIEWPORTS
def test_the_restore_dialog_has_no_axe_violations(stub, page, app_url, viewport):
    _open(stub, page, app_url, viewport, ready='restore-point', n_points=3)
    page.get_by_test_id('restore-open').first.click()
    expect(page.get_by_test_id('restore-dialog')).to_be_visible()
    assert _violations(page) == []


@VIEWPORTS
def test_the_delete_old_library_dialog_has_no_axe_violations(stub, page, app_url, viewport):
    _open(stub, page, app_url, viewport, ready='kept-database', kept=True)
    page.get_by_test_id('kept-discard').click()
    expect(page.get_by_test_id('kept-dialog')).to_be_visible()
    assert _violations(page) == []


@VIEWPORTS
def test_the_offline_cover_has_no_axe_violations(stub, page, app_url, viewport):
    state = maintenance_state(
        'offline', step=6, steps_total=11, since='2026-11-30T03:12:00Z', **OFFLINE_WORDS
    )
    _open(stub, page, app_url, viewport, ready='maintenance-screen', maintenance=state)
    assert _violations(page) == []
