"""What is on and off (Settings, System status): the served capability document of a `tiny`
deployment lists every feature with On or Off and the served sentence for each one that is off,
and the nav has no Train entry while training is off. Pending wave run (not run in the lane).
Set OP_E2E_SHOT_DIR=<dir> to save full-page screenshots at 1440 and 430 px."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect


SYSTEM = '/p/default/settings/system'
WIDTHS = (1440, 430)
TRAINING_WORDS = (
    'Training is not installed: run the installer again with --tiers core,trainer,cropwright.'
)


def _row(name, label, available, reason, words):
    return {
        'name': name,
        'label': label,
        'available': available,
        'reason': reason,
        'words': words,
    }


CAPABILITIES = {
    'footprint': 'tiny',
    'tiers': ['core', 'cropwright'],
    'gpu': {
        'name': 'NVIDIA GeForce RTX 3050 Ti',
        'memory_mib': 4096,
        'compute_capability': '8.6',
        'budget_mib': 3277,
    },
    'features': [
        _row('faces', 'Faces', True, None, 'Faces are found and grouped by person.'),
        _row('training', 'Training', False, 'tier_off', TRAINING_WORDS),
    ],
}


def _serve(stub) -> None:
    stub.on(
        'GET',
        r'/health$',
        {'status': 'ok', 'region_profile': None, 'frame_engine': {'reachable': True}},
    )
    stub.on('GET', r'/system/status$', {'status': 'ready', 'version': '0.7.0', 'services': []})
    stub.on('GET', r'/system/capabilities$', CAPABILITIES)
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})


def test_the_system_page_lists_every_feature_with_the_served_sentence(stub, page, app_url):
    _serve(stub)
    page.goto(f'{app_url}{SYSTEM}')
    expect(page.get_by_test_id('capabilities-summary')).to_contain_text(
        'Footprint: tiny', timeout=ACTION_TIMEOUT_MS
    )
    faces = page.locator('[data-capability="faces"]')
    expect(faces).to_contain_text('On')
    training = page.locator('[data-capability="training"]')
    expect(training).to_contain_text('Off')
    expect(training).to_contain_text(TRAINING_WORDS)
    shot(page, 'capabilities-tiny', widths=WIDTHS)


def test_the_nav_has_no_train_entry_while_training_is_off(stub, page, app_url):
    _serve(stub)
    page.goto(f'{app_url}{SYSTEM}')
    expect(page.get_by_test_id('capabilities')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('primary-nav').get_by_role('menuitem', name='Train')).to_have_count(
        0
    )
