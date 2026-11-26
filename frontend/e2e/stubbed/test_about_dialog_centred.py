"""The About dialog opened from the logo is centred in the viewport.

The top bar has a backdrop blur, which makes it the containing block of any fixed descendant, so a
dialog rendered inside it sat in the 48px bar. Needs real layout, so it runs in a browser.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


def _stub_classes(stub) -> None:
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/review/new_class_proposals/summary(\?|$)', {'total': 0, 'proposals': []})
    stub.on('GET', r'/test_holdout/stats(\?|$)', {'total': 0, 'by_class': []})


def test_the_about_dialog_is_centred_and_returns_focus(stub, page, app_url):
    _stub_classes(stub)
    viewport = {'width': 1440, 'height': 900}
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}/p/default/classes')
    logo = page.get_by_role('button', name='About Cropwright')
    logo.wait_for(timeout=ACTION_TIMEOUT_MS)
    logo.click()

    dialog = page.get_by_role('dialog', name='About Cropwright')
    expect(dialog).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    panel = dialog.locator('> div').nth(1).bounding_box()
    assert panel, 'the dialog panel has no box'
    centre_y = panel['y'] + panel['height'] / 2
    centre_x = panel['x'] + panel['width'] / 2
    assert abs(centre_x - viewport['width'] / 2) <= 2, panel
    assert abs(centre_y - viewport['height'] / 2) <= 2, panel
    scrim = dialog.locator('[data-modal-backdrop]').bounding_box()
    assert scrim and round(scrim['height']) == viewport['height'], scrim

    page.keyboard.press('Escape')
    expect(dialog).to_have_count(0)
    expect(logo).to_be_focused()
