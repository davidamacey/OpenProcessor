"""The photo info panel's "More about this photo" section links to the item's objects in the
workspace when the item has some. Pending wave run."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from viewer9_stub import serve_viewer9


@pytest.mark.parametrize('width', [1440, 430])
def test_the_info_panel_links_a_photo_to_its_objects(stub, page, app_url, width):
    v = serve_viewer9(stub)
    image_id = photo_id(v.viewer.lib.months[0].key, 3)
    page.set_viewport_size({'width': width, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{image_id}')
    if width < 1024:
        page.get_by_test_id('viewer-info-toggle').click()
    link = page.get_by_test_id('show-objects')
    expect(link).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(link).to_have_attribute('title', 'Open the objects found in this photo in the workspace')
    assert f'scope=image%3A{image_id}' in link.get_attribute('href') or (
        f'scope=image:{image_id}' in link.get_attribute('href')
    )
    box = link.bounding_box()
    assert box and box['x'] >= 0 and box['x'] + box['width'] <= width, box
    stub.assert_fail_closed()
