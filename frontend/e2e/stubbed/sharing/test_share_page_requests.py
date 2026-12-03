"""The public page of a link makes no request to any address but its own: no font, script, map
tile, avatar or picture from another host, through the whole visit (open, gallery, viewer, Download
all, a guest's upload). The stubbed browser records every request and fails on any other host."""

from __future__ import annotations

from urllib.parse import urlparse

from harness.constants import ACTION_TIMEOUT_MS
from link_stub import KEY, LINK_ID, serve_link
from playwright.sync_api import expect


def test_a_whole_visit_asks_nobody_else(stub, page, app_url, tmp_path):
    asked: list[str] = []
    page.on('request', lambda r: asked.append(r.url))
    serve_link(stub, allow_upload=True, guest_name='Grandma')
    page.goto(f'{app_url}/s/#{KEY}')
    expect(page.get_by_test_id('link-photo').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('link-photo').first.click()
    expect(page.get_by_test_id('link-viewer-details')).to_contain_text('Lisbon, Portugal')
    page.keyboard.press('Escape')
    page.get_by_test_id('zip-start').click()
    expect(page.get_by_test_id('zip-download')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('link-add').click()
    photo = tmp_path / 'a.jpg'
    photo.write_bytes(b'a photo, as far as the stub cares')
    page.get_by_test_id('guest-files').set_input_files([str(photo)])
    expect(page.get_by_test_id('guest-row')).to_have_attribute('data-state', 'accepted')

    own = urlparse(app_url).netloc
    # data: and blob: addresses name no host; everything else must be the page's own.
    others = sorted(
        {u for u in asked if urlparse(u).scheme in ('http', 'https') and urlparse(u).netloc != own}
    )
    assert others == [], f'the link page asked other hosts: {others}'
    assert asked, 'the page made no request at all'
    assert LINK_ID in ' '.join(asked)
