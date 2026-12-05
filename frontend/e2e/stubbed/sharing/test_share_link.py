"""The public page of a share link on stub data: the key is posted once and leaves the address, a
reload resumes, the served refusals, the password step and its lock, the gallery and viewer with
no app chrome, "Download all", and a guest's upload. Every sentence on screen is the stub's served
one; the phone width has no sideways scroll."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from link_stub import CORRECT_PASSWORD, KEY, LINK_ID, retry_after, serve_link
from playwright.sync_api import expect


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(page, app_url, path, ready, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _no_sideways_scroll(page):
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def test_the_key_is_posted_once_and_leaves_the_address(stub, page, app_url):
    site = serve_link(stub)
    _open(page, app_url, f'/s/#{KEY}', 'link-gallery')
    assert site.open_bodies == [{'key': KEY, 'slug': None}]
    expect(page).to_have_url(f'{app_url}/s/l/{LINK_ID}')
    assert KEY not in page.url and '#' not in page.url
    # No request the page made, to any address, carried the key.
    assert not [u for u in site.requests if KEY in u]
    expect(page.get_by_role('heading', level=1)).to_have_text('Portugal 2019')
    expect(page.get_by_test_id('link-photo')).to_have_count(5)


def test_a_reload_resumes_through_the_cookie_without_the_key(stub, page, app_url):
    site = serve_link(stub)
    _open(page, app_url, f'/s/#{KEY}', 'link-gallery')
    page.reload()
    expect(page.get_by_test_id('link-photo').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert len(site.open_bodies) == 1


def test_a_gone_cookie_shows_the_served_sentence(stub, page, app_url):
    sentence = 'Open the link you were sent again.'
    serve_link(stub).cookie_gone = (404, sentence)
    _open(page, app_url, f'/s/l/{LINK_ID}', 'link-refusal')
    expect(page.get_by_role('heading', level=1)).to_have_text('This link cannot be opened')
    expect(page.get_by_test_id('link-refusal')).to_have_text(sentence)
    expect(page.get_by_test_id('link-photo')).to_have_count(0)


def test_an_expired_link_shows_its_served_sentence(stub, page, app_url):
    sentence = 'This link ended on December 31, 2026. Ask Sam for a new one.'
    serve_link(stub).open_refusal = (410, sentence)
    _open(page, app_url, '/s/portugal-2019', 'link-refusal')
    expect(page.get_by_role('heading', level=1)).to_have_text('This link has expired')
    expect(page.get_by_test_id('link-refusal')).to_have_text(sentence)


def test_an_address_with_no_key_posts_nothing(stub, page, app_url):
    site = serve_link(stub)
    stub.expects_no_requests = True
    _open(page, app_url, '/s/', 'link-no-key')
    assert site.open_bodies == []


def test_the_password_step_shows_the_served_error_and_then_the_photos(stub, page, app_url):
    site = serve_link(stub, needs_password=True)
    _open(page, app_url, '/s/portugal-2019', 'link-password-form')
    expect(page.get_by_role('heading', level=1)).to_have_text('This link needs a password')
    field = page.get_by_test_id('link-password')
    field.fill('not it')
    page.get_by_role('button', name='Open the link').click()
    expect(page.get_by_test_id('link-password-error')).to_have_text('That password is not right.')
    expect(field).to_have_attribute('type', 'password')
    page.get_by_test_id('link-password-toggle').click()
    expect(field).to_have_attribute('type', 'text')
    field.fill(CORRECT_PASSWORD)
    page.get_by_role('button', name='Open the link').click()
    expect(page.get_by_test_id('link-photo').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert site.passwords == ['not it', CORRECT_PASSWORD]


def test_a_locked_password_says_how_long_and_turns_the_form_off(stub, page, app_url):
    serve_link(stub, needs_password=True)
    retry_after(stub, 900)
    _open(page, app_url, '/s/portugal-2019', 'link-password-form')
    page.get_by_test_id('link-password').fill('whatever')
    page.get_by_role('button', name='Open the link').click()
    expect(page.get_by_test_id('link-password-error')).to_contain_text('Too many wrong passwords')
    expect(page.get_by_test_id('link-password-lock')).to_contain_text(re.compile(r'1[45]m \d\ds'))
    expect(page.get_by_test_id('link-password')).to_be_disabled()
    expect(page.get_by_role('button', name='Open the link')).to_have_attribute(
        'aria-disabled', 'true'
    )


def test_the_gallery_has_no_app_chrome(stub, page, app_url):
    serve_link(stub)
    _open(page, app_url, f'/s/l/{LINK_ID}', 'link-gallery')
    expect(page.locator('nav, aside')).to_have_count(0)
    hrefs = page.eval_on_selector_all('a', 'els => els.map(e => e.getAttribute("href"))')
    assert not [h for h in hrefs if h and h.startswith('/p/')]
    expect(page.get_by_test_id('account-menu')).to_have_count(0)


def test_the_viewer_shows_served_details_steps_and_returns_focus(stub, page, app_url):
    serve_link(stub)
    _open(page, app_url, f'/s/l/{LINK_ID}', 'link-photo')
    first = page.get_by_test_id('link-photo').first
    first.click()
    viewer = page.get_by_role('dialog', name='Photo viewer')
    expect(viewer.get_by_test_id('link-viewer-image')).to_be_visible()
    # A wide screen shows the details beside the photo at once.
    expect(viewer.get_by_test_id('link-viewer-details')).to_contain_text('Lisbon, Portugal')
    expect(viewer.get_by_test_id('link-viewer-details')).to_contain_text('Canon EOS R6')
    # Not served: no row for them.
    expect(viewer.get_by_test_id('link-viewer-details')).not_to_contain_text('Lens')
    expect(viewer.get_by_test_id('link-viewer-download')).to_have_attribute(
        'href', re.compile(r'/photos/p0/download$')
    )
    page.keyboard.press('ArrowRight')
    expect(viewer.get_by_test_id('link-viewer-image')).to_have_attribute(
        'src', re.compile(r'/photos/p1/preview$')
    )
    for _ in range(30):
        page.keyboard.press('Tab')
        assert page.evaluate("!!document.activeElement.closest('[role=dialog]')")
    page.keyboard.press('Escape')
    expect(page.get_by_role('dialog', name='Photo viewer')).to_have_count(0)
    expect(first).to_be_focused()


def test_download_all_follows_the_zip_to_the_served_file(stub, page, app_url):
    serve_link(stub)
    _open(page, app_url, f'/s/l/{LINK_ID}', 'zip-start')
    page.get_by_test_id('zip-start').click()
    expect(page.get_by_test_id('zip-status')).to_contain_text('Making the zip')
    link = page.get_by_test_id('zip-download')
    expect(link).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(link).to_have_attribute('href', re.compile(rf'/s/{LINK_ID}/zip/.+/file$'))


def test_a_link_that_forbids_downloads_offers_none(stub, page, app_url):
    serve_link(stub, allow_download=False)
    _open(page, app_url, f'/s/l/{LINK_ID}', 'link-gallery')
    expect(page.get_by_test_id('zip-start')).to_have_count(0)
    page.get_by_test_id('link-photo').first.click()
    expect(page.get_by_test_id('link-viewer-image')).to_be_visible()
    expect(page.get_by_test_id('link-viewer-download')).to_have_count(0)


def test_a_guest_names_themselves_once_and_adds_photos(stub, page, app_url, tmp_path):
    site = serve_link(
        stub, allow_upload=True, upload_files_left=188, upload_bytes_left=2_000_000_000
    )
    _open(page, app_url, f'/s/l/{LINK_ID}', 'link-add')
    page.get_by_test_id('link-add').click()
    expect(page.get_by_test_id('guest-files')).to_have_count(0)
    page.get_by_test_id('guest-name').fill('Grandma')
    page.get_by_role('button', name='Save name').click()
    expect(page.get_by_test_id('guest-limits')).to_have_text(
        'This link takes 188 more photos and 2.0 GB more.'
    )
    assert site.names == ['Grandma']
    good, bad = tmp_path / 'a.jpg', tmp_path / 'b.exe'
    good.write_bytes(b'a photo, as far as the stub cares')
    bad.write_bytes(b'not a photo')
    page.get_by_test_id('guest-files').set_input_files([str(good), str(bad)])
    rows = page.get_by_test_id('guest-row')
    expect(rows).to_have_count(2)
    expect(rows.nth(0)).to_have_attribute('data-state', 'accepted')
    expect(rows.nth(1)).to_have_attribute('data-state', 'refused')
    expect(rows.nth(1)).to_contain_text('is not an accepted extension')
    assert site.uploaded == ['a.jpg', 'b.exe']


def test_a_guest_who_is_over_the_limit_sees_the_served_sentence_and_the_rest_unsent(
    stub, page, app_url, tmp_path
):
    site = serve_link(stub, allow_upload=True, guest_name='Grandma')
    site.refuse_uploads_from = 1
    _open(page, app_url, f'/s/l/{LINK_ID}', 'link-add')
    page.get_by_test_id('link-add').click()
    files = []
    for name in ('a.jpg', 'b.jpg', 'c.jpg'):
        f = tmp_path / name
        f.write_bytes(b'a photo, as far as the stub cares')
        files.append(str(f))
    page.get_by_test_id('guest-files').set_input_files(files)
    rows = page.get_by_test_id('guest-row')
    expect(rows.nth(1)).to_have_attribute('data-state', 'refused')
    expect(rows.nth(2)).to_have_attribute('data-state', 'not-sent')
    expect(rows.nth(1)).to_contain_text('This link takes no more photos.')


def test_the_phone_width_has_no_sideways_scroll_and_44_px_acts(stub, page, app_url):
    serve_link(stub, allow_upload=True, guest_name='Grandma')
    _open(page, app_url, f'/s/l/{LINK_ID}', 'link-gallery', NARROW)
    page.get_by_test_id('link-add').click()
    expect(page.get_by_test_id('guest-drop')).to_be_visible()
    _no_sideways_scroll(page)
    for test_id in ('link-add', 'zip-start'):
        assert page.get_by_test_id(test_id).bounding_box()['height'] >= 44
    page.get_by_test_id('link-photo').first.click()
    expect(page.get_by_test_id('link-viewer-image')).to_be_visible()
    # On a phone the details are one press away.
    expect(page.get_by_test_id('link-viewer-details')).to_have_count(0)
    page.get_by_test_id('link-viewer-details-toggle').click()
    expect(page.get_by_test_id('link-viewer-details')).to_contain_text('Lisbon, Portugal')
    _no_sideways_scroll(page)


def test_the_gate_states_fit_a_phone(stub, page, app_url):
    serve_link(stub, needs_password=True)
    _open(page, app_url, '/s/portugal-2019', 'link-password-form', NARROW)
    _no_sideways_scroll(page)
    assert page.get_by_role('button', name='Open the link').bounding_box()['height'] >= 44
