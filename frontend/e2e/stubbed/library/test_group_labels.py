"""Every segmented group names itself on screen (UX rule 3.5, 3.2): the people filters, a
person's face filter, the smart-album kind, the capture-time modes and the send target."""

from __future__ import annotations

from collections_stub import serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from viewer_stub import serve_sends, serve_viewer


def _named(page, scope, label, options):
    """The group named by visible `label` holds `options`, in this order."""
    group = scope.get_by_role('radiogroup', name=label, exact=True)
    expect(group).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    texts = group.get_by_role('radio').all_inner_texts()
    assert [t.strip() for t in texts] == options
    name_id = group.get_attribute('aria-labelledby')
    assert page.locator(f'#{name_id}').is_visible(), f'{label} is not written on screen'


def test_people_filters_and_sort_are_labelled(stub, page, app_url):
    serve_people(stub)
    page.goto(f'{app_url}{LIBRARY_URL}/people')
    page.get_by_test_id('person-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    filters = page.get_by_test_id('people-filters')
    _named(page, filters, 'Show', ['Everyone', 'Named', 'Unnamed'])
    _named(page, filters, 'Sort by', ['Most photos', 'Name A-Z', 'Most recent'])


def test_a_persons_face_filter_is_labelled(stub, page, app_url):
    data = serve_people(stub)
    page.goto(f'{app_url}{LIBRARY_URL}/people/{data.person("Ana").id}?tab=faces')
    _named(page, page.get_by_test_id('person-faces'), 'Show', ['All', 'Confirmed', 'Not confirmed'])


def test_the_smart_album_kind_is_labelled(stub, page, app_url):
    serve_collections(stub)
    page.goto(f'{app_url}{LIBRARY_URL}/smart-albums/new')
    _named(
        page,
        page.get_by_test_id('smart-album-editor'),
        'Kind',
        ['Smart album', 'Saved search'],
    )


def test_the_capture_time_modes_are_labelled(stub, page, app_url):
    v = serve_viewer(stub)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(v.lib.months[0].key, 3)}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('edit-time').click()
    dialog = page.get_by_role('dialog', name='Change capture time')
    _named(
        page,
        dialog,
        'Change the time',
        ['Move by an amount', 'Set the time', 'Set the time zone'],
    )


def test_the_send_target_is_labelled(stub, page, app_url):
    serve_sends(stub)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('select-month').first.click()
    page.get_by_test_id('bulk-more').click()
    page.get_by_test_id('bulk-send').click()
    dialog = page.get_by_role('dialog', name='Send to project')
    _named(page, dialog, 'Send to', ['A project I have', 'A new project'])
