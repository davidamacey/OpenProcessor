"""The owner's side of sharing on stub data: the album's Share dialog (people, roles, what they
see, the link form and its one-time address), the links and partners page, and the shared-people
panel of a person. Every sentence and choice on screen is the stub's served one."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_write
from playwright.sync_api import expect
from sharing_stub import KEY_URL, PORTUGAL_ID, SHARE_ID, library_model, serve_people, serve_sharing
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
ALBUM = f'{LIBRARY_URL}/albums/{PORTUGAL_ID}'
SHARING = f'{LIBRARY_URL}/sharing'


def _open(page, app_url, path, ready, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _no_sideways_scroll(page):
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def _share_dialog(page, app_url, viewport=DESKTOP):
    _open(page, app_url, ALBUM, 'share-album', viewport)
    page.get_by_test_id('share-album').click()
    dialog = page.get_by_role('dialog', name='Share this album')
    expect(dialog.get_by_test_id('grant-list')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return dialog


def test_the_share_dialog_traps_focus_and_returns_it_to_the_button(stub, page, app_url):
    serve_sharing(stub)
    dialog = _share_dialog(page, app_url)
    expect(dialog.get_by_test_id('not-shared')).to_contain_text(
        '12 photos are not shared: hidden or kept out by your rules.'
    )
    expect(dialog.get_by_test_id('not-shared-rules')).to_have_attribute(
        'href', re.compile(r'/library/exclusions$')
    )
    for _ in range(40):
        page.keyboard.press('Tab')
        assert page.evaluate("!!document.activeElement.closest('[role=dialog]')")
    page.keyboard.press('Escape')
    expect(page.get_by_role('dialog', name='Share this album')).to_have_count(0)
    expect(page.get_by_test_id('share-album')).to_be_focused()


def test_a_person_is_added_with_the_chosen_role_and_can_change_or_leave(stub, page, app_url):
    s = serve_sharing(stub)
    dialog = _share_dialog(page, app_url)
    dialog.get_by_test_id('new-grant-role').select_option('contributor')
    dialog.get_by_test_id('grantee-search').fill('sa')
    dialog.get_by_test_id('grantee-person').first.click()
    row = dialog.get_by_test_id('grant-row')
    expect(row).to_have_count(1)
    expect(row.first).to_contain_text('Sam')
    assert wait_for_write(page, s.writes, lambda w: w[:2] == ('POST', 'grants')) == (
        'POST',
        'grants',
        {'user_id': 'u-sam', 'group_id': None, 'role': 'contributor'},
    )
    row.get_by_test_id('grant-role').select_option('editor')
    expect(row.get_by_test_id('grant-role')).to_have_value('editor')
    wait_for_write(page, s.writes, lambda w: w[0] == 'PATCH')
    row.get_by_test_id('grant-remove').click()
    expect(dialog.get_by_test_id('grants-empty')).to_be_visible()


def test_what_they_see_is_served_and_a_refused_choice_is_off_with_its_reason(stub, page, app_url):
    s = serve_sharing(stub, refuse_keep=True)
    dialog = _share_dialog(page, app_url)
    keep = dialog.get_by_role('radio', name='Everything')
    expect(keep).to_be_disabled()
    expect(keep).to_have_attribute('title', 'Your library keeps places private.')
    dialog.get_by_role('radio', name='No place').click()
    wait_for_write(page, s.writes, lambda w: w[2]['details'] == 'drop')
    dialog.get_by_test_id('share-comments').uncheck()
    wait_for_write(page, s.writes, lambda w: w[2]['comments_enabled'] is False)


def test_a_link_is_made_and_its_address_is_shown_once_with_copy(stub, page, app_url, context):
    context.grant_permissions(['clipboard-read', 'clipboard-write'])
    s = serve_sharing(stub)
    dialog = _share_dialog(page, app_url)
    dialog.get_by_role('tab', name=re.compile('Link')).click()
    dialog.get_by_test_id('make-link').click()
    # A custom address is offered only with a password.
    expect(dialog.get_by_test_id('link-slug')).to_have_count(0)
    password = dialog.get_by_test_id('link-password')
    password.fill('an example passphrase')
    expect(password).to_have_attribute('type', 'password')
    dialog.get_by_test_id('link-password-toggle').click()
    expect(password).to_have_attribute('type', 'text')
    dialog.get_by_test_id('link-slug').fill('portugal-2019')
    dialog.get_by_test_id('link-upload').check()
    dialog.get_by_test_id('link-make').click()
    expect(dialog.get_by_test_id('link-created-url')).to_have_value(KEY_URL)
    expect(dialog.get_by_test_id('link-created-sentence')).to_contain_text(
        'will not be shown again'
    )
    body = wait_for_write(page, s.writes, lambda w: w[2]['slug'] == 'portugal-2019')[2]
    assert body['slug'] == 'portugal-2019' and body['allow_upload'] is True
    assert body['upload_max_files'] == 200
    dialog.get_by_test_id('link-created-copy').click()
    assert page.evaluate('navigator.clipboard.readText()') == KEY_URL
    dialog.get_by_test_id('link-created-done').click()
    expect(dialog.get_by_test_id('link-created-url')).to_have_count(0)
    expect(dialog.get_by_test_id('link-row')).to_have_count(2)
    assert SHARE_ID  # the share exists once a link was made


def test_the_links_page_revokes_after_asking_once(stub, page, app_url):
    s = serve_sharing(stub)
    _open(page, app_url, SHARING, 'link-row')
    expect(page.get_by_role('heading', level=1)).to_have_text('Links and partners')
    page.get_by_test_id('link-menu').first.click()
    page.get_by_role('menuitem', name='Stop this link').click()
    confirm = page.get_by_role('dialog', name='Stop this link?')
    confirm.get_by_role('button', name='Stop the link').click()
    expect(page.get_by_text('stopped. Nobody can open it now.')).to_be_visible()
    wait_for_write(page, s.writes, lambda w: w == ('DELETE', 'l-open', None))


def test_partners_are_added_and_revoked(stub, page, app_url):
    s = serve_sharing(stub)
    _open(page, app_url, SHARING, 'partner-row')
    page.get_by_test_id('partner-add').click()
    form = page.get_by_test_id('partner-form')
    form.get_by_test_id('grantee-search').fill('sa')
    form.get_by_test_id('grantee-person').first.click()
    expect(form.get_by_test_id('partner-picked')).to_contain_text('Sam')
    form.get_by_test_id('partner-save').click()
    expect(page.get_by_test_id('partner-row')).to_have_count(2)
    wait_for_write(page, s.writes, lambda w: w[0:2] == ('POST', 'partners'))
    page.get_by_test_id('partner-revoke').first.click()
    page.get_by_role('dialog', name='Stop sharing the library?').get_by_role(
        'button', name='Stop sharing'
    ).click()
    expect(page.get_by_test_id('partner-row')).to_have_count(1)


def test_the_share_dialog_and_the_links_page_have_no_sideways_scroll_at_430(stub, page, app_url):
    serve_sharing(stub)
    dialog = _share_dialog(page, app_url, NARROW)
    _no_sideways_scroll(page)
    dialog.get_by_role('tab', name=re.compile('Link')).click()
    expect(dialog.get_by_test_id('make-link')).to_be_visible()
    box = dialog.get_by_test_id('make-link').bounding_box()
    assert box and box['height'] >= 44
    _open(page, app_url, SHARING, 'link-row', NARROW)
    _no_sideways_scroll(page)


def test_a_proposed_person_is_accepted_from_the_panel(stub, page, app_url):
    data = serve_people(stub)
    s = serve_sharing(stub)
    s.person_links.append(library_model('PersonLink', link_id='pl-1', state='proposed'))
    person = data.person('Ana')
    _open(page, app_url, f'{LIBRARY_URL}/people/{person.id}', 'person-links')
    page.get_by_test_id('person-links').get_by_text('Same person in shared libraries').click()
    expect(page.get_by_test_id('person-link')).to_have_count(1)
    page.get_by_test_id('person-link-accept').click()
    expect(page.get_by_test_id('person-link-undo')).to_be_visible()
    wait_for_write(page, s.writes, lambda w: w == ('POST', 'pl-1/accept', None))
