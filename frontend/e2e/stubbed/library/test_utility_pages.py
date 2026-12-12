"""Recently added, Duplicates, Hidden, Archived and Trash: each list reads the filter and
order its screen names, the acts that belong to it (unhide, unarchive, restore, empty trash
after asking with the served counts), and the empty, loading and failed states; and axe on every
collection and utility screen at 1440 and 430 px."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from collections_stub import DUP_GROUPS, serve_collections, serve_duplicates, trash_tile
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_write
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _open(page, app_url, screen, ready, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/{screen}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_recently_added_asks_every_month_for_the_added_order(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url, 'recent', 'photo-tile')
    expect(page.get_by_role('heading', level=1)).to_have_text('Recently added')
    assert c.lib.photo_requests[-1]['order'] == ['added']


def test_photos_never_asks_for_an_order(stub, page, app_url):
    c = serve_collections(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert 'order' not in c.lib.photo_requests[-1]


@pytest.mark.parametrize(
    ('screen', 'visibility', 'act', 'field'),
    [('hidden', 'hidden', 'unhide', 'hidden'), ('archived', 'archived', 'unarchive', 'archived')],
)
def test_hidden_and_archived_read_their_own_photos_and_put_them_back(
    stub, page, app_url, screen, visibility, act, field
):
    c = serve_collections(stub)
    _open(page, app_url, screen, 'photo-tile')
    assert c.lib.photo_requests[-1]['visibility'] == [visibility]
    page.get_by_test_id('select-month').first.click()
    with page.expect_request(lambda r: r.url.endswith('/photos/annotations')) as sent:
        page.get_by_test_id(act).click()
    body = json.loads(sent.value.post_data)
    assert body['set'][field] is False
    assert body['set']['favourite'] is None
    expect(page.get_by_text('unhidden' if act == 'unhide' else 'unarchived').first).to_be_visible()


@pytest.mark.parametrize(
    ('screen', 'title'),
    [
        ('recent', 'Nothing added yet'),
        ('hidden', 'No hidden photos'),
        ('archived', 'No archived photos'),
    ],
)
def test_an_empty_list_says_why_and_what_to_do(stub, page, app_url, screen, title):
    serve_collections(stub, total=0)
    _open(page, app_url, screen, 'empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text(title)
    expect(page.get_by_test_id('empty-state').get_by_role('link')).to_be_visible()


@pytest.mark.parametrize('screen', ['recent', 'hidden', 'archived'])
def test_a_failed_list_shows_the_served_sentence(stub, page, app_url, screen):
    serve_collections(stub)
    stub.on(
        'GET',
        r'/library/timeline/buckets$',
        (500, {'detail': 'The photos could not be read. Try again in a moment.'}),
    )
    _open(page, app_url, screen, 'error-state')
    expect(page.get_by_test_id('error-state-message')).to_contain_text('could not be read')


def test_trash_shows_days_left_and_restores_the_selection_with_undo(stub, page, app_url):
    c = serve_collections(stub)
    _open(page, app_url, 'trash', 'trash-grid')
    expect(page.get_by_role('heading', level=1)).to_have_text('Trash')
    expect(
        page.get_by_text('Everything in the trash is erased 30 days after it was trashed.')
    ).to_be_visible()
    photos = page.get_by_test_id('trash-photo')
    expect(photos).to_have_count(8)
    expect(photos.first.get_by_test_id('days-left')).to_have_text('30 days left')
    expect(photos.nth(1).get_by_test_id('days-left')).to_have_text('27 days left')
    photos.nth(0).click()
    photos.nth(1).click()
    expect(page.get_by_test_id('trash-count')).to_have_text('2 photos selected')
    page.get_by_test_id('restore').click()
    expect(page.get_by_text('2 photos restored')).to_be_visible()
    expect(photos).to_have_count(6, timeout=ACTION_TIMEOUT_MS)
    wait_for_write(page, c.writes, lambda w: w[0] == 'RESTORE' and len(w[2]) == 2)
    expect(page.get_by_role('button', name='Undo')).to_be_visible()


def test_empty_trash_shows_the_served_counts_and_sentence_and_asks_once(stub, page, app_url):
    c = serve_collections(stub)
    # three of the trashed items are videos: they wait among the photos and are counted apart
    c.trash.extend({**trash_tile(8 + i, 20 - i), 'media_kind': 'video'} for i in range(3))
    _open(page, app_url, 'trash', 'trash-grid')
    page.get_by_test_id('empty-trash').click()
    dialog = page.get_by_role('dialog', name='Empty the trash?')
    expect(dialog).to_contain_text('erases 8 photos, 3 videos and 2 GPS tracks for good')
    expect(dialog).to_contain_text('with 16 detected objects and 8 faces found in the photos')
    expect(dialog).to_contain_text('and 20 recorded positions of the tracks')
    expect(dialog.get_by_test_id('kept-for-models')).to_have_text(c.kept['sentence'])
    page.keyboard.press('Escape')
    assert not any(w[0] == 'EMPTY' for w in c.writes)
    page.get_by_test_id('empty-trash').click()
    dialog.get_by_role('button', name='Empty trash').click()
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'No photos in the trash', timeout=ACTION_TIMEOUT_MS
    )
    wait_for_write(
        page, c.writes, lambda w: w == ('EMPTY', 'trash', {'dry_run': False, 'confirm_count': 13})
    )


def test_empty_trash_leaves_out_the_sentence_when_no_model_keeps_copies(stub, page, app_url):
    c = serve_collections(stub)
    c.kept = {'n_photos': 0, 'projects': [], 'sentence': ''}
    _open(page, app_url, 'trash', 'trash-grid')
    page.get_by_test_id('empty-trash').click()
    expect(page.get_by_role('dialog', name='Empty the trash?')).to_be_visible()
    expect(page.get_by_test_id('kept-for-models')).to_have_count(0)


def test_the_empty_trash_button_is_for_an_unselected_trash_only(stub, page, app_url):
    serve_collections(stub)
    _open(page, app_url, 'trash', 'trash-grid')
    page.get_by_test_id('trash-photo').first.click()
    expect(page.get_by_test_id('empty-trash')).to_have_count(0)
    page.get_by_role('button', name='Clear the selection').click()
    expect(page.get_by_test_id('empty-trash')).to_be_visible()


def test_trash_empty_and_failed_states(stub, page, app_url):
    c = serve_collections(stub)
    c.trash.clear()
    _open(page, app_url, 'trash', 'empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No photos in the trash')
    stub.on('GET', r'/library/trash$', (500, {'detail': 'The trash could not be read.'}))
    page.goto(f'{app_url}{LIBRARY_URL}/trash')
    expect(page.get_by_test_id('error-state-message')).to_contain_text('trash could not be read')


def test_duplicates_lists_groups_and_opens_one(stub, page, app_url):
    serve_duplicates(stub)
    _open(page, app_url, 'duplicates', 'duplicate-groups')
    expect(page.get_by_role('heading', level=1)).to_have_text('Duplicates')
    groups = page.get_by_test_id('duplicate-group')
    expect(groups).to_have_count(3)
    expect(groups.first).to_contain_text('4 photos')
    expect(page.get_by_test_id('duplicates-page')).to_contain_text('of similar photos')
    groups.first.click()
    expect(page.get_by_test_id('near-dup-group-modal')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('near-dup-group-modal')).to_have_count(0)


def test_picking_the_photo_to_keep_in_a_group_of_three(stub, page, app_url):
    serve_duplicates(stub)
    _open(page, app_url, 'duplicates', 'duplicate-groups')
    page.get_by_test_id('duplicate-group').first.click()
    tiles = page.get_by_test_id('near-dup-member')
    expect(tiles).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    assert '?group=' in page.url
    # The served best photo is marked and starts chosen; the others show their plain similarity.
    expect(tiles.nth(0)).to_contain_text('Suggested keep')
    expect(tiles.nth(1)).not_to_contain_text('Suggested keep')
    expect(tiles.nth(1)).to_contain_text('Nearly identical')
    expect(tiles.nth(1)).to_contain_text('Edited')
    expect(tiles.nth(2)).to_contain_text('Very similar')
    expect(tiles.nth(2)).to_contain_text('4,032 × 3,024')
    expect(page.get_by_role('meter').first).to_have_attribute('aria-valuetext', 'Nearly identical')
    radios = page.get_by_test_id('near-dup-keep-radio')
    expect(radios.nth(0)).to_be_checked()
    radios.nth(2).check()
    expect(radios.nth(2)).to_be_checked()
    expect(radios.nth(0)).not_to_be_checked()
    expect(radios.nth(1)).not_to_be_checked()
    page.get_by_test_id('near-dup-keep').click()
    expect(page.get_by_test_id('near-dup-keep-confirm')).to_contain_text(
        '2 photos', timeout=ACTION_TIMEOUT_MS
    )
    page.get_by_role('button', name='Keep this, move to trash').click()
    expect(page.get_by_test_id('near-dup-group-modal')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert 'group=' not in page.url
    expect(page.locator('[data-testid=duplicate-groups]:focus-within')).to_have_count(1)
    keeps = [(p.rsplit('/', 1)[-1], b) for m, p, b in stub.calls if p.endswith('/keep_top')]
    assert keeps == [
        ('keep_top', {'dry_run': True, 'image_id': 'img-c'}),
        ('keep_top', {'dry_run': False, 'image_id': 'img-c'}),
    ]


def test_a_group_opens_from_its_address_and_a_photo_opens_large(stub, page, app_url):
    serve_duplicates(stub)
    group = DUP_GROUPS[0]['group_id']
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/duplicates?group={group}')
    tiles = page.get_by_test_id('near-dup-member')
    expect(tiles).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    href = tiles.nth(1).get_by_test_id('near-dup-open').get_attribute('href') or ''
    assert href.endswith('/library/photo/img-b'), href


def test_duplicates_empty_and_failed_states(stub, page, app_url):
    serve_duplicates(stub, groups=[])
    _open(page, app_url, 'duplicates', 'empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No duplicates found')
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'No two photos are the same picture.'
    )
    stub.on(
        'GET', r'/near_duplicates/groups(\?|$)', (500, {'detail': 'Duplicates could not be read.'})
    )
    page.goto(f'{app_url}{LIBRARY_URL}/duplicates')
    expect(page.get_by_test_id('error-state-message')).to_contain_text('could not be read')


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize(
    ('screen', 'ready'),
    [
        ('recent', 'photo-tile'),
        ('hidden', 'photo-tile'),
        ('archived', 'photo-tile'),
        ('trash', 'trash-grid'),
        ('albums', 'collections-grid'),
        ('albums/a-portugal', 'photo-tile'),
        ('smart-albums', 'collections-grid'),
        ('smart-albums/new', 'rule-condition'),
        ('keywords', 'keyword-tree'),
    ],
)
def test_every_screen_has_no_axe_violations(stub, page, app_url, width, screen, ready):
    serve_collections(stub)
    _open(page, app_url, screen, ready, {'width': width, 'height': 900})
    _axe(page)


@pytest.mark.parametrize('width', [1440, 430])
def test_duplicates_has_no_axe_violations(stub, page, app_url, width):
    serve_duplicates(stub)
    _open(page, app_url, 'duplicates', 'duplicate-groups', {'width': width, 'height': 900})
    _axe(page)


def test_duplicates_start_at_two_columns_on_a_phone(stub, page, app_url):
    serve_duplicates(stub)
    _open(page, app_url, 'duplicates', 'duplicate-groups', {'width': 430, 'height': 900})
    lefts = page.get_by_test_id('duplicate-group').evaluate_all(
        'els => els.map((e) => Math.round(e.getBoundingClientRect().left))'
    )
    assert len(set(lefts)) == 2, lefts


@pytest.mark.parametrize('width', [1440, 430])
def test_the_duplicate_group_dialog_has_no_axe_violations(stub, page, app_url, width):
    serve_duplicates(stub)
    _open(page, app_url, 'duplicates', 'duplicate-groups', {'width': width, 'height': 900})
    page.get_by_test_id('duplicate-group').first.click()
    expect(page.get_by_test_id('near-dup-member')).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    _axe(page)


def _axe(page):
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        f'{v["id"]} ({v["impact"]}): {[n["target"] for n in v["nodes"]][:3]}'
        for v in result['violations']
        if v['impact'] in ('serious', 'critical')
    ]
    assert found == []
