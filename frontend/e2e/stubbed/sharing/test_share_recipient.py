"""The recipient's side of sharing on stub data: Shared with me, a shared album (photos with who
added them, the viewer with the served details, the acts the served flags allow), its activity and
a partner's library. What the person may do is only what the stub's flags say."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_write
from playwright.sync_api import expect
from recipient_stub import PARTNER_ID, SHARE_ID, serve_recipient


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
ALBUM = f'/shared/albums/{SHARE_ID}'
PARTNER = f'/shared/partners/{PARTNER_ID}'


def _open(page, app_url, path, ready, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _no_sideways_scroll(page):
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def test_shared_with_me_lists_albums_by_owner_with_the_served_role_and_the_partner(
    stub, page, app_url
):
    serve_recipient(stub)
    _open(page, app_url, '/shared', 'shared-album')
    expect(page.get_by_role('heading', level=1)).to_have_text('Shared with me')
    expect(page.get_by_test_id('shared-owner')).to_have_count(1)
    card = page.get_by_test_id('shared-album')
    expect(card).to_contain_text('Portugal 2019')
    expect(card).to_contain_text('Contributor')
    card.click()
    expect(page).to_have_url(f'{app_url}{ALBUM}')


def test_shared_with_me_has_its_empty_and_failed_states(stub, page, app_url):
    serve_recipient(stub)
    stub.on('GET', r'/shared$', {'albums': [], 'sentence': 'Nobody shares an album with you yet.'})
    stub.on('GET', r'/shared/partners$', (500, {'detail': 'The libraries could not be read.'}))
    _open(page, app_url, '/shared', 'empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'Nobody shares an album with you yet.'
    )
    expect(page.get_by_test_id('error-state-message')).to_have_text(
        'The libraries could not be read.'
    )
    stub.unhandled.clear()


def test_the_album_shows_who_added_each_photo_and_opens_the_viewer_with_the_served_details(
    stub, page, app_url
):
    serve_recipient(stub)
    _open(page, app_url, ALBUM, 'shared-tile')
    expect(page.get_by_test_id('shared-tile')).to_have_count(3)
    expect(page.get_by_test_id('added-by').first).to_have_text('Sam 1')
    page.get_by_test_id('shared-photo').first.click()
    viewer = page.get_by_role('dialog', name='Photo')
    expect(viewer.get_by_test_id('viewer-facts')).to_contain_text('Lisbon, Portugal')
    expect(viewer.get_by_test_id('viewer-facts')).to_contain_text('Mum')
    expect(viewer.get_by_test_id('viewer-download')).to_be_visible()
    viewer.get_by_test_id('viewer-next').click()
    expect(viewer.get_by_test_id('viewer-facts')).to_be_visible()
    page.keyboard.press('Escape')
    expect(page.get_by_role('dialog', name='Photo')).to_have_count(0)


def test_a_viewer_has_no_act_that_the_served_flags_withhold(stub, page, app_url):
    serve_recipient(stub, role='viewer')
    _open(page, app_url, ALBUM, 'album-acts')
    for tid in ['add-photos', 'arrange-photos', 'edit-album', 'leave-album', 'select-photos']:
        expect(page.get_by_test_id(tid)).to_have_count(0)
    expect(page.get_by_test_id('open-activity')).to_be_visible()


def test_a_contributor_adds_from_this_device_and_from_their_library(stub, page, app_url, tmp_path):
    s = serve_recipient(stub)
    _open(page, app_url, ALBUM, 'add-photos')
    page.get_by_test_id('add-photos').click()
    page.get_by_test_id('contribute-device').click()
    one = tmp_path / 'beach.jpg'
    one.write_bytes(b'x')
    page.get_by_test_id('contribute-input').set_input_files([str(one)])
    expect(page.get_by_test_id('contribute-count')).to_contain_text('1 photo')
    page.get_by_test_id('contribute-upload').click()
    expect(page.get_by_text('1 photo sent to this album')).to_be_visible()
    wait_for_write(page, s.writes, lambda w: w[:2] == ('POST', 'upload'))

    page.get_by_test_id('add-photos').click()
    page.get_by_test_id('contribute-library').click()
    expect(page.get_by_test_id('add-photos-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # Two months of one photo each: the second month is read by itself, the foot is near (b8fef8413).
    expect(page.get_by_test_id('add-photo-check')).to_have_count(2)
    expect(page.get_by_test_id('add-photo-check').first).to_have_attribute(
        'data-image-id', 'own-2024-06'
    )
    page.get_by_test_id('add-photo-check').first.check()
    page.get_by_role('button', name='Add').last.click()
    expect(page.get_by_test_id('copying')).to_contain_text('Copying 1 photo')
    # pending wave run: the status poll answers after two seconds with the served sentence
    expect(page.get_by_test_id('copying')).to_contain_text('1 photo added.', timeout=6000)
    expect(page.get_by_test_id('copy-added')).to_contain_text('1')
    kind, what, body = wait_for_write(page, s.writes, lambda w: w[:2] == ('POST', 'copy'))
    assert (kind, what) == ('POST', 'copy')
    assert body['image_ids'] == ['own-2024-06']
    assert body['from_project']


@pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
def test_a_video_added_by_someone_shows_its_length_above_their_name(stub, page, app_url, viewport):
    s = serve_recipient(stub)
    s.photos[0].update(media_kind='video', duration_s=65)
    _open(page, app_url, ALBUM, 'video-badge', viewport)
    tile = page.get_by_test_id('shared-tile').first
    length = tile.get_by_test_id('video-badge').bounding_box()
    name = tile.get_by_test_id('added-by').bounding_box()
    assert length['y'] + length['height'] <= name['y']


@pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
def test_device_photos_go_one_at_a_time_and_a_full_album_keeps_the_rest_chosen(
    stub, page, app_url, tmp_path, viewport
):
    serve_recipient(stub)
    sent: list[int] = []

    def upload(_request, _m):
        sent.append(len(sent))
        if len(sent) > 1:
            return 413, {'detail': 'This album takes no more photos.'}
        return {
            'status': 'success',
            'summary': {},
            'results': [{'status': 'success', 'error': None}],
        }

    stub.on('POST', rf'/shared/albums/{SHARE_ID}/upload$', upload)
    _open(page, app_url, ALBUM, 'add-photos', viewport)
    page.get_by_test_id('add-photos').click()
    page.get_by_test_id('contribute-device').click()
    files = [tmp_path / f'beach{i}.jpg' for i in range(3)]
    for f in files:
        f.write_bytes(b'x')
    page.get_by_test_id('contribute-input').set_input_files([str(f) for f in files])
    page.get_by_test_id('contribute-upload').click()
    expect(page.get_by_test_id('contribute-result')).to_have_text('1 of 3 added, 2 not sent.')
    expect(page.get_by_test_id('contribute-error')).to_have_text('This album takes no more photos.')
    expect(page.get_by_test_id('contribute-upload')).to_contain_text('Upload 2 photos')
    assert len(sent) == 2
    _no_sideways_scroll(page)
    page.get_by_role('button', name='Close').click()
    expect(page.get_by_text('1 photo sent to this album')).to_be_visible()


def test_an_editor_arranges_edits_and_leaves(stub, page, app_url):
    s = serve_recipient(stub, role='editor')
    _open(page, app_url, ALBUM, 'arrange-photos')
    page.get_by_test_id('arrange-photos').click()
    page.get_by_test_id('move-later').first.click()
    expect(page.get_by_test_id('shared-tile').nth(1)).to_have_attribute('data-image-id', 'p1')
    assert wait_for_write(page, s.writes, lambda w: w[:2] == ('PUT', 'order')) == (
        'PUT',
        'order',
        {'image_ids': ['p1'], 'after_image_id': 'p2', 'expected_revision': 3},
    )
    page.get_by_test_id('edit-album').click()
    page.get_by_test_id('album-title').fill('Portugal, June')
    page.get_by_test_id('album-save').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Portugal, June')
    wait_for_write(page, s.writes, lambda w: w[2]['title'] == 'Portugal, June')
    wait_for_write(page, s.writes, lambda w: w[2]['expected_revision'] == 4)
    page.get_by_test_id('leave-album').click()
    page.get_by_role('dialog', name='Leave this album?').get_by_role(
        'button', name='Leave album'
    ).click()
    expect(page).to_have_url(f'{app_url}/shared')
    wait_for_write(page, s.writes, lambda w: w[:2] == ('DELETE', 'membership'))


@pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
def test_arranging_keeps_each_move_button_inside_its_own_tile(stub, page, app_url, viewport):
    s = serve_recipient(stub, role='editor', n_photos=8)
    for p in s.photos:
        p.update(width=1080, height=1920)  # tall phone pictures: the narrowest tiles
    _open(page, app_url, ALBUM, 'arrange-photos', viewport)
    page.get_by_test_id('arrange-photos').click()
    expect(page.get_by_test_id('move-later')).to_have_count(8)
    _no_sideways_scroll(page)
    for tile in page.get_by_test_id('shared-tile').all():
        box = tile.bounding_box()
        for name in ('Move earlier', 'Move later'):
            button = tile.get_by_role('button', name=name).bounding_box()
            assert box['x'] <= button['x']
            assert button['x'] + button['width'] <= box['x'] + box['width']
            assert box['y'] <= button['y']
            assert button['y'] + button['height'] <= box['y'] + box['height']


def test_removing_photos_asks_once_and_only_offers_the_ones_the_flags_allow(stub, page, app_url):
    s = serve_recipient(stub, can_remove=True)
    s.photos[2]['can_remove'] = False
    _open(page, app_url, ALBUM, 'select-photos')
    page.get_by_test_id('select-photos').click()
    expect(page.get_by_test_id('shared-photo').nth(2)).to_be_disabled()
    page.get_by_test_id('shared-photo').first.click()
    page.get_by_test_id('remove-selected').click()
    assert not s.writes
    page.get_by_role('dialog', name='Remove from this album?').get_by_role(
        'button', name='Remove 1 photo'
    ).click()
    expect(page.get_by_test_id('shared-tile')).to_have_count(2)
    wait_for_write(page, s.writes, lambda w: w == ('DELETE', 'photos', {'image_ids': ['p1']}))


def test_activity_comments_are_posted_and_deleted_where_allowed(stub, page, app_url):
    s = serve_recipient(stub)
    s.activity.append(
        __import__('fixtures.wire', fromlist=['library_model']).library_model(
            'ShareActivityItem', activity_id='a0', body='What a day!', can_delete=False
        )
    )
    _open(page, app_url, ALBUM, 'open-activity')
    page.get_by_test_id('open-activity').click()
    side = page.get_by_test_id('activity-side')
    expect(side.get_by_test_id('activity-item')).to_have_count(1)
    expect(side.get_by_test_id('activity-delete')).to_have_count(0)
    side.get_by_test_id('comment-text').fill('Lovely')
    side.get_by_test_id('comment-send').click()
    expect(side.get_by_test_id('activity-item')).to_have_count(2)
    wait_for_write(
        page, s.writes, lambda w: w == ('POST', 'activity', {'body': 'Lovely', 'image_id': None})
    )
    side.get_by_test_id('activity-delete').click()
    side.get_by_test_id('activity-delete-confirm').click()
    expect(side.get_by_test_id('activity-item')).to_have_count(1)


def test_comments_off_is_said_and_offers_no_field(stub, page, app_url):
    serve_recipient(stub, comments_enabled=False)
    _open(page, app_url, ALBUM, 'open-activity')
    page.get_by_test_id('open-activity').click()
    expect(page.get_by_test_id('comments-off')).to_be_visible()
    expect(page.get_by_test_id('comment-text')).to_have_count(0)


def test_a_photo_has_its_own_activity_with_a_like(stub, page, app_url):
    s = serve_recipient(stub)
    _open(page, app_url, ALBUM, 'shared-photo')
    page.get_by_test_id('shared-photo').first.click()
    viewer = page.get_by_role('dialog', name='Photo')
    viewer.get_by_test_id('like-photo').click()
    expect(viewer.get_by_test_id('like-photo')).to_have_text('Liked')
    wait_for_write(page, s.writes, lambda w: w == ('POST', 'activity', {'image_id': 'p1'}))
    viewer.get_by_test_id('comment-text').fill('This one')
    viewer.get_by_test_id('comment-send').click()
    expect(viewer.get_by_test_id('activity-item').filter(has_text='This one')).to_have_count(1)
    wait_for_write(
        page, s.writes, lambda w: w == ('POST', 'activity', {'body': 'This one', 'image_id': 'p1'})
    )


def test_the_partner_page_shows_months_a_viewer_and_no_favourite_or_people(stub, page, app_url):
    serve_recipient(stub)
    _open(page, app_url, PARTNER, 'partner-month')
    expect(page.get_by_test_id('partner-month')).to_have_count(2)
    expect(page.get_by_test_id('partner-month').first).to_contain_text('June 2019')
    expect(page.get_by_test_id('partner-month').first).to_contain_text('2 photos')
    page.get_by_test_id('shared-photo').first.click()
    viewer = page.get_by_role('dialog', name='Photo')
    expect(viewer.get_by_test_id('viewer-facts')).to_be_visible()
    expect(viewer.get_by_test_id('viewer-facts')).not_to_contain_text('People')
    expect(viewer.get_by_test_id('viewer-download')).to_be_visible()
    expect(viewer.get_by_test_id('like-photo')).to_have_count(0)


def test_every_screen_fits_430_with_touch_sized_acts(stub, page, app_url):
    serve_recipient(stub, role='editor')
    _open(page, app_url, '/shared', 'shared-album', NARROW)
    _no_sideways_scroll(page)
    _open(page, app_url, ALBUM, 'add-photos', NARROW)
    _no_sideways_scroll(page)
    for tid in ['add-photos', 'open-activity', 'arrange-photos', 'leave-album']:
        box = page.get_by_test_id(tid).bounding_box()
        assert box and box['height'] >= 44, tid
    page.get_by_test_id('open-activity').click()
    drawer = page.get_by_test_id('drawer')
    expect(drawer.get_by_test_id('activity-panel')).to_be_visible()
    _no_sideways_scroll(page)
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('drawer')).to_have_count(0)
    page.get_by_test_id('shared-photo').first.click()
    expect(page.get_by_test_id('viewer-facts')).to_be_visible()
    _no_sideways_scroll(page)
    page.keyboard.press('Escape')
    _open(page, app_url, PARTNER, 'partner-month', NARROW)
    _no_sideways_scroll(page)
