"""The trash's GPS-track tab and the Move to trash action on a video's and a GPX track's page
(lane L-V4; chapter 14: a video is a library item and goes through the photo trash): the track tab
lists and restores tracks, a video's page trashes the video as a photo with Undo, and a track read
from a video offers no action."""

from __future__ import annotations

from collections_stub import serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import serve_tracks
from stub_video import GPX_ID, VIDEO_ID, VIDEO_URL, serve_track_page, serve_video


def _open_tab(page, app_url, kind):
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}/trash')
    page.locator(f'[data-tab={kind}]').click()
    expect(page.get_by_test_id('trash-media-row').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_trash_has_photos_and_tracks_tabs_and_no_videos_tab(stub, page, app_url):
    c = serve_collections(stub)
    _open_tab(page, app_url, 'track')
    expect(page.get_by_test_id('trash-media-row')).to_have_count(len(c.trash_tracks))
    expect(page.get_by_test_id('days-left').first).to_contain_text('left')
    expect(page.locator('[data-tab=track]')).to_contain_text(str(len(c.trash_tracks)))
    expect(page.locator('[data-tab=video]')).to_have_count(0)


def test_restoring_a_selected_track_writes_once_and_drops_the_row(stub, page, app_url):
    c = serve_collections(stub)
    n = len(c.trash_tracks)
    _open_tab(page, app_url, 'track')
    page.get_by_test_id('trash-media-row').first.click()
    page.get_by_test_id('restore').click()
    expect(page.get_by_test_id('trash-media-row')).to_have_count(n - 1, timeout=ACTION_TIMEOUT_MS)
    assert [w[:2] for w in c.writes if w[1] == 'tracks'] == [('RESTORE', 'tracks')]


def test_a_videos_page_trashes_it_as_a_photo_at_once_and_returns_to_the_videos(stub, page, app_url):
    serve_video(stub)
    serve_tracks(stub)
    sent = []
    stub.on(
        'POST',
        r'/library/photos/trash$',
        lambda request, _m: (
            sent.append(request.post_data_json)
            or {
                'dry_run': False,
                'n_photos': 1,
                'changes': {},
                'op_id': 'op-video-trash',
                'job_id': None,
            }
        ),
    )
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{VIDEO_URL}')
    page.get_by_test_id('video-trash').click()
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}/videos', timeout=ACTION_TIMEOUT_MS)
    assert [b['selection']['image_ids'] for b in sent] == [[VIDEO_ID]]
    assert sent[0]['dry_run'] is False


def test_a_gpx_track_offers_the_action_and_a_videos_own_track_does_not(stub, page, app_url):
    page.set_viewport_size({'width': 1440, 'height': 900})
    serve_track_page(stub, 'gpx')
    page.goto(f'{app_url}{LIBRARY_URL}/tracks/{GPX_ID}')
    expect(page.get_by_test_id('move-to-trash')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    serve_track_page(stub, 'video')
    page.goto(f'{app_url}{LIBRARY_URL}/tracks/trk-3')
    expect(page.get_by_test_id('track-play-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('move-to-trash')).to_have_count(0)
