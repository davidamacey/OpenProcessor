"""The trash's video and GPS-track tabs and the Move to trash action on a video's and a GPX
track's page (lane L-V4): each tab lists its own kind and restores it, the page's action asks
once and writes, and a track read from a video offers no action."""

from __future__ import annotations

from collections_stub import serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import serve_tracks
from stub_video import GPX_ID, VIDEO_URL, serve_track_page, serve_video


def _open_tab(page, app_url, kind):
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}/trash')
    page.locator(f'[data-tab={kind}]').click()
    expect(page.get_by_test_id('trash-media-row').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_tabs_count_each_kind_and_list_its_rows(stub, page, app_url):
    c = serve_collections(stub)
    _open_tab(page, app_url, 'video')
    expect(page.get_by_test_id('trash-media-row')).to_have_count(len(c.trash_videos))
    expect(page.get_by_test_id('days-left').first).to_contain_text('left')
    expect(page.locator('[data-tab=track]')).to_contain_text(str(len(c.trash_tracks)))


def test_restoring_a_selected_video_writes_once_and_drops_the_row(stub, page, app_url):
    c = serve_collections(stub)
    n = len(c.trash_videos)
    _open_tab(page, app_url, 'video')
    page.get_by_test_id('trash-media-row').first.click()
    page.get_by_test_id('restore').click()
    expect(page.get_by_test_id('trash-media-row')).to_have_count(n - 1, timeout=ACTION_TIMEOUT_MS)
    assert [w[:2] for w in c.writes if w[1] == 'videos'] == [('RESTORE', 'videos')]


def test_a_videos_page_moves_it_to_the_trash_after_one_confirm(stub, page, app_url):
    serve_video(stub)
    serve_tracks(stub)
    sent = []
    page.on(
        'request', lambda r: sent.append(r) if r.method == 'POST' and 'trash' in r.url else None
    )
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{VIDEO_URL}')
    page.get_by_test_id('move-to-trash').click()
    expect(page.get_by_test_id('move-to-trash-text')).to_be_visible()
    assert not sent
    page.get_by_role('dialog').get_by_role('button', name='Move to trash').click()
    expect(page).to_have_url(
        f'{app_url}{LIBRARY_URL}/places?view=tracks', timeout=ACTION_TIMEOUT_MS
    )
    assert len(sent) == 1
    assert sent[0].url.endswith('/library/videos/trash')
    assert sent[0].post_data_json == {'ids': ['vid-1'], 'dry_run': False}


def test_a_gpx_track_offers_the_action_and_a_videos_own_track_does_not(stub, page, app_url):
    page.set_viewport_size({'width': 1440, 'height': 900})
    serve_track_page(stub, 'gpx')
    page.goto(f'{app_url}{LIBRARY_URL}/tracks/{GPX_ID}')
    expect(page.get_by_test_id('move-to-trash')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    serve_track_page(stub, 'video')
    page.goto(f'{app_url}{LIBRARY_URL}/tracks/trk-3')
    expect(page.get_by_test_id('track-play-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('move-to-trash')).to_have_count(0)
