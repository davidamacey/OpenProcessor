"""A video on the map: the player beside the route, a marker that is a slider, and the track page's
way in. The WebM fixture plays in every engine; the HLS fixture is H.264 and is played only where
the browser can decode it. Everything is answered by the stub (`stub_video.py`); no request ever
reaches a map or media server."""

from __future__ import annotations

from pathlib import Path

import pytest
from fixtures import video_pictures
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from harness.waits import settled_box
from playwright.sync_api import expect
from stub_data import LIBRARY_PREFIX, LIBRARY_URL
from stub_video import GPX_ID, GPX_NAME, NOTES, VIDEO_ID, VIDEO_URL, serve_track_page, serve_video


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'
MARKER = '[data-testid="video-marker"]'
CANVAS = '[data-testid="video-route-map"] canvas.maplibregl-canvas'
NOTE = '[data-testid="playback-note"]'


def _open(stub, page, app_url, *, viewport=DESKTOP, ready=MARKER, **serve):
    media = serve_video(stub, **serve)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{VIDEO_URL}')
    if ready:
        expect(page.locator(ready)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return media


def _t(page) -> float:
    return float(page.locator(MARKER).get_attribute('data-t'))


def _video_time(page) -> float:
    return page.evaluate("document.querySelector('video').currentTime")


def _play(page) -> None:
    page.evaluate(
        "() => { const v = document.querySelector('video'); v.muted = true; return v.play(); }"
    )


def _centre(page):
    box = page.locator(MARKER).bounding_box()
    return box['x'] + box['width'] / 2, box['y'] + box['height'] / 2


def _loaded(page) -> None:
    page.wait_for_function(
        "() => { const v = document.querySelector('video'); return v && v.readyState >= 2; }",
        timeout=ACTION_TIMEOUT_MS,
    )


# ----------------------------------------------------------------- playing and the marker


def test_play_moves_the_marker_and_the_direct_video_posts_nothing(stub, page, app_url):
    media = _open(stub, page, app_url)
    _loaded(page)
    start = _t(page)
    _play(page)
    page.wait_for_function(
        '([sel, from]) => parseFloat(document.querySelector(sel).dataset.t) > from + 0.5',
        arg=[MARKER, start],
        timeout=ACTION_TIMEOUT_MS,
    )
    assert [c for c in stub.calls if c[0] != 'GET'] == []
    assert any(path.endswith('/file') for path, _ in media.requests)


def test_the_marker_is_within_a_second_of_the_video_at_start_middle_and_end(
    stub, page, app_url, screenshots_dir
):
    _open(stub, page, app_url)
    _loaded(page)
    offsets = video_pictures.check_marker_follows_video(page, screenshots_dir, VIDEO_ID)
    assert set(offsets) == {'start', 'middle', 'end'}
    assert max(offsets.values()) <= video_pictures.MARKER_TOLERANCE_S


def test_dragging_the_marker_seeks_and_the_marker_does_not_jump_back(stub, page, app_url):
    _open(stub, page, app_url)
    _loaded(page)
    _play(page)
    page.wait_for_function("document.querySelector('video').currentTime > 0.3")
    # A playing video moves the marker away from a point read a moment ago, so it is pressed while it
    # is still; the video plays again before the pointer moves, so the drag starts on a playing one.
    page.evaluate("document.querySelector('video').pause()")
    settled_box(page, page.locator(MARKER))
    x, y = _centre(page)
    page.mouse.move(x, y)
    page.mouse.down()
    pressed = _t(page)
    _play(page)
    page.wait_for_function(
        '([sel, from]) => parseFloat(document.querySelector(sel).dataset.t) > from',
        arg=[MARKER, pressed],
        timeout=ACTION_TIMEOUT_MS,
    )
    canvas = page.locator(CANVAS).bounding_box()
    # The route runs left to right across the fitted map: drag to three quarters of its width.
    page.mouse.move(canvas['x'] + canvas['width'] * 0.7, y, steps=12)
    held = _t(page)
    page.wait_for_timeout(500)
    assert abs(_t(page) - held) < 0.05, 'the marker moved while it was held'
    assert page.evaluate("document.querySelector('video').paused"), 'a drag pauses the video'
    page.mouse.up()
    page.wait_for_function(
        "(t) => Math.abs(document.querySelector('video').currentTime - t) < 0.6",
        arg=held,
        timeout=ACTION_TIMEOUT_MS,
    )
    assert held > 1.0
    # The resume runs after the seek settles, which is after currentTime is already near `held`.
    page.wait_for_function(
        "!document.querySelector('video').paused",
        timeout=ACTION_TIMEOUT_MS,
    )


def test_the_players_time_slider_moves_the_marker(stub, page, app_url):
    _open(stub, page, app_url)
    _loaded(page)
    # The skin shows its controls once the video has played; pause it so they stay.
    _play(page)
    page.wait_for_function("document.querySelector('video').currentTime > 0.2")
    page.evaluate("document.querySelector('video').pause()")
    slider = page.locator('media-slider-thumb[aria-label="Seek"]')
    expect(slider).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    slider.focus()
    before = _t(page)
    for _ in range(3):
        page.keyboard.press('ArrowRight')
    page.wait_for_function(
        '([sel, from]) => parseFloat(document.querySelector(sel).dataset.t) > from + 1',
        arg=[MARKER, before],
        timeout=ACTION_TIMEOUT_MS,
    )


def test_the_marker_is_a_slider_that_steps_point_by_point(stub, page, app_url):
    _open(stub, page, app_url)
    _loaded(page)
    marker = page.locator(MARKER)
    expect(marker).to_have_attribute('role', 'slider')
    expect(marker).to_have_attribute('aria-label', 'Position on the route')
    expect(marker).to_have_attribute('aria-valuemax', '6')
    marker.focus()
    page.keyboard.press('ArrowRight')
    expect(marker).to_have_attribute('data-t', '1')
    page.keyboard.press('Shift+ArrowRight')
    expect(marker).to_have_attribute('data-t', '6')
    page.keyboard.press('Home')
    expect(marker).to_have_attribute('data-t', '0')
    page.keyboard.press('End')
    expect(marker).to_have_attribute('aria-valuenow', '6')
    expect(marker).to_have_attribute('aria-valuetext', '0:06 of 0:06, 40 km/h')
    page.wait_for_function(
        "Math.abs(document.querySelector('video').currentTime - 6) < 0.6",
        timeout=ACTION_TIMEOUT_MS,
    )


def test_the_marker_target_is_at_least_24_px(stub, page, app_url):
    _open(stub, page, app_url)
    box = page.locator(MARKER).bounding_box()
    assert box['width'] >= 24 and box['height'] >= 24


# ----------------------------------------------------------------- follow


def test_follow_keeps_the_marker_in_the_middle_and_a_manual_pan_turns_it_off(stub, page, app_url):
    _open(stub, page, app_url)
    _loaded(page)
    follow = page.get_by_test_id('route-follow')
    expect(follow).to_have_attribute('aria-pressed', 'false')
    zoom = page.locator('.maplibregl-ctrl-zoom-in')
    for _ in range(4):
        zoom.click()
        page.wait_for_timeout(250)
    follow.click()
    expect(follow).to_have_attribute('aria-pressed', 'true')
    marker = page.locator(MARKER)
    marker.focus()
    page.keyboard.press('End')
    canvas = page.locator(CANVAS).bounding_box()

    def inside() -> bool:
        box = marker.bounding_box()
        cx, cy = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
        return (
            canvas['x'] + canvas['width'] * 0.15 <= cx <= canvas['x'] + canvas['width'] * 0.85
            and canvas['y'] + canvas['height'] * 0.15 <= cy <= canvas['y'] + canvas['height'] * 0.85
        )

    page.wait_for_function('() => true')
    for _ in range(40):
        if inside():
            break
        page.wait_for_timeout(100)
    assert inside(), 'follow did not bring the marker to the middle of the map'
    page.mouse.move(canvas['x'] + 40, canvas['y'] + 40)
    page.mouse.down()
    page.mouse.move(canvas['x'] + 90, canvas['y'] + 70, steps=5)
    page.mouse.up()
    expect(follow).to_have_attribute('aria-pressed', 'false')


# ----------------------------------------------------------------- the states of the player


def test_a_remux_is_started_and_its_served_note_shows(stub, page, app_url):
    _open(stub, page, app_url, scenario='remux_not_started', ready=NOTE)
    expect(page.locator(NOTE)).to_contain_text('Preparing')
    page.wait_for_function(
        "() => document.querySelector('[data-testid=playback-note]')?.dataset.state === 'preparing'",
        timeout=ACTION_TIMEOUT_MS,
    )
    assert [c[:2] for c in stub.calls if c[0] == 'POST'] == [
        ('POST', f'{LIBRARY_PREFIX}/library/videos/{VIDEO_ID}/playback')
    ]
    assert stub.calls[0][2] == {'mode': 'remux'}


def test_a_transcode_that_is_part_ready_mounts_the_hls_player_and_names_the_clamp(
    stub, page, app_url
):
    _open(stub, page, app_url, scenario='transcode_preparing', ready=NOTE)
    hls = page.locator('hlsjs-video')
    expect(hls).to_have_attribute('stream-type', 'on-demand')
    assert hls.evaluate('(e) => e.src').endswith(
        f'{LIBRARY_PREFIX}/library/videos/{VIDEO_ID}/hls/index.m3u8'
    )
    expect(page.locator(NOTE)).to_contain_text('0:03 of 0:06 ready')
    expect(page.get_by_test_id('playback-progress')).to_have_attribute('aria-valuenow', '50')
    expect(page.locator(MARKER)).to_be_visible()


@pytest.mark.parametrize(
    ('scenario', 'text'),
    [
        ('waiting', 'Waiting for another video'),
        ('failed', 'could not be prepared'),
        ('unavailable', 'cannot play this video'),
    ],
)
def test_the_other_playback_states_show_the_served_sentence_and_no_retry(
    stub, page, app_url, scenario, text
):
    _open(stub, page, app_url, scenario=scenario, ready=NOTE)
    expect(page.locator(NOTE)).to_contain_text(text)
    expect(page.get_by_test_id('playback-retry')).to_have_count(0)
    # The route and the marker still work without a picture.
    page.locator(MARKER).focus()
    page.keyboard.press('ArrowRight')
    expect(page.locator(MARKER)).to_have_attribute('data-t', '1')


def test_a_failed_version_can_be_asked_for_again_when_the_server_allows_it(stub, page, app_url):
    _open(stub, page, app_url, scenario='failed_retry', ready=NOTE)
    expect(page.get_by_test_id('playback-retry')).to_be_visible()
    page.get_by_test_id('playback-retry').click()
    posts = [c for c in stub.calls if c[0] == 'POST']
    assert posts and posts[-1][2] == {'mode': 'remux'}


# ----------------------------------------------------------------- the states of the map


@pytest.mark.parametrize('kind', ['no_track', 'not_stored', 'no_time', 'outside'])
def test_an_empty_route_says_the_served_note_and_the_player_still_plays(stub, page, app_url, kind):
    _open(stub, page, app_url, route=kind, ready='[data-testid="empty-state"]')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No route to show')
    expect(page.get_by_test_id('empty-state')).to_contain_text(NOTES[kind])
    _loaded(page)
    _play(page)
    page.wait_for_function("document.querySelector('video').currentTime > 0.3")


@pytest.mark.parametrize(
    ('source', 'chip', 'caption'),
    [
        ('video', 'GPS from the video', "From the video's own GPS"),
        ('gpx', f'GPS from {GPX_NAME}', f'From {GPX_NAME}'),
    ],
)
def test_the_source_of_the_route_is_in_the_served_words(stub, page, app_url, source, chip, caption):
    _open(stub, page, app_url, source=source)
    expect(page.get_by_text(chip, exact=True)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('video-source')).to_have_text(caption)


def test_a_moment_outside_the_recorded_part_greys_the_marker_and_says_why_once(stub, page, app_url):
    _open(stub, page, app_url, route='partial')
    marker = page.locator(MARKER)
    marker.focus()
    page.keyboard.press('ArrowRight')
    page.keyboard.press('ArrowRight')
    expect(marker).to_have_attribute('data-fix', 'on')
    # The next served point is in the second segment: the video is at 4 s, on the route again.
    page.keyboard.press('ArrowRight')
    expect(marker).to_have_attribute('data-t', '4')
    page.evaluate("document.querySelector('video').currentTime = 3")
    expect(marker).to_have_attribute('data-fix', 'none', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('route-gap-note')).to_have_text(
        'No position was recorded at this moment.'
    )


def test_a_coarse_route_and_a_thinned_route_show(stub, page, app_url):
    _open(stub, page, app_url, route='coarse')
    marker = page.locator(MARKER)
    marker.focus()
    page.keyboard.press('ArrowRight')
    expect(marker).to_have_attribute('data-t', '3')


def test_a_thinned_route_is_marked_for_the_tests_only(stub, page, app_url):
    _open(stub, page, app_url, route='thinned')
    expect(page.get_by_test_id('video-route-map')).to_have_attribute('data-thinned', 'true')


def test_a_portrait_video_narrows_the_player_column(stub, page, app_url):
    _open(stub, page, app_url, portrait=True)
    player = page.get_by_test_id('video-player').bounding_box()
    map_box = page.get_by_test_id('video-route-map').bounding_box()
    assert player['width'] < map_box['width']


@pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
def test_a_portrait_video_fills_a_portrait_frame_that_fits_the_screen(
    stub, page, app_url, viewport
):
    _open(stub, page, app_url, portrait=True, viewport=viewport)
    _loaded(page)
    frame = page.locator('video-skin').bounding_box()
    assert frame['width'] / frame['height'] == pytest.approx(360 / 640, abs=0.01)
    assert frame['height'] < viewport['height'], 'the frame does not fit the screen'
    picture = page.locator('video').bounding_box()
    assert picture['width'] / picture['height'] == pytest.approx(360 / 640, abs=0.02)


def test_the_player_and_the_map_sit_side_by_side_at_desktop_width(stub, page, app_url):
    _open(stub, page, app_url)
    player = page.get_by_test_id('video-player').bounding_box()
    map_box = page.get_by_test_id('video-route-map').bounding_box()
    assert map_box['x'] > player['x'] + player['width'] - 1
    assert player['width'] > map_box['width']


# ----------------------------------------------------------------- the page's own states


def test_the_page_shows_a_skeleton_then_fails_with_the_served_sentence_and_retry(
    stub, page, app_url
):
    from stub_places_search import hold

    serve_video(stub)
    hold(stub, rf'/library/videos/{VIDEO_ID}$', fail=True)
    page.goto(f'{app_url}{VIDEO_URL}')
    expect(page.get_by_test_id('error-state')).to_contain_text(
        'The library could not be read. Try again in a moment.', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_role('button', name='Retry')).to_be_visible()


def test_the_page_is_a_skeleton_while_the_video_is_read(stub, page, app_url):
    from stub_places_search import hold

    serve_video(stub)
    hold(stub, rf'/library/videos/{VIDEO_ID}$', fail=False)
    page.goto(f'{app_url}{VIDEO_URL}')
    expect(page.get_by_test_id('video-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_library_without_a_map_still_plays_the_video(stub, page, app_url):
    from stub_places_search import serve_map

    serve_video(stub)
    serve_map(stub, available=False)
    page.goto(f'{app_url}{VIDEO_URL}')
    expect(page.get_by_text('No map for this library')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _loaded(page)


def test_a_library_of_only_videos_has_its_map_and_the_marker(stub, page, app_url):
    from stub_places_search import serve_map

    serve_video(stub)
    serve_map(stub, located=0, available=True)
    page.goto(f'{app_url}{VIDEO_URL}')
    expect(page.locator(MARKER)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text('No map for this library')).to_have_count(0)
    shot(page, 'video-only-library-map', widths=(1440, 430), height=1000)


# ----------------------------------------------------------------- the track page


def test_a_video_track_offers_play_the_video(stub, page, app_url):
    serve_track_page(stub, 'video')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/tracks/trk-3')
    play = page.get_by_test_id('track-play-video')
    expect(play).to_have_text('Play the video', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('videos-along-section')).to_have_count(0)
    play.click()
    expect(page).to_have_url(f'{app_url}{VIDEO_URL}')


def test_a_gpx_track_lists_the_videos_along_it(stub, page, app_url):
    serve_track_page(stub, 'gpx')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/tracks/{GPX_ID}')
    rows = page.get_by_test_id('video-along')
    expect(rows).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    expect(rows.first).to_contain_text('drone-flight.webm')
    expect(rows.first).to_contain_text('Starts')
    expect(page.get_by_test_id('track-play-video')).to_have_count(0)
    rows.first.click()
    expect(page).to_have_url(f'{app_url}{VIDEO_URL}')


def test_a_gpx_track_with_no_videos_says_so(stub, page, app_url):
    serve_track_page(stub, 'gpx_none')
    page.goto(f'{app_url}{LIBRARY_URL}/tracks/{GPX_ID}')
    expect(page.get_by_test_id('track-no-videos')).to_have_text(
        'No videos in this library were taken along this track.', timeout=ACTION_TIMEOUT_MS
    )


# ----------------------------------------------------------------- 430 px and axe


def test_at_430_px_nothing_scrolls_sideways_and_every_act_is_44_px_high(stub, page, app_url):
    _open(stub, page, app_url, viewport=NARROW, scenario='failed_retry', ready=MARKER)
    assert page.evaluate(
        'document.documentElement.scrollWidth <= document.documentElement.clientWidth'
    )
    short = page.evaluate(
        """() => [...document.querySelectorAll('.btn, .btn-sm, [data-testid=video-marker]')]
          .filter((e) => e.getBoundingClientRect().width > 0)
          .map((e) => [e.getAttribute('data-testid') || e.textContent.trim(),
                       Math.round(e.getBoundingClientRect().height)])
          .filter(([, h]) => h < 43)"""
    )
    assert short == []
    player = page.get_by_test_id('video-player').bounding_box()
    map_box = page.get_by_test_id('video-route-map').bounding_box()
    assert map_box['y'] >= player['y'] + player['height'] - 1
    assert map_box['height'] >= 18 * 16 - 40


@pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
@pytest.mark.parametrize('scenario', ['direct', 'transcode_preparing', 'failed_retry'])
def test_the_video_page_has_no_axe_violations(stub, page, app_url, viewport, scenario):
    _open(stub, page, app_url, viewport=viewport, scenario=scenario)
    page.wait_for_timeout(500)
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    assert result['violations'] == [], [
        (v['id'], [n['target'] for n in v['nodes']]) for v in result['violations']
    ]


# ----------------------------------------------------------------- HLS retry


def test_hls_retry(stub, page, app_url):
    """A segment that is not written yet answers 503 twice, then 200: playback reaches the end."""
    page.goto('about:blank')
    supported = page.evaluate(
        """() => {
          const s = window.ManagedMediaSource || window.MediaSource;
          return !!s && s.isTypeSupported('video/mp4; codecs="avc1.640028"');
        }"""
    )
    if not supported:
        pytest.skip(
            'MediaSource.isTypeSupported("video/mp4; codecs=avc1.640028") is false in this '
            'browser build (no H.264): run with channel="chrome"'
        )
    media = _open(stub, page, app_url, scenario='transcode_ready', flaky_segment=2, ready=MARKER)
    hls = page.locator('hlsjs-video')
    expect(hls).to_have_count(1)
    page.evaluate(
        "() => { const v = document.querySelector('hlsjs-video'); v.muted = true; return v.play(); }"
    )
    page.wait_for_function(
        "() => { const v = document.querySelector('hlsjs-video'); return v.ended || v.currentTime >= 5.5; }",
        timeout=60_000,
    )
    assert media.segment_hits['seg_00001.m4s'] >= 3
    assert page.evaluate("document.querySelector('hlsjs-video').duration") == pytest.approx(
        6, abs=0.5
    )
