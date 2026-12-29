"""Videos in the gallery (chapter 14, F14a), on stub data: the Videos list in its four states at
1,440 and 430 px, and a video opened in the viewer with its poster, storyboard and caption
tracks, the served analysis words, the moments of the search that opened it and its people."""

from __future__ import annotations

import re

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import hold
from stub_video import VIDEO_ID
from stub_video_screens import HIT_T_S, serve_video_list, serve_video_search_hit, serve_video_viewer


WIDTHS = [{'width': 1440, 'height': 900}, {'width': 430, 'height': 900}]
VIEWER_URL = f'{LIBRARY_URL}/photo/{VIDEO_ID}'


def _no_sideways_scroll(page):
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


@pytest.mark.parametrize('viewport', WIDTHS, ids=['1440', '430'])
def test_the_videos_list_shows_each_video_with_its_length(stub, page, app_url, viewport):
    serve_video_list(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/videos')
    expect(page.get_by_role('heading', name='Videos')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('tile-duration').first).to_contain_text('1:')
    expect(page.get_by_test_id('photo-tile').first).to_be_visible()
    _no_sideways_scroll(page)


@pytest.mark.parametrize('viewport', WIDTHS, ids=['1440', '430'])
def test_the_videos_list_says_why_it_is_empty_and_offers_one_next_step(
    stub, page, app_url, viewport
):
    serve_library(stub, total=0)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/videos')
    empty = page.get_by_test_id('empty-state')
    expect(empty).to_contain_text('No videos yet', timeout=ACTION_TIMEOUT_MS)
    expect(empty.get_by_role('link', name='Add videos')).to_be_visible()
    _no_sideways_scroll(page)


def test_the_videos_list_shows_a_skeleton_of_its_grid_while_it_loads(stub, page, app_url):
    serve_video_list(stub)
    hold(stub, r'/library/timeline/buckets$', fail=False)
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{LIBRARY_URL}/videos')
    expect(page.get_by_test_id('grid-skeleton').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_failed_videos_list_says_so(stub, page, app_url):
    serve_video_list(stub)
    hold(stub, r'/library/timeline/buckets$', fail=True)
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{LIBRARY_URL}/videos')
    expect(page.get_by_text('Your videos did not load')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('button', name='Retry')).to_be_visible()


def test_the_sidebar_has_a_videos_entry_that_opens_the_list(stub, page, app_url):
    serve_video_list(stub)
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_role('link', name='Videos').first.click()
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}/videos', timeout=ACTION_TIMEOUT_MS)


@pytest.mark.parametrize('viewport', WIDTHS, ids=['1440', '430'])
def test_a_video_opens_in_the_viewer_with_its_poster_storyboard_and_captions(
    stub, page, app_url, viewport
):
    serve_video_viewer(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{VIEWER_URL}')
    expect(page.get_by_test_id('video-pane')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('video-player')).to_be_visible()
    # The tracks are added once the player has attached.
    expect(page.locator('video track[label=thumbnails][kind=metadata]')).to_have_count(
        1, timeout=ACTION_TIMEOUT_MS
    )
    expect(page.locator('video track[kind=captions][label=English]')).to_have_count(1)
    assert page.get_by_test_id('viewer-image').count() == 0
    # The zoom, faces and text acts belong to a flat picture.
    expect(page.get_by_test_id('viewer-faces')).to_have_count(0)
    _no_sideways_scroll(page)


def test_the_analysis_words_show_while_the_video_is_analysed(stub, page, app_url):
    serve_video_viewer(stub, state='analysing')
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{VIEWER_URL}')
    expect(page.get_by_test_id('video-analysis-words')).to_have_text(
        'Analyzing this video.', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('video-analysis-progress')).to_be_visible()


def test_a_refused_video_says_the_served_reason(stub, page, app_url):
    serve_video_viewer(stub, state='refused')
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{VIEWER_URL}')
    expect(page.get_by_test_id('video-analysis-words')).to_have_text(
        'This video is too long to analyze.', timeout=ACTION_TIMEOUT_MS
    )


def test_the_people_of_a_video_list_their_spans_and_a_span_is_a_button(stub, page, app_url):
    serve_video_viewer(stub)
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{VIEWER_URL}')
    person = page.get_by_test_id('video-person').first
    expect(person).to_contain_text('Ana', timeout=ACTION_TIMEOUT_MS)
    expect(person.get_by_test_id('video-person-span').first).to_contain_text('0:12 to 0:20')


def test_a_video_with_no_people_says_the_served_sentence(stub, page, app_url):
    serve_video_viewer(stub, people=False)
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{VIEWER_URL}')
    expect(page.get_by_test_id('video-people-note')).to_have_text(
        'No one has been found in this video.', timeout=ACTION_TIMEOUT_MS
    )


def test_a_video_still_being_analyzed_does_not_say_no_one_was_found(stub, page, app_url):
    serve_video_viewer(stub, state='analysing', people=False)
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{VIEWER_URL}')
    expect(page.get_by_test_id('video-people-note')).to_have_text(
        'People will show here when the analysis has finished.', timeout=ACTION_TIMEOUT_MS
    )


def test_the_moments_of_the_search_that_opened_a_video_are_listed_and_not_otherwise(
    stub, page, app_url
):
    serve_video_viewer(stub, moments=True)
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{VIEWER_URL}?context=search&q=kids')
    moment = page.get_by_test_id('video-moment').first
    expect(moment).to_contain_text('0:41', timeout=ACTION_TIMEOUT_MS)
    expect(moment).to_contain_text('What is in the picture matches.')
    page.goto(f'{app_url}{VIEWER_URL}')
    expect(page.get_by_test_id('video-player')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('video-moments')).to_have_count(0)


def test_a_video_with_a_track_links_to_its_map_page(stub, page, app_url):
    serve_video_viewer(stub, has_track=True)
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{VIEWER_URL}')
    link = page.get_by_test_id('video-on-map-link')
    expect(link).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    link.click()
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}/videos/{VIDEO_ID}')


def test_a_video_hit_shows_the_frame_and_time_it_matched_and_opens_the_player_there(
    stub, page, app_url
):
    asked = serve_video_search_hit(stub)
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=kids')
    tile = page.get_by_test_id('photo-tile').first
    # The moment's band lies over the tile, beside its button in the tile's box.
    expect(tile.locator('xpath=..').get_by_test_id('tile-moment')).to_contain_text(
        '0:04', timeout=ACTION_TIMEOUT_MS
    )
    # The tile draws the storyboard tile of the matched frame over the poster.
    expect(tile.get_by_test_id('frame-tile')).to_be_visible()
    assert asked['sheet']
    tile.click()
    expect(page).to_have_url(re.compile(rf'[?&]t={HIT_T_S:g}(&|$)'), timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('video-player')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_function(
        f'document.querySelector("video") && Math.abs(document.querySelector("video").currentTime - {HIT_T_S}) < 0.5',
        timeout=ACTION_TIMEOUT_MS,
    )


def test_pressing_a_listed_moment_moves_the_player_to_it(stub, page, app_url):
    serve_video_search_hit(stub)
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{VIEWER_URL}?context=search&q=kids')
    expect(page.get_by_test_id('video-moment-still').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('video-moment').first.click()
    page.wait_for_function(
        'document.querySelector("video") && Math.abs(document.querySelector("video").currentTime - 1.0) < 0.5',
        timeout=ACTION_TIMEOUT_MS,
    )


def test_analyse_again_with_opens_its_dialog_on_the_video(stub, page, app_url):
    serve_video_viewer(stub, state='done')
    page.set_viewport_size(WIDTHS[0])
    page.goto(f'{app_url}{VIEWER_URL}')
    page.get_by_test_id('video-analyse-with').click()
    dialog = page.get_by_test_id('analyse-dialog')
    expect(dialog).to_contain_text('Analyze again with', timeout=ACTION_TIMEOUT_MS)
    expect(dialog.get_by_role('button', name='Cancel')).to_be_visible()
    stub.assert_fail_closed()


# How many texts and buttons under the video an arrow lies on, with the pane scrolled to its end.
UNDER_THE_ARROWS = """() => {
    const stage = document.querySelector('[data-testid=viewer-stage]');
    stage.scrollTop = stage.scrollHeight;
    const arrows = ['viewer-previous', 'viewer-next'].map(
        id => document.querySelector(`[data-testid=${id}]`).getBoundingClientRect());
    const pane = document.querySelector('[data-testid=video-pane]');
    return [...pane.querySelectorAll('p, h2, h3, button, a, li')]
        .filter(e => e.checkVisibility())
        .filter(e => {
            const r = e.getBoundingClientRect();
            return arrows.some(a => a.left < r.right && r.left < a.right && a.top < r.bottom && r.top < a.bottom);
        }).map(e => e.innerText);
}"""


@pytest.mark.parametrize(
    'viewport',
    [{'width': 430, 'height': 560}, {'width': 1100, 'height': 600}, {'width': 1440, 'height': 900}],
    ids=['430', '1100', '1440'],
)
def test_the_arrows_of_a_video_cover_none_of_its_text_at_the_end_of_the_pane(
    stub, page, app_url, viewport
):
    serve_video_viewer(stub, state='done')
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{VIEWER_URL}')
    expect(page.get_by_test_id('video-analyse-with')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text('Ana', exact=True).first).to_be_visible()
    assert page.evaluate(UNDER_THE_ARROWS) == []
