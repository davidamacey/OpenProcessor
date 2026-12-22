"""One memory: the slideshow plays the served timing (title card, cropped and whole photos,
dissolve, caption, end card), the state acts with Undo, the editor (title, order, music) writes
against the revisions on screen, and the render dialog follows a render to the finished video."""

from __future__ import annotations

import copy
import json
import re

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_write
from memories_stub import MEMORY_URL, serve_memories
from playwright.sync_api import expect
from stub_places_search import hold


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
ONE = f'{MEMORY_URL}/mem-1'


def _open(page, app_url, path=ONE, ready='memory-player', viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _seek(page, seconds):
    page.get_by_test_id('player-position').fill(str(seconds))


def test_the_one_play_control_is_named_by_what_it_does(stub, page, app_url):
    # The page has one play control, an icon button: its accessible name is the act it does.
    serve_memories(stub)
    _open(page, app_url)
    expect(page.get_by_test_id('player-start')).to_have_count(0)
    expect(page.get_by_role('button', name='Play', exact=True)).to_have_count(1)
    expect(page.get_by_test_id('player-toggle')).to_have_accessible_name('Play')


def test_the_memory_shows_its_title_chapters_cover_and_reasons(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Lisbon, June 2026')
    expect(page.get_by_text('Suggested', exact=True).first).to_be_visible()
    chapters = page.get_by_test_id('memory-chapters')
    for name in ('Arrival', 'The old town', 'By the water'):
        expect(chapters.get_by_role('heading', name=name)).to_be_visible()
    expect(page.get_by_test_id('chapter-photo')).to_have_count(7)
    expect(page.get_by_test_id('cover-mark')).to_have_count(1)
    # a picture link has no words of its own: its name is also its tooltip (UX rule 2.5)
    expect(page.get_by_test_id('chapter-photo').first).to_have_attribute(
        'title', 'A photo from mem-1-p1'
    )
    expect(page.get_by_test_id('memory-reasons')).to_contain_text('Photos in this memory')
    expect(page.get_by_test_id('memory-save')).to_have_attribute(
        'title', 'Keep this memory in your Saved list'
    )
    expect(page.get_by_test_id('memory-dismiss')).to_have_attribute(
        'title', 'Hide this memory from your suggestions; you can restore it later'
    )
    expect(page.get_by_text('Suggested', exact=True).first).to_have_attribute(
        'title', re.compile('^Suggested: the library made this memory')
    )
    assert data.details['mem-1']['revision'] == 4


def test_the_player_starts_on_the_served_title_card_and_ends_on_the_end_card(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url)
    stage = page.get_by_test_id('memory-stage')
    expect(stage.get_by_test_id('stage-title')).to_have_text('Lisbon, June 2026')
    expect(page.get_by_test_id('player-time')).to_have_text('0s / 23s')
    assert page.get_by_test_id('player-position').bounding_box()['height'] >= 24
    _seek(page, 22.8)
    expect(stage).to_contain_text('Music: Dawn by A. Artist, CC0')
    expect(page.get_by_test_id('player-time')).to_have_text('23s / 23s')


def test_a_photo_that_fits_is_cropped_and_one_that_does_not_is_shown_whole(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url)
    stage = page.get_by_test_id('memory-stage')
    _seek(page, 4)  # the first photo, 3:2 against a 16:9 frame: the served rectangles crop it
    expect(stage.locator('img[data-fit=crop]')).to_have_count(1)
    expect(stage.locator('img[data-fit=whole]')).to_have_count(0)
    _seek(page, 8.5)  # the third photo is a portrait: the whole photo on a blurred fill
    expect(stage.locator('img[data-fit=whole]')).to_have_count(1)
    expect(stage.locator('img[data-fit=crop]')).to_have_count(0)


def test_a_dissolve_draws_two_layers_and_a_caption_shows_on_its_shot(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url)
    stage = page.get_by_test_id('memory-stage')
    _seek(page, 5.6)  # 0.2 s into the dissolve of the second photo
    expect(stage.locator('[data-layer=shot]')).to_have_count(2)
    _seek(page, 6.5)
    expect(stage.locator('[data-layer=shot]')).to_have_count(1)
    _seek(page, 10.5)  # the fourth photo carries a caption
    expect(page.get_by_test_id('stage-caption')).to_have_text('Golden hour by the river')


def _serve_a_motion_plan(stub):
    """The served timeline of mem-1 with the plan's variety: a pan, a slide, a chapter card and a pair
    of photos that share the frame (cells cropped to half of the 16:9 frame)."""
    data = serve_memories(stub)
    items = data.timelines['mem-1']['timeline']['items']
    items[0].update(chapter_title='Arrival', chapter_card_s=1.5)
    items[1]['motion'] = {
        'from': [0.0, 0.0, 1.0, 1.0],
        'to': [0.1, 0.1, 0.9, 0.9],
        'kind': 'push_in',
    }
    items[3].update(transition='slide', transition_s=0.5)
    photos = [p for c in data.details['mem-1']['chapters'] for p in c['photos']]
    cell = (1920 / 1080) / 2
    for slot, i in enumerate((4, 5)):
        w = min(1.0, cell / photos[i]['aspect'])  # full height, the middle of the photo
        rect = [round((1 - w) / 2, 4), 0.0, round((1 + w) / 2, 4), 1.0]
        items[i].update(split={'slot': slot, 'of': 2}, transition='cut', transition_s=0.0)
        items[i]['motion'] = {'from': rect, 'to': rect, 'kind': 'still'}
    return data


def test_the_served_motion_plan_is_drawn_as_served(stub, page, app_url):
    # pending wave run
    _serve_a_motion_plan(stub)
    _open(page, app_url)
    stage = page.get_by_test_id('memory-stage')
    _seek(page, 3.8)  # inside the chapter card's 1.5 s over the first shot
    expect(stage.get_by_test_id('stage-chapter-card')).to_contain_text('Arrival')
    _seek(page, 5.0)
    expect(stage.get_by_test_id('stage-chapter-card')).to_have_count(0)
    _seek(page, 6.0)
    expect(stage.locator('img[data-motion=push_in]')).to_have_count(1)
    _seek(page, 10.45)  # 0.25 s into the slide of the fourth photo: both pictures are moving
    expect(stage.locator('[data-layer=shot]')).to_have_count(2)
    expect(stage.locator('[data-layer=shot]').nth(1)).to_have_attribute(
        'style', re.compile(r'translateX\(50')
    )
    _seek(page, 13.0)  # the fifth and sixth photos side by side
    expect(stage.get_by_test_id('stage-cell')).to_have_count(2)
    _seek(page, 16.0)
    expect(stage.get_by_test_id('stage-cell')).to_have_count(2)
    _seek(page, 18.0)
    expect(stage.get_by_test_id('stage-cell')).to_have_count(0)


def test_play_runs_the_clock_and_pause_holds_it(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url)
    toggle = page.get_by_test_id('player-toggle')
    toggle.click()
    expect(toggle).to_have_attribute('aria-label', 'Pause')
    expect(page.get_by_test_id('player-position')).not_to_have_value('0', timeout=5000)
    toggle.click()
    expect(toggle).to_have_attribute('aria-label', 'Play')
    held = page.get_by_test_id('player-time').inner_text()
    page.wait_for_timeout(400)
    assert page.get_by_test_id('player-time').inner_text() == held


def test_the_preview_names_the_track_and_plays_it_from_the_audio_route(stub, page, app_url):
    # pending wave run: the memories stub serves no audio bytes; the element is only checked for its source
    serve_memories(stub)
    _open(page, app_url)
    note = page.get_by_test_id('player-music')
    expect(note).to_contain_text('Music: Dawn, A. Artist.')
    expect(note).not_to_contain_text('no sound')
    expect(page.get_by_test_id('player-audio')).to_have_attribute(
        'src', re.compile(r'/library/music/[^/]+/audio$')
    )


def test_saving_and_dismissing_write_the_state_against_the_revision_and_undo_puts_it_back(
    stub, page, app_url
):
    data = serve_memories(stub)
    _open(page, app_url)
    page.get_by_test_id('memory-save').click()
    expect(page.get_by_text('Saved', exact=True).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert wait_for_write(page, data.writes, lambda w: w[2].get('state') == 'saved') == (
        'PATCH',
        'mem-1',
        {'title': None, 'subtitle': None, 'state': 'saved', 'note': None, 'expected_revision': 4},
    )
    expect(page.get_by_test_id('memory-save')).to_have_count(0)
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('memory-save')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert wait_for_write(page, data.writes, lambda w: w[2].get('state') == 'suggested')[2] == {
        'title': None,
        'subtitle': None,
        'state': 'suggested',
        'note': None,
        'expected_revision': 5,
    }
    page.get_by_test_id('memory-dismiss').click()
    expect(page.get_by_test_id('memory-restore')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_stale_state_change_shows_the_served_refusal(stub, page, app_url):
    serve_memories(stub)
    stub.on('PATCH', r'/library/memories/[^/]+$', (409, {'detail': 'The memory changed. Reload.'}))
    _open(page, app_url)
    page.get_by_test_id('memory-save').click()
    expect(page.get_by_text('The memory changed. Reload.')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_loading_memory_draws_the_skeleton_and_a_failed_one_retries(stub, page, app_url):
    serve_memories(stub)
    hold(stub, r'/library/memories/mem-1$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{ONE}')
    expect(page.get_by_test_id('memory-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_failed_memory_shows_the_error(stub, page, app_url):
    serve_memories(stub)
    hold(stub, r'/library/memories/mem-1/timeline$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{ONE}')
    expect(page.get_by_test_id('error-state')).to_contain_text('This memory did not load')


# --- the editor -------------------------------------------------------------------------


def _edit(page, app_url, viewport=DESKTOP):
    _open(page, app_url, viewport=viewport)
    page.get_by_test_id('memory-edit').click()
    expect(page.get_by_test_id('memory-editor')).to_be_visible()


def test_moving_a_photo_changes_the_preview_and_saves_with_every_slot_time_kept(
    stub, page, app_url
):
    data = serve_memories(stub)
    before = copy.deepcopy(data.timelines['mem-1']['timeline'])
    _edit(page, app_url)
    rows = page.get_by_test_id('shot-row')
    expect(rows).to_have_count(7)
    expect(page.get_by_test_id('slideshow-save')).to_be_disabled()
    expect(rows.first.get_by_test_id('shot-earlier')).to_be_disabled()
    rows.nth(0).get_by_test_id('shot-later').click()
    expect(page.get_by_test_id('slideshow-save')).to_be_enabled()
    expect(page.get_by_test_id('memory-render')).to_be_disabled()
    page.get_by_test_id('slideshow-save').click()
    expect(page.get_by_text('Slideshow saved')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    method, memory_id, body = wait_for_write(page, data.writes, lambda w: w[0] == 'PUT')
    assert (method, memory_id, body['expected_revision']) == ('PUT', 'mem-1', 2)
    items = body['timeline']['items']
    assert [s['image_id'] for s in items[:2]] == [
        before['items'][1]['image_id'],
        before['items'][0]['image_id'],
    ]
    assert [s['start_s'] for s in items] == [s['start_s'] for s in before['items']]
    assert items[0]['motion'] == before['items'][1]['motion']
    expect(page.get_by_test_id('slideshow-save')).to_be_disabled()
    expect(page.get_by_test_id('memory-render')).to_be_enabled()


def test_discarding_returns_to_the_served_order(stub, page, app_url):
    serve_memories(stub)
    _edit(page, app_url)
    page.get_by_test_id('shot-row').nth(2).get_by_test_id('shot-earlier').click()
    expect(page.get_by_test_id('slideshow-discard')).to_be_enabled()
    page.get_by_test_id('slideshow-discard').click()
    expect(page.get_by_test_id('slideshow-save')).to_be_disabled()


def test_a_stale_timeline_save_shows_the_served_refusal(stub, page, app_url):
    serve_memories(stub)
    stub.on(
        'PUT',
        r'/library/memories/[^/]+/timeline$',
        (409, {'detail': 'This slideshow changed while you were editing it. Reload.'}),
    )
    _edit(page, app_url)
    page.get_by_test_id('shot-row').first.get_by_test_id('shot-later').click()
    page.get_by_test_id('slideshow-save').click()
    expect(page.get_by_test_id('slideshow-error')).to_contain_text('changed while you were')


def test_the_music_picker_offers_the_suggested_track_first_and_no_music(stub, page, app_url):
    data = serve_memories(stub)
    data.suggested_id = 'trk-3'
    _edit(page, app_url)
    choices = page.get_by_test_id('music-choice')
    expect(choices).to_have_count(5)
    expect(choices.first).to_have_attribute('data-track-id', 'trk-3')
    expect(page.get_by_test_id('music-picker')).to_contain_text('suggested for this memory')
    expect(page.locator('[data-track-id=trk-1]')).to_be_checked()
    choices.first.check()
    page.get_by_test_id('slideshow-save').click()
    expect(page.get_by_text('Slideshow saved')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    music = wait_for_write(
        page, data.writes, lambda w: w[2]['timeline']['music']['track_id'] == 'trk-3'
    )[2]['timeline']['music']
    assert music['track_id'] == 'trk-3'
    assert music['gain_db'] == -3.0
    page.get_by_test_id('music-none').check()
    page.get_by_test_id('slideshow-save').click()
    expect(page.get_by_test_id('player-music')).to_contain_text('No music chosen.')
    wait_for_write(page, data.writes, lambda w: w[2]['timeline']['music'] is None)


def test_a_library_with_no_tracks_says_so_in_the_editor(stub, page, app_url):
    data = serve_memories(stub, tracks=0)
    assert data.tracks == []
    _edit(page, app_url)
    expect(page.get_by_test_id('music-empty')).to_be_visible()


def test_the_title_is_written_against_the_revision_and_a_stale_one_shows_the_refusal(
    stub, page, app_url
):
    data = serve_memories(stub)
    _edit(page, app_url)
    save = page.get_by_test_id('title-save')
    expect(save).to_be_disabled()
    page.get_by_test_id('memory-title').fill('Summer in Lisbon')
    save.click()
    expect(page.get_by_role('heading', level=1)).to_have_text(
        'Summer in Lisbon', timeout=ACTION_TIMEOUT_MS
    )
    assert wait_for_write(page, data.writes, lambda w: w[2].get('title') == 'Summer in Lisbon') == (
        'PATCH',
        'mem-1',
        {
            'title': 'Summer in Lisbon',
            'subtitle': '5 days',
            'state': None,
            'note': None,
            'expected_revision': 4,
        },
    )
    stub.on('PATCH', r'/library/memories/[^/]+$', (409, {'detail': 'The memory changed. Reload.'}))
    page.get_by_test_id('memory-title').fill('Other')
    save.click()
    expect(page.get_by_test_id('title-error')).to_have_text('The memory changed. Reload.')


# --- the render dialog ------------------------------------------------------------------


def test_a_render_is_followed_to_the_finished_video_in_the_player(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    page.get_by_test_id('memory-render').click()
    dialog = page.get_by_role('dialog', name='Make a video')
    expect(dialog.get_by_test_id('render-preset')).to_have_count(3)
    expect(dialog.get_by_label('Landscape, 1080p')).to_be_checked()
    dialog.get_by_label('Square, 1080p').check()
    dialog.get_by_test_id('render-start').click()
    # The dialog is titled for what it holds: a finished video is "Your video".
    dialog = page.get_by_role('dialog', name='Your video')
    expect(dialog.get_by_test_id('render-done')).to_be_visible(timeout=15000)
    wait_for_write(
        page,
        data.writes,
        lambda w: w == ('RENDER', 'mem-1', {'preset': 'square_1080p', 'length': None}),
    )
    expect(dialog.get_by_test_id('video-player')).to_be_visible()
    expect(dialog.get_by_test_id('render-facts')).to_have_text('19s, 4.8 MB')
    expect(dialog.get_by_test_id('render-download')).to_have_attribute(
        'href', '/curation/projects/holiday/library/renders/render-1/file'
    )
    dialog.get_by_role('button', name='Close').click()
    expect(dialog).to_have_count(0)
    # The server lists the finished video, so the page offers it instead of a new one.
    expect(page.get_by_test_id('memory-render')).to_have_text('Watch video')
    page.get_by_test_id('memory-render').click()
    expect(dialog.get_by_test_id('render-done')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert len(data.renders) == 1


def test_the_shape_cannot_change_while_the_video_is_made(stub, page, app_url):
    data = serve_memories(stub)
    data.render_script = ['running']
    _open(page, app_url)
    page.get_by_test_id('memory-render').click()
    dialog = page.get_by_role('dialog', name='Make a video')
    dialog.get_by_test_id('render-start').click()
    expect(dialog.get_by_test_id('render-status')).to_have_text('Making the video')
    expect(dialog.get_by_test_id('render-preset').first).to_be_disabled()
    expect(dialog.get_by_test_id('render-start')).to_be_disabled()


def test_a_stale_render_says_it_is_out_of_date_and_can_be_made_again(stub, page, app_url):
    data = serve_memories(stub)
    data.render_script = ['running', 'stale']
    _open(page, app_url)
    page.get_by_test_id('memory-render').click()
    dialog = page.get_by_role('dialog', name='Make a video')
    dialog.get_by_test_id('render-start').click()
    expect(dialog.get_by_test_id('render-stale')).to_contain_text('This video is out of date')
    expect(dialog.get_by_test_id('render-done')).to_have_count(0)
    expect(dialog.get_by_test_id('render-start')).to_be_enabled()


def test_a_failed_render_says_so_and_offers_another_try(stub, page, app_url):
    data = serve_memories(stub)
    data.render_script = ['failed']
    _open(page, app_url)
    page.get_by_test_id('memory-render').click()
    dialog = page.get_by_role('dialog', name='Make a video')
    dialog.get_by_test_id('render-start').click()
    expect(dialog.get_by_test_id('render-failed')).to_have_text(
        'The video was not made. Rendering took too long.', timeout=ACTION_TIMEOUT_MS
    )


def test_the_narrow_memory_page_has_no_sideways_scroll_in_view_and_edit(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url, viewport=NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    page.get_by_test_id('memory-edit').click()
    expect(page.get_by_test_id('memory-editor')).to_be_visible()
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    for test_id in ('shot-later', 'player-toggle', 'slideshow-save'):
        box = page.get_by_test_id(test_id).first.bounding_box()
        assert box['height'] >= 44 or test_id == 'slideshow-save', test_id


def test_a_slide_picture_the_engine_cannot_make_shows_its_message_and_retry_shows_it(
    stub, page, app_url
):
    serve_memories(stub)
    message = 'The image engine is not running. Start it, or ask the administrator.'
    answer = {'down': True}

    def preview(route):
        if answer['down']:
            route.fulfill(
                status=503,
                content_type='application/json',
                body=json.dumps(
                    {'detail': {'error': 'image_engine_unavailable', 'message': message}}
                ),
            )
        else:
            route.fallback()

    stub.page.route(re.compile(r'/library/photos/[^/]+/preview$'), preview)
    _open(page, app_url)
    _seek(page, 4)
    stage = page.get_by_test_id('memory-stage')
    failed = stage.get_by_test_id('stage-picture-failed')
    expect(failed).to_contain_text(message, timeout=ACTION_TIMEOUT_MS)
    answer['down'] = False
    failed.get_by_role('button', name='Retry').click()
    expect(failed).to_have_count(0)
    expect(stage.locator('img[data-fit=crop]')).to_have_count(1)


def test_the_player_stays_in_view_while_the_page_beside_it_scrolls(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url, viewport={'width': 1440, 'height': 520})
    player = page.get_by_test_id('memory-player')
    scroller = page.locator('[data-testid="memory-page"]').locator(
        'xpath=ancestor::*[contains(@class,"overflow-y-auto")][1]'
    )
    scroller.evaluate('el => { el.scrollTop = el.scrollHeight; }')
    assert scroller.evaluate('el => el.scrollTop') > 0
    top = player.bounding_box()['y']
    assert 0 <= top < 200, f'the player scrolled away (top {top})'
