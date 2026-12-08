"""The music page: the tracks with their mood, length, licence and beats, adding a track with a
licence and a mood, deleting after asking once, and the empty, loading and failed states."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_write
from memories_stub import MUSIC_URL, serve_memories
from playwright.sync_api import expect
from stub_places_search import hold


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(page, app_url, ready='track-title', viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{MUSIC_URL}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_tracks_show_artist_mood_length_licence_and_beats(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Music')
    expect(page.get_by_test_id('track-title')).to_have_count(len(data.tracks))
    row = page.get_by_role('row').filter(has_text='Dawn')
    expect(row).to_contain_text('A. Artist')
    expect(row).to_contain_text('Calm')
    expect(row).to_contain_text('2m 22s')
    expect(row).to_contain_text('CC0')
    expect(row).to_contain_text('96 BPM')
    other = page.get_by_role('row').filter(has_text='Home movie')
    expect(other).to_contain_text('None')
    expect(other).not_to_contain_text('No mood')
    expect(other).to_contain_text('Not analyzed yet')


def test_a_long_title_or_artist_is_cut_on_one_line_with_its_full_text_as_a_tooltip(
    stub, page, app_url
):
    serve_memories(stub)
    _open(page, app_url, viewport=NARROW)
    # At 430 each track is one compact card, not a table row of six labelled lines.
    expect(page.get_by_role('table')).to_have_count(0)
    card = page.get_by_test_id('music-cards').get_by_role('listitem').filter(has_text='Dawn')
    expect(card.get_by_test_id('track-title')).to_have_attribute('title', 'Dawn')
    expect(card.get_by_title('A. Artist')).to_be_visible()
    expect(card).to_contain_text('Calm, 2m 22s, CC0, 96 BPM')
    other = page.get_by_test_id('music-cards').get_by_role('listitem').filter(has_text='Home movie')
    expect(other).not_to_contain_text('No mood')


def test_the_delete_button_is_on_screen_at_430(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url, viewport=NARROW)
    box = page.get_by_test_id('delete-track').first.bounding_box()
    assert box is not None
    assert box['x'] >= 0 and box['x'] + box['width'] <= NARROW['width'], box


def test_adding_a_track_sends_the_file_the_licence_and_the_mood(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    page.get_by_test_id('add-track').click()
    dialog = page.get_by_role('dialog', name='Add a track')
    add = dialog.get_by_test_id('track-add')
    expect(add).to_be_disabled()
    dialog.get_by_test_id('track-file').set_input_files(
        {'name': 'evening-walk.mp3', 'mimeType': 'audio/mpeg', 'buffer': b'ID3'}
    )
    expect(dialog.get_by_test_id('track-title-input')).to_have_value('evening-walk')
    dialog.get_by_test_id('track-title-input').fill('Evening walk')
    dialog.get_by_test_id('track-artist').fill('F. Folk')
    dialog.get_by_test_id('track-licence').fill('CC0')
    dialog.get_by_test_id('track-licence-url').fill(
        'https://creativecommons.org/publicdomain/zero/1.0/'
    )
    dialog.get_by_test_id('track-mood').select_option('warm')
    expect(add).to_be_enabled()
    add.click()
    expect(dialog).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('row').filter(has_text='Evening walk')).to_contain_text('Warm')
    fields = wait_for_write(page, data.writes, lambda w: w[2]['title'] == 'Evening walk')[2]
    assert (fields['title'], fields['artist'], fields['licence'], fields['mood']) == (
        'Evening walk',
        'F. Folk',
        'CC0',
        'warm',
    )
    assert 'attribution' not in fields


def test_a_refused_upload_shows_the_served_sentence_and_keeps_the_form(stub, page, app_url):
    serve_memories(stub)
    stub.on('POST', r'/library/music$', (422, {'detail': 'This file is not audio we can read.'}))
    _open(page, app_url)
    page.get_by_test_id('add-track').click()
    dialog = page.get_by_role('dialog', name='Add a track')
    dialog.get_by_test_id('track-file').set_input_files(
        {'name': 'a.mp3', 'mimeType': 'audio/mpeg', 'buffer': b'x'}
    )
    for test_id, value in (
        ('track-artist', 'A'),
        ('track-licence', 'CC0'),
        ('track-licence-url', 'https://example.org/l'),
    ):
        dialog.get_by_test_id(test_id).fill(value)
    dialog.get_by_test_id('track-add').click()
    expect(dialog.get_by_test_id('track-error')).to_have_text('This file is not audio we can read.')
    expect(dialog.get_by_test_id('track-artist')).to_have_value('A')


def test_deleting_a_track_asks_once_and_names_what_follows(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    first = len(data.tracks)
    page.get_by_role('button', name='Delete Dawn').click()
    confirm = page.get_by_role('dialog', name='Delete this track?')
    expect(confirm).to_contain_text('play without music')
    page.keyboard.press('Escape')
    expect(confirm).to_have_count(0)
    assert data.writes == []
    page.get_by_role('button', name='Delete Dawn').click()
    confirm.get_by_role('button', name='Delete track').click()
    expect(page.get_by_test_id('track-title')).to_have_count(first - 1, timeout=ACTION_TIMEOUT_MS)
    wait_for_write(page, data.writes, lambda w: w == ('DELETE', 'trk-1', None))


def test_no_tracks_says_why_and_offers_adding_one(stub, page, app_url):
    serve_memories(stub, tracks=0)
    _open(page, app_url, ready='empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('No music yet')
    expect(page.get_by_test_id('empty-state').get_by_test_id('add-track')).to_be_visible()


def test_a_failed_read_shows_the_error_and_a_loading_read_the_skeleton(stub, page, app_url):
    serve_memories(stub)
    hold(stub, r'/library/music$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{MUSIC_URL}')
    expect(page.get_by_test_id('music-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_failed_music_read_shows_its_error(stub, page, app_url):
    serve_memories(stub)
    hold(stub, r'/library/music$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{MUSIC_URL}')
    expect(page.get_by_test_id('error-state')).to_contain_text('The music did not load')


def test_the_sidebar_lists_music_under_create(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url)
    nav = page.get_by_test_id('sidebar-nav')
    expect(nav.get_by_text('Create', exact=True)).to_be_visible()
    expect(nav.get_by_role('link', name='Music')).to_have_attribute('aria-current', 'page')
    nav.get_by_role('link', name='Memories').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Memories')


def test_the_narrow_music_page_has_no_sideways_scroll_and_a_44_px_add_button(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url, viewport=NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    assert page.get_by_test_id('add-track').bounding_box()['height'] >= 44


def _wait_playing(page, track_id):
    """The `<audio>` of the track is running: not paused and its clock has moved."""
    page.wait_for_function(
        """(id) => [...document.querySelectorAll('audio')]
            .some((a) => a.src.includes(`/music/${id}/audio`) && !a.paused && a.currentTime > 0)""",
        arg=track_id,
        timeout=ACTION_TIMEOUT_MS,
    )


def test_the_play_button_of_a_track_plays_the_served_audio(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    track = data.tracks[0]
    page.get_by_role('button', name=f'Play {track["title"]}').click()
    expect(page.get_by_role('button', name=f'Pause {track["title"]}')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    _wait_playing(page, track['track_id'])
    page.get_by_role('button', name=f'Pause {track["title"]}').click()
    expect(page.get_by_role('button', name=f'Play {track["title"]}')).to_be_visible()


def test_a_starter_track_still_being_fetched_waits_and_then_plays(stub, page, app_url):
    data = serve_memories(stub)
    track = data.tracks[0]
    data.audio_not_ready[track['track_id']] = 2
    _open(page, app_url)
    page.get_by_role('button', name=f'Play {track["title"]}').click()
    expect(page.get_by_role('button', name=f'Fetching {track["title"]}')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_role('button', name=f'Pause {track["title"]}')).to_be_visible(timeout=15_000)
    _wait_playing(page, track['track_id'])
