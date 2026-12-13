"""Photos that are several files: the tile's badges, the member files in the info panel, the Live
Photo motion (plays on hover or press, muted), and "Show original" / "Show edited"."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from bundles_stub import ALL, BROKEN, EDITED, LIVE, ORPHAN, RAW, first_photo, serve_bundles
from harness.constants import ACTION_TIMEOUT_MS
from motion_plan_stub import UNPLAYABLE
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _tile(stub, page, app_url, i):
    v = serve_bundles(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    tile = page.locator(f'[data-image-id="{first_photo(v, i)}"]')
    expect(tile).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return tile.locator('xpath=..')


def _open(stub, page, app_url, i, viewport=DESKTOP):
    v = serve_bundles(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{first_photo(v, i)}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _info(page):
    if page.viewport_size['width'] < 768:
        page.get_by_test_id('viewer-info-toggle').click()
    expect(page.get_by_test_id('info-panel')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_tile_says_what_the_photo_holds(stub, page, app_url):
    for i, badges in (
        (LIVE, ['live']),
        (EDITED, ['edited']),
        (RAW, ['raw']),
        (ALL, ['live', 'edited', 'raw']),
    ):
        box = _tile(stub, page, app_url, i)
        shown = box.get_by_test_id('tile-badges').locator('[data-badge]')
        expect(shown).to_have_count(len(badges))
        for badge in badges:
            expect(box.locator(f'[data-badge="{badge}"]')).to_have_attribute(
                'title', __import__('re').compile(r'\w')
            )


def test_the_info_panel_lists_every_member_file_with_its_role(stub, page, app_url):
    _open(stub, page, app_url, ALL)
    _info(page)
    rows = page.get_by_test_id('member-files').locator('li')
    expect(rows).to_have_count(3)
    expect(rows.nth(0)).to_contain_text('Live Photo motion')
    expect(rows.nth(0)).to_contain_text('IMG_0003.MOV')
    expect(rows.nth(1)).to_contain_text('Edited version')
    expect(rows.nth(2)).to_contain_text('RAW file')


def test_an_orphan_member_is_listed(stub, page, app_url):
    _open(stub, page, app_url, ORPHAN)
    _info(page)
    row = page.get_by_test_id('member-files').locator('li')
    expect(row).to_have_count(1)
    expect(row).to_contain_text('Edit recipe')
    expect(row).to_contain_text('IMG_0004.AAE')


def test_a_plain_photo_lists_no_member_files(stub, page, app_url):
    _open(stub, page, app_url, 9)
    _info(page)
    expect(page.get_by_test_id('member-files')).to_have_count(0)


CONTRAST = """(el) => {
  const px = (css) => {
    const c = document.createElement('canvas');
    c.width = c.height = 1;
    const x = c.getContext('2d', { willReadFrequently: true });
    x.fillStyle = css;
    x.fillRect(0, 0, 1, 1);
    const d = x.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2], d[3] / 255];
  };
  const lum = ([r, g, b]) => {
    const c = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * c(r) + 0.7152 * c(g) + 0.0722 * c(b);
  };
  const style = getComputedStyle(el);
  const fg = px(style.color);
  const bg = px(style.backgroundColor);
  // Over the picture the surface must be solid: an alpha below 1 is mixed with white, the
  // worst case under it.
  const alpha = bg[3];
  const solid = bg.slice(0, 3).map((v) => v * alpha + 255 * (1 - alpha));
  const [hi, lo] = [lum(fg), lum(solid)].sort((a, b) => b - a);
  return (hi + 0.05) / (lo + 0.05);
}"""


def _playing(page):
    return page.evaluate(
        "() => { const v = document.querySelector('[data-testid=motion-video]');"
        ' return !!v && !v.paused && v.muted; }'
    )


def test_a_live_photo_plays_muted_on_hover_and_stops_when_the_pointer_leaves(stub, page, app_url):
    _open(stub, page, app_url, LIVE)
    expect(page.get_by_test_id('motion-toggle')).to_be_visible()
    page.get_by_test_id('motion-player').hover()
    expect(page.get_by_test_id('motion-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_function(
        "() => { const v = document.querySelector('[data-testid=motion-video]');"
        ' return !!v && !v.paused && v.muted; }'
    )
    assert _playing(page)
    page.mouse.move(2, 2)
    expect(page.get_by_test_id('motion-video')).to_have_count(0)


def test_the_live_button_plays_and_stops_for_a_keyboard(stub, page, app_url):
    _open(stub, page, app_url, LIVE, NARROW)
    toggle = page.get_by_test_id('motion-toggle')
    expect(toggle).to_have_attribute('aria-pressed', 'false')
    toggle.focus()
    page.keyboard.press('Enter')
    expect(toggle).to_have_attribute('aria-pressed', 'true')
    expect(page.get_by_test_id('motion-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Enter')
    expect(toggle).to_have_attribute('aria-pressed', 'false')
    expect(page.get_by_test_id('motion-video')).to_have_count(0)


def test_a_second_press_stops_the_clip_even_while_the_pointer_is_over_the_picture(
    stub, page, app_url
):
    _open(stub, page, app_url, LIVE, NARROW)
    toggle = page.get_by_test_id('motion-toggle')
    toggle.hover()
    # The pointer over the picture plays the clip: the button shows it pressed.
    expect(toggle).to_have_attribute('aria-pressed', 'true')
    expect(page.get_by_test_id('motion-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    toggle.click()
    expect(toggle).to_have_attribute('aria-pressed', 'false')
    expect(page.get_by_test_id('motion-video')).to_have_count(0)
    toggle.click()
    expect(toggle).to_have_attribute('aria-pressed', 'true')
    expect(page.get_by_test_id('motion-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.mouse.move(2, 2)
    expect(page.get_by_test_id('motion-video')).to_be_visible()
    toggle.click()
    expect(page.get_by_test_id('motion-video')).to_have_count(0)


def test_the_live_button_shows_pressed_while_the_clip_plays_from_a_hover(stub, page, app_url):
    _open(stub, page, app_url, LIVE)
    page.get_by_test_id('motion-player').hover()
    expect(page.get_by_test_id('motion-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('motion-toggle')).to_have_attribute('aria-pressed', 'true')


def test_a_finger_held_on_a_live_photo_plays_the_clip_and_lifting_it_stops_it(stub, page, app_url):
    _open(stub, page, app_url, LIVE, NARROW)
    player = page.get_by_test_id('motion-player')
    expect(page.get_by_test_id('motion-video')).to_have_count(0)
    player.dispatch_event('pointerdown', {'pointerType': 'touch'})
    expect(page.get_by_test_id('motion-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_function(
        "() => { const v = document.querySelector('[data-testid=motion-video]');"
        ' return !!v && !v.paused && v.muted; }'
    )
    player.dispatch_event('pointerup', {'pointerType': 'touch'})
    expect(page.get_by_test_id('motion-video')).to_have_count(0)


def test_live_off_stops_the_hover_and_the_press_but_the_live_button_still_plays(
    stub, page, app_url
):
    _open(stub, page, app_url, LIVE)
    off = page.get_by_test_id('motion-live-off')
    expect(off).to_have_attribute('aria-pressed', 'false')
    off.click()
    expect(off).to_have_attribute('aria-pressed', 'true')
    player = page.get_by_test_id('motion-player')
    player.hover()
    player.dispatch_event('pointerdown', {'pointerType': 'touch'})
    expect(page.get_by_test_id('motion-video')).to_have_count(0)
    player.dispatch_event('pointerup', {'pointerType': 'touch'})
    page.get_by_test_id('motion-toggle').click()
    expect(page.get_by_test_id('motion-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.reload()
    expect(page.get_by_test_id('motion-live-off')).to_have_attribute('aria-pressed', 'true')


def test_less_motion_asked_for_stops_the_hover_from_playing_a_live_photo(stub, page, app_url):
    page.emulate_media(reduced_motion='reduce')
    _open(stub, page, app_url, LIVE)
    page.get_by_test_id('motion-player').hover()
    expect(page.get_by_test_id('motion-video')).to_have_count(0)
    page.get_by_test_id('motion-toggle').click()
    expect(page.get_by_test_id('motion-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_clip_that_cannot_play_leaves_the_still_and_says_the_served_refusal(stub, page, app_url):
    _open(stub, page, app_url, BROKEN)
    page.get_by_test_id('motion-player').hover()
    expect(page.get_by_test_id('motion-note')).to_contain_text(UNPLAYABLE)
    expect(page.get_by_test_id('viewer-image')).to_be_visible()
    # The line is readable text on a solid surface and stays inside the picture (UX rule 6.4).
    ratio = page.get_by_test_id('motion-note').evaluate(CONTRAST)
    assert ratio >= 4.5, ratio
    expect(page.get_by_test_id('motion-video')).to_have_count(0)


def test_a_photo_without_motion_has_no_live_control(stub, page, app_url):
    _open(stub, page, app_url, EDITED)
    expect(page.get_by_test_id('motion-toggle')).to_have_count(0)


def test_the_edited_version_shows_first_and_the_toggle_swaps_to_the_original(stub, page, app_url):
    _open(stub, page, app_url, EDITED)
    image = page.get_by_test_id('viewer-image')
    toggle = page.get_by_test_id('version-toggle')
    expect(image).to_have_attribute('data-src', re.compile(r'/library/files/.+/edited$'))
    expect(toggle).to_have_text(re.compile('Show original'))
    toggle.click()
    expect(image).to_have_attribute('data-src', re.compile(r'/library/photos/.+/preview$'))
    expect(toggle).to_have_text(re.compile('Show edited'))
    expect(toggle).to_have_attribute('aria-pressed', 'true')
    toggle.click()
    expect(image).to_have_attribute('data-src', re.compile(r'/edited$'))


def test_the_choice_is_for_this_photo_only(stub, page, app_url):
    _open(stub, page, app_url, EDITED)
    page.get_by_test_id('version-toggle').click()
    page.reload()
    expect(page.get_by_test_id('viewer-image')).to_have_attribute(
        'data-src', re.compile(r'/edited$')
    )
    page.get_by_test_id('version-toggle').click()
    page.keyboard.press('ArrowRight')
    expect(page.get_by_test_id('viewer-image')).to_have_attribute(
        'data-src', re.compile(r'/preview$')
    )
    expect(page.get_by_test_id('version-toggle')).to_have_count(0)
    page.keyboard.press('ArrowLeft')
    expect(page.get_by_test_id('viewer-image')).to_have_attribute(
        'data-src', re.compile(r'/edited$')
    )


def test_a_photo_without_an_edited_version_has_no_toggle(stub, page, app_url):
    _open(stub, page, app_url, RAW)
    expect(page.get_by_test_id('version-toggle')).to_have_count(0)


AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _play(page):
    page.get_by_test_id('motion-player').hover()
    expect(page.get_by_test_id('motion-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _unplayable(page):
    page.get_by_test_id('motion-player').hover()
    expect(page.get_by_test_id('motion-note')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _files(page):
    _info(page)
    expect(page.get_by_test_id('member-files')).to_be_visible()


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize(
    ('index', 'reveal'),
    [(LIVE, _play), (BROKEN, _unplayable), (EDITED, lambda page: None), (ALL, _files)],
    ids=['playing', 'unplayable', 'edited', 'member-files'],
)
def test_bundle_screens_have_no_axe_violations(stub, page, app_url, width, index, reveal):
    _open(stub, page, app_url, index, {'width': width, 'height': 900})
    reveal(page)
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'impact': v['impact'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)


def test_an_hevc_clip_plays_the_transcode_the_server_plan_gives_not_the_member_file(
    stub, page, app_url
):
    """The clip's address is the plan's (`motion/playback`): an HEVC clip is played from the HLS
    version, and the member file route is never requested."""
    v = serve_bundles(stub, hevc=True)
    requested = []
    page.on('request', lambda r: requested.append(r.url))
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{first_photo(v, LIVE)}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('motion-player').hover()
    expect(page.locator('hlsjs-video[data-testid=motion-video]')).to_have_count(
        1, timeout=ACTION_TIMEOUT_MS
    )
    page.wait_for_function(
        "() => !!document.querySelector('hlsjs-video[data-testid=motion-video]')?.src",
        timeout=ACTION_TIMEOUT_MS,
    )
    assert any('/motion/playback' in u for u in requested)
    assert any(u.endswith('/hls/index.m3u8') for u in requested)
    assert not any(u.endswith('/motion') and '/files/' in u for u in requested)
    stub.assert_fail_closed()
