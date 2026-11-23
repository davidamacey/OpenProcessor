"""The timeline scrubber: pressing it jumps the grid there and names the month under the pointer;
as a slider it takes the keyboard; a jump reads only the months near where it lands."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library


DESKTOP = {'width': 1440, 'height': 900}


def _open(page, app_url):
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    return page.get_by_test_id('timeline-scrubber')


def test_pressing_the_middle_jumps_there_and_names_the_month(stub, page, app_url):
    lib = serve_library(stub, total=20_000, n_months=40)
    bar = _open(page, app_url)
    box = bar.bounding_box()
    page.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    bubble = page.get_by_test_id('scrubber-bubble')
    expect(bubble).to_be_visible()
    labels = [m.label for m in lib.months]
    assert bubble.inner_text() in labels[10:30], bubble.inner_text()
    asked_before = {q['bucket'][0] for q in lib.photo_requests}
    page.mouse.down()
    page.mouse.up()
    grid = page.get_by_test_id('timeline-grid')
    page.wait_for_function('el => el.scrollTop > el.scrollHeight * 0.3', arg=grid.element_handle())
    mid = grid.locator('[data-testid=timeline-section]').first
    expect(mid).to_be_visible()
    page.wait_for_load_state('networkidle')
    asked = {q['bucket'][0] for q in lib.photo_requests} - asked_before
    assert 0 < len(asked) < 10, sorted(asked)
    assert lib.months[5].key not in asked


def test_the_keyboard_moves_a_year_and_to_the_end(stub, page, app_url):
    lib = serve_library(stub, total=4_000, n_months=40)
    bar = _open(page, app_url)
    bar.focus()
    page.keyboard.press('PageDown')
    expect(bar).to_have_attribute('aria-valuetext', lib.months[12].label)
    page.keyboard.press('ArrowDown')
    expect(bar).to_have_attribute('aria-valuetext', lib.months[13].label)
    page.keyboard.press('End')
    expect(page.locator(f'[data-bucket="{lib.months[-1].key}"]')).to_be_visible()
    page.keyboard.press('Home')
    expect(bar).to_have_attribute('aria-valuetext', lib.months[0].label)


def test_the_undated_bucket_has_no_year_mark_but_keeps_its_place(stub, page, app_url):
    lib = serve_library(stub, total=4_000, n_months=40, undated=30)
    bar = _open(page, app_url)
    assert lib.months[-1].key == 'undated'
    years = bar.locator('span.tabular-nums')
    years.first.wait_for(state='attached')
    marks = [t.strip() for t in years.all_inner_texts()]
    assert marks and all(m.isdigit() and len(m) == 4 for m in marks), marks
    assert not any(m.startswith('unda') for m in marks), marks
    bar.focus()
    page.keyboard.press('End')
    expect(page.locator('[data-bucket="undated"]')).to_be_visible()
    expect(bar).to_have_attribute('aria-valuetext', 'No date')
    expect(bar).to_have_attribute('aria-valuenow', str(len(lib.months) - 1))
    page.keyboard.press('ArrowUp')
    expect(bar).to_have_attribute('aria-valuetext', lib.months[-2].label)
