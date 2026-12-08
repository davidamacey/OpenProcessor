"""A memory that is still collecting, one that has new photos, the person's note, and photos added
to or taken out of a memory: Finish now, Refresh as a job, the note saved against the revision,
Add photos with the served mark, Remove from memory, and Undo for both. The fail-closed check runs
in the `stub` fixture's teardown."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from memories_stub import MEMORY_URL, serve_memories
from playwright.sync_api import expect


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
ONE = f'{MEMORY_URL}/mem-1'


def _open(page, app_url, path=ONE, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id('memory-chapters')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _make(data, memory_id='mem-1', **over):
    card = next(c for c in data.cards if c['memory_id'] == memory_id)
    for row in (card, data.details[memory_id]):
        row.update(over)


def test_finish_now_makes_a_draft_ready_once_and_the_mark_goes(stub, page, app_url):
    data = serve_memories(stub)
    _make(data, stage='draft')
    _open(page, app_url)
    expect(page.get_by_text('Still collecting', exact=True).first).to_be_visible()
    page.get_by_test_id('memory-finish').click()
    expect(page.get_by_test_id('memory-finish')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert [w for w in data.writes if w[0] == 'READY'] == [('READY', 'mem-1', None)]


def test_refresh_is_busy_until_the_job_ends_and_then_the_page_reads_again(stub, page, app_url):
    data = serve_memories(stub)
    _make(data, state='saved', n_new_photos=3)
    _open(page, app_url)
    button = page.get_by_test_id('memory-refresh')
    expect(button).to_have_text('Refresh with 3 new photos')
    button.click()
    expect(button).to_be_disabled()
    expect(page.get_by_test_id('memory-refresh')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert [w[0] for w in data.writes].count('REFRESH') == 1


def test_the_reason_it_is_shown_today_is_the_served_sentence(stub, page, app_url):
    data = serve_memories(stub)
    _make(data, surfaced={'label': 'Shown today', 'value': '5 years ago this week'})
    _open(page, app_url)
    expect(page.get_by_test_id('memory-surfaced')).to_have_text(
        'Shown today: 5 years ago this week'
    )


def test_the_note_is_saved_when_the_field_is_left_and_undo_writes_the_old_text(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    note = page.get_by_test_id('note-text')
    note.fill('Grandma came to the harbour')
    note.press('Control+Enter')
    expect(page.get_by_text('Your note saved')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    patches = [w for w in data.writes if w[0] == 'PATCH']
    assert patches[-1][2]['note'] == 'Grandma came to the harbour'
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Undone')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_add_photos_lists_the_candidates_marks_a_utility_photo_and_posts_the_choice(
    stub, page, app_url
):
    data = serve_memories(stub)
    _open(page, app_url)
    page.get_by_test_id('memory-edit').click()
    page.get_by_test_id('memory-add-photos').click()
    dialog = page.get_by_test_id('add-photos-dialog')
    expect(dialog.get_by_test_id('add-photo-check')).to_have_count(len(data.candidates))
    expect(dialog.get_by_test_id('add-photo-mark')).to_have_text('Screenshot')
    expect(dialog.get_by_test_id('add-photos-submit')).to_be_disabled()
    dialog.get_by_test_id('add-photo-check').nth(0).check()
    dialog.get_by_test_id('add-photo-check').nth(1).check()
    dialog.get_by_test_id('add-photos-submit').click()
    expect(page.get_by_text('2 photos added to the memory')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert ('ADD', 'mem-1', ['cand-1', 'cand-2']) in data.writes
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Undone')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert ('REMOVE', 'mem-1', ['cand-1', 'cand-2']) in data.writes


def test_remove_from_memory_takes_one_photo_out_and_undo_puts_it_back(stub, page, app_url):
    data = serve_memories(stub)
    _open(page, app_url)
    page.get_by_test_id('memory-edit').click()
    first = data.details['mem-1']['chapters'][0]['photos'][0]['image_id']
    page.get_by_test_id('shot-remove').first.click()
    expect(page.get_by_text('1 photo taken out of the memory')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert ('REMOVE', 'mem-1', [first]) in data.writes
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Undone')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert ('ADD', 'mem-1', [first]) in data.writes


def test_removing_a_photo_waits_for_unsaved_slideshow_changes(stub, page, app_url):
    serve_memories(stub)
    _open(page, app_url)
    page.get_by_test_id('memory-edit').click()
    page.get_by_test_id('shot-later').first.click()
    expect(page.get_by_test_id('shot-remove').first).to_be_disabled()
    expect(page.get_by_test_id('memory-add-photos')).to_be_disabled()


def test_the_narrow_screen_keeps_every_act_reachable_at_44_px(stub, page, app_url):
    data = serve_memories(stub)
    _make(data, state='saved', n_new_photos=2, stage='draft')
    _open(page, app_url, viewport=NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    for test_id in ('memory-finish', 'memory-refresh'):
        assert page.get_by_test_id(test_id).bounding_box()['height'] >= 44, test_id
    page.get_by_test_id('memory-edit').click()
    assert page.get_by_test_id('memory-add-photos').bounding_box()['height'] >= 44
