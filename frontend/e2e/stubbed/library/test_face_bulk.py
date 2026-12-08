"""Choosing many faces from the gallery grid and acting on them at once: a click, a Shift range
across a scroll, "Select all N" by the server's filter, the keys, then Confirm as, Not, or Move to
another person, each counted by the server first and written in ONE request, with Undo and a
rollback when the server refuses. Every face on screen is a drawn picture of the stub."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP_SHORT = {'width': 1440, 'height': 600}
PEOPLE_URL = f'{LIBRARY_URL}/people'
# the nearest ancestor of the grid that scrolls: where the list's position is kept
SCROLLED = """() => {
  let el = document.querySelector('[data-testid=faces-grid]');
  while (el && !(el.scrollHeight > el.clientHeight && /(auto|scroll)/.test(getComputedStyle(el).overflowY))) {
    el = el.parentElement;
  }
  return el ? el.scrollTop : -1;
}"""


def _review_all(page, app_url, data, viewport=DESKTOP_SHORT):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{PEOPLE_URL}/{data.person("Ana").id}/review')
    page.get_by_test_id('review-yes').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('radio', name='All at once').click()
    page.get_by_test_id('face-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)


def _posts(stub, verb):
    return [b for m, p, b in stub.calls if m == 'POST' and p.endswith(f'/faces/{verb}')]


def _face(page, face_id):
    return page.locator(f'[data-face-id="{face_id}"]')


def _all_pictures_load(page):
    page.wait_for_function(
        """() => [...document.querySelectorAll('[data-testid=face-tile] img')]
            .every(i => i.complete && i.naturalWidth > 0)""",
        timeout=ACTION_TIMEOUT_MS,
    )


def test_thirty_faces_across_a_scroll_are_confirmed_in_one_request_and_undone(stub, page, app_url):
    data = serve_people(stub, suggested=150)
    _review_all(page, app_url, data)
    _face(page, 'face-0-24').get_by_role('button').first.click()
    # the 30th suggested face is two pages and several screens down: scroll to it, Shift-click it
    thirtieth = _face(page, 'face-0-53')
    thirtieth.scroll_into_view_if_needed()
    thirtieth.get_by_role('button').first.click(modifiers=['Shift'])
    expect(page.get_by_test_id('review-bar-count')).to_have_text('30 faces selected')
    before = page.evaluate(SCROLLED)
    assert before > 0

    page.get_by_test_id('review-bar-confirm').click()
    dialog = page.get_by_test_id('face-act-dialog')
    expect(dialog.get_by_test_id('face-act-count')).to_contain_text(
        '30 faces in 30 photos will be confirmed as Ana.'
    )
    assert [b['dry_run'] for b in _posts(stub, 'confirm')] == [True]
    dialog.get_by_test_id('face-act-confirm').click()
    expect(page.get_by_text('30 faces confirmed as Ana')).to_be_visible()

    writes = _posts(stub, 'confirm')
    assert [b['dry_run'] for b in writes] == [True, False]  # the count, then ONE write
    assert len(writes[1]['face_ids']) == 30 and 'select' not in writes[1]
    assert sum(1 for f in data.person('Ana').faces if f.state == 'confirmed') >= 30
    # the confirmed faces left the grid in place: no reload, the scroll position kept
    expect(_face(page, 'face-0-53')).to_have_count(0)
    assert page.evaluate(SCROLLED) > 0
    expect(page.get_by_test_id('faces-grid')).to_be_visible()
    _all_pictures_load(page)

    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Undone')).to_be_visible()
    assert data.undone and all(
        f.state == 'suggested'
        for f in data.person('Ana').faces
        if f.id.startswith('face-0-') and int(f.id.split('-')[2]) >= 24
    )
    _face(page, 'face-0-53').scroll_into_view_if_needed()
    expect(_face(page, 'face-0-53')).to_have_count(1)


def test_select_all_n_is_the_servers_filter_not_every_id(stub, page, app_url):
    data = serve_people(stub, suggested=150)
    _review_all(page, app_url, data)
    page.get_by_test_id('review-bar-select-all').click()
    expect(page.get_by_test_id('review-bar-count')).to_have_text('150 faces selected')
    # one face turned off inside the whole list is an exception, counted off
    _face(page, 'face-0-24').get_by_role('button').first.click()
    expect(page.get_by_test_id('review-bar-count')).to_have_text('149 faces selected')
    page.get_by_test_id('review-bar-confirm').click()
    expect(page.get_by_test_id('face-act-count')).to_contain_text('149 faces in 149 photos')
    page.get_by_test_id('face-act-confirm').click()
    expect(page.get_by_text('149 faces confirmed as Ana')).to_be_visible()
    write = _posts(stub, 'confirm')[-1]
    assert 'face_ids' not in write or write['face_ids'] is None
    assert write['select'] == {
        'source': 'suggestions',
        'state': None,
        'except_face_ids': ['face-0-24'],
    }
    assert write['expected_count'] == 149 and write['dry_run'] is False
    expect(_face(page, 'face-0-24')).to_have_count(1)  # the face turned off is still there


def test_the_keys_choose_extend_and_clear(stub, page, app_url):
    data = serve_people(stub, suggested=40)
    _review_all(page, app_url, data, {'width': 1440, 'height': 900})
    page.get_by_test_id('face-tile').first.get_by_role('button').focus()
    page.keyboard.press('Space')
    expect(page.get_by_test_id('review-bar-count')).to_have_text('1 face selected')
    page.keyboard.press('Shift+ArrowRight')
    page.keyboard.press('Shift+ArrowRight')
    expect(page.get_by_test_id('review-bar-count')).to_have_text('3 faces selected')
    page.keyboard.press('Shift+ArrowDown')
    selected = int(page.get_by_test_id('review-bar-count').inner_text().split()[0])
    assert selected > 3
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('review-bar')).to_have_count(0)


def test_not_this_person_and_move_to_another_person(stub, page, app_url):
    data = serve_people(stub, suggested=20)
    _review_all(page, app_url, data, {'width': 1440, 'height': 900})
    tiles = page.get_by_test_id('face-tile')
    for i in range(3):
        tiles.nth(i).get_by_role('button').first.click()
    page.get_by_test_id('review-bar-reject').click()
    expect(page.get_by_test_id('face-act-count')).to_contain_text(
        '3 faces in 3 photos will be marked as not Ana'
    )
    page.get_by_test_id('face-act-confirm').click()
    expect(page.get_by_text('3 faces marked as not Ana')).to_be_visible()

    for i in range(2):
        tiles.nth(i).get_by_role('button').first.click()
    page.get_by_test_id('review-bar-move').click()
    picker = page.get_by_test_id('person-picker')
    expect(picker.get_by_test_id('picker-person').first).to_be_visible()
    expect(picker.get_by_text('Ana', exact=True)).to_have_count(0)  # not the person they leave
    picker.get_by_role('button', name='Bruno').click()
    expect(page.get_by_test_id('face-act-count')).to_contain_text(
        '2 faces in 2 photos will be moved to Bruno'
    )
    page.get_by_test_id('face-act-confirm').click()
    expect(page.get_by_text('2 faces moved to Bruno')).to_be_visible()
    moves = [b for m, p, b in stub.calls if m == 'POST' and p.endswith('/faces/move')]
    assert [b['dry_run'] for b in moves] == [True, False]
    assert moves[1]['into_person_id'] == data.person('Bruno').id
    assert sum(1 for f in data.person('Bruno').faces if f.state == 'confirmed') > 12


def test_a_refused_write_puts_the_faces_back_and_says_why(stub, page, app_url):
    data = serve_people(stub, suggested=20)
    answer = {
        'n_faces': 2,
        'n_photos': 2,
        'n_skipped': 0,
        'dry_run': True,
        'person_id': data.person('Ana').id,
        'op_id': None,
    }

    def refuse(request, _match):
        if request.post_data_json.get('dry_run'):
            return answer
        return (409, {'detail': 'Ana changed since you looked: choose again.'})

    stub.on('POST', r'/library/people/(person-[0-9]+)/faces/confirm$', refuse)
    _review_all(page, app_url, data, {'width': 1440, 'height': 900})
    tiles = page.get_by_test_id('face-tile')
    for i in range(2):
        tiles.nth(i).get_by_role('button').first.click()
    page.get_by_test_id('review-bar-confirm').click()
    page.get_by_test_id('face-act-confirm').click()
    expect(page.get_by_text('Ana changed since you looked: choose again.')).to_be_visible()
    expect(tiles).to_have_count(20)
    expect(page.get_by_test_id('review-bar-count')).to_have_text('2 faces selected')
    _all_pictures_load(page)


def test_a_person_faces_grid_confirms_in_place_and_selects_all_loaded(stub, page, app_url):
    data = serve_people(stub, faces_per=100, suggested=0)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{PEOPLE_URL}/{data.person("Ana").id}?tab=faces')
    page.get_by_test_id('face-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    loaded = page.get_by_test_id('faces-bar-select-loaded')
    # the second page of 60 is read by itself when the first screen does not fill the pane
    expect(loaded).to_contain_text('(100)')
    n = 100
    loaded.click()
    expect(page.get_by_test_id('faces-bar-count')).to_have_text(f'{n} faces selected')
    page.get_by_test_id('faces-bar-confirm').click()
    expect(page.get_by_test_id('face-act-count')).to_contain_text('faces in')
    page.get_by_test_id('face-act-confirm').click()
    expect(page.get_by_text('confirmed as Ana')).to_be_visible()
    expect(page.get_by_test_id('face-tile').first.get_by_test_id('face-state')).to_have_text(
        'Confirmed'
    )
    assert all(f.state == 'confirmed' for f in data.person('Ana').faces[:n])


def test_choosing_faces_leaves_the_bar_as_the_one_primary_act(stub, page, app_url):
    data = serve_people(stub)
    page.set_viewport_size(DESKTOP_SHORT)
    page.goto(f'{app_url}{PEOPLE_URL}/{data.person("Ana").id}?tab=faces')
    review = page.get_by_test_id('person-review')
    expect(review).to_have_class(re.compile(r'btn-primary'), timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('face-tile').first.get_by_role('button').click()
    expect(page.get_by_test_id('faces-bar-confirm')).to_be_visible()
    expect(review).not_to_have_class(re.compile(r'btn-primary'))
    page.get_by_test_id('faces-bar-clear').click()
    expect(review).to_have_class(re.compile(r'btn-primary'))


def test_on_a_phone_the_two_main_acts_of_the_bar_say_their_words(stub, page, app_url):
    data = serve_people(stub)
    page.set_viewport_size({'width': 430, 'height': 900})
    page.goto(f'{app_url}{PEOPLE_URL}/{data.person("Ana").id}?tab=faces')
    page.get_by_test_id('face-tile').first.get_by_role('button').click(timeout=ACTION_TIMEOUT_MS)
    bar = page.get_by_test_id('faces-bar')
    expect(bar.get_by_test_id('faces-bar-confirm')).to_have_text('Confirm', use_inner_text=True)
    expect(bar.get_by_test_id('faces-bar-reject')).to_have_text('Not Ana', use_inner_text=True)
    expect(bar.get_by_test_id('faces-bar-move')).to_have_text('', use_inner_text=True)
    assert bar.bounding_box()['height'] <= 120, bar.bounding_box()
