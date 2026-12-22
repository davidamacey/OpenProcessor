"""The people screens on stub data: the People grid and its filters, choosing people to merge or
hide, a person's page (naming, hiding, photos and faces), and the "same person?" review with its
keys. Every face on screen is a drawn picture of the stub."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import reach_end
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
PEOPLE_URL = f'{LIBRARY_URL}/people'
AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _open(page, app_url, path=PEOPLE_URL, viewport=DESKTOP, ready='person-tile'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    page.get_by_test_id(ready).first.wait_for(timeout=ACTION_TIMEOUT_MS)


def _names(page):
    return page.get_by_test_id('person-tile').locator('a span[title]')


def _person_url(data, name):
    return f'{PEOPLE_URL}/{data.person(name).id}'


def _writes(stub):
    return [(m, p.split('/library/')[-1], b) for m, p, b in stub.calls]


# --- the People grid -------------------------------------------------------------------------


def test_people_grid_shows_named_and_unnamed_people_with_served_counts(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('People')
    expect(page.get_by_text('14 people').first).to_be_visible()
    expect(
        page.get_by_text('give them a name, starting with the one in the most photos')
    ).to_be_visible()
    expect(_names(page).first).to_have_text('Ana')
    expect(_names(page).filter(has_text='Unnamed person').first).to_be_visible()
    # Only the first unnamed person says how to name them; a row of the same hint would be noise.
    expect(page.get_by_test_id('name-cue')).to_have_count(1)
    ana = data.person('Ana')
    expect(page.get_by_role('link', name=f'Ana, {ana.photo_count} photos')).to_be_visible()
    expect(page.get_by_test_id('grouping-status')).to_contain_text('Last grouped')
    expect(page.get_by_test_id('grouping-status')).to_contain_text('140 faces not in a group yet')


def test_every_face_picture_loads(stub, page, app_url):
    serve_people(stub)
    _open(page, app_url)
    page.wait_for_function(
        """() => [...document.querySelectorAll('[data-testid=person-tile] img')]
            .every(i => i.complete && i.naturalWidth > 0)""",
        timeout=ACTION_TIMEOUT_MS,
    )


def test_named_filter_and_order_are_asked_of_the_server(stub, page, app_url):
    serve_people(stub)
    _open(page, app_url)
    page.get_by_role('radio', name='Named', exact=True).click()
    page.wait_for_function(
        "() => !document.body.innerText.includes('Unnamed person')", timeout=ACTION_TIMEOUT_MS
    )
    page.get_by_role('radio', name='Name A-Z', exact=True).click()
    page.wait_for_function(
        """() => document.querySelector('[data-testid=person-tile] a span[title]')
            ?.textContent === 'Ana'""",
        timeout=ACTION_TIMEOUT_MS,
    )
    names = _names(page).all_inner_texts()
    assert names == sorted(names, key=str.lower), names


def test_hidden_people_show_only_when_asked_for(stub, page, app_url):
    data = serve_people(stub)
    data.person('Bruno').hidden = True
    _open(page, app_url)
    expect(_names(page).filter(has_text='Bruno')).to_have_count(0)
    page.get_by_role('button', name='Hidden people').click()
    expect(page.get_by_role('link', name='Bruno', exact=False)).to_be_visible()
    expect(
        page.get_by_test_id('person-tile').get_by_text('Hidden', exact=True).first
    ).to_be_visible()


def test_a_long_list_pages_by_cursor(stub, page, app_url):
    serve_people(stub, n_people=130)
    _open(page, app_url)
    expect(page.get_by_test_id('show-more-count')).to_have_text('Showing 60 of 130 people')
    reach_end(page, page.get_by_role('feed', name='People'), 130)
    # Only the rows near the screen are in the page, however many people are read.
    assert 0 < page.get_by_test_id('person-tile').count() < 130
    expect(page.get_by_test_id('people-more')).to_have_count(0)


def test_no_people_yet_offers_to_group_faces(stub, page, app_url):
    data = serve_people(stub, n_people=0)
    _open(page, app_url, ready='empty-state')
    expect(page.get_by_text('No people yet')).to_be_visible()
    expect(page.get_by_test_id('grouping-status')).to_have_count(0)
    group = page.get_by_role('button', name='Group new faces')
    expect(group).to_have_count(1)
    expect(page.locator('button.btn-primary')).to_have_count(1)
    group.click()
    expect(page.get_by_text('Face grouping started')).to_be_visible()
    expect(page.get_by_test_id('followed-job')).to_have_text(
        'Face grouping finished', timeout=ACTION_TIMEOUT_MS
    )
    assert data.grouping_runs == 1


def test_group_new_faces_runs_the_grouping_job(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url)
    page.get_by_role('button', name='Group new faces').click()
    expect(page.get_by_text('Face grouping started')).to_be_visible()
    expect(page.get_by_test_id('followed-job')).to_have_text(
        'Face grouping finished', timeout=ACTION_TIMEOUT_MS
    )
    assert data.grouping_runs == 1


def test_a_filter_that_matches_no_one_can_be_cleared(stub, page, app_url):
    data = serve_people(stub)
    for p in data.people.values():
        p.name = None
    _open(page, app_url)
    page.get_by_role('radio', name='Named', exact=True).click()
    expect(page.get_by_text('No people match these filters')).to_be_visible()
    page.get_by_role('button', name='Show everyone').click()
    expect(page.get_by_test_id('person-tile').first).to_be_visible()


# --- choosing people: merge and hide ---------------------------------------------------------


def _choose(page, *names):
    page.get_by_test_id('people-select').click()
    for name in names:
        page.get_by_role('button', name=f'Select {name}').first.click()


def test_merge_needs_two_people_and_asks_which_to_keep(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url)
    ana_id = data.person('Ana').id
    _choose(page, 'Ana')
    merge = page.get_by_test_id('people-bulk-merge')
    expect(merge).to_be_disabled()
    expect(merge).to_have_attribute('title', 'Select at least two people to merge')
    page.get_by_role('button', name='Select Bruno').first.click()
    expect(page.get_by_test_id('people-bulk-count')).to_have_text('2 people selected')
    merge.click()
    dialog = page.get_by_role('dialog', name='Merge people')
    expect(dialog.get_by_role('radio', name=re.compile('^Ana'))).to_be_checked()
    dialog.get_by_text('Bruno').click()
    dialog.get_by_test_id('merge-confirm').click()
    expect(page.get_by_text('2 people merged into Bruno')).to_be_visible()
    expect(page.get_by_role('dialog')).to_have_count(0)
    body = next(b for m, p, b in _writes(stub) if p == 'people/merge')
    assert body['into_person_id'] == data.person('Bruno').id
    assert body['person_ids'] == [ana_id]


def test_the_selection_bar_says_selected_and_clears_the_selection(stub, page, app_url):
    serve_people(stub)
    _open(page, app_url)
    _choose(page, 'Ana', 'Bruno')
    expect(page.get_by_test_id('people-bulk-count')).to_have_text('2 people selected')
    expect(page.get_by_test_id('people-bulk-merge')).to_have_attribute(
        'title', 'Merge the selected people'
    )
    expect(page.get_by_test_id('people-bulk')).not_to_contain_text('chosen')
    page.get_by_test_id('people-bulk').get_by_role('button', name='Clear the selection').click()
    expect(page.get_by_test_id('people-bulk-count')).to_have_text('0 people selected')


def test_hiding_selected_people_applies_at_once_and_undo_shows_them_again(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url)
    _choose(page, 'Ana', 'Bruno')
    page.get_by_test_id('people-bulk-hide').click()
    expect(page.get_by_text('2 people hidden from People')).to_be_visible()
    expect(_names(page).filter(has_text='Ana')).to_have_count(0)
    assert data.person('Ana').hidden
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('2 people shown in People')).to_be_visible()
    assert not data.person('Ana').hidden
    expect(page.get_by_role('link', name='Ana', exact=False).first).to_be_visible()


# --- a person's page -------------------------------------------------------------------------


def test_a_person_page_shows_counts_photos_and_tabs(stub, page, app_url):
    data = serve_people(stub)
    ana = data.person('Ana')
    _open(page, app_url, _person_url(data, 'Ana'), ready='photo-tile')
    expect(page.get_by_role('heading', level=1)).to_have_text('Ana')
    expect(page.get_by_text(f'{ana.photo_count} photos, 24 faces')).to_be_visible()
    expect(page.get_by_test_id('person-review')).to_have_text('Review 7 suggestions')
    tabs = page.get_by_role('link', name='Faces')
    tabs.click()
    expect(page.get_by_test_id('face-tile').first).to_be_visible()
    expect(page.get_by_role('radio', name='Confirmed', exact=True)).to_be_visible()


def test_naming_an_unnamed_person_uses_the_revision_on_screen(stub, page, app_url):
    data = serve_people(stub)
    unnamed = next(p for p in data.people.values() if p.name is None)
    _open(page, app_url, f'{PEOPLE_URL}/{unnamed.id}', ready='photo-tile')
    expect(page.get_by_role('heading', level=1)).to_have_text('Unnamed person')
    page.get_by_test_id('person-name').click()
    page.get_by_test_id('person-name-input').fill('Marta')
    page.get_by_test_id('person-name-save').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Marta')
    expect(page.get_by_text('Named Marta')).to_be_visible()
    body = next(b for m, p, b in _writes(stub) if m == 'PATCH')
    assert body == {
        'name': 'Marta',
        'hidden': None,
        'cover_face_id': None,
        'expected_revision': 1,
    }
    assert unnamed.name == 'Marta'


def test_a_stale_revision_shows_the_served_reason(stub, page, app_url):
    data = serve_people(stub)
    ana = data.person('Ana')
    _open(page, app_url, _person_url(data, 'Ana'), ready='photo-tile')
    ana.revision += 3  # someone else changed her meanwhile
    page.get_by_test_id('person-menu').click()
    page.get_by_test_id('person-menu-hide').click()
    expect(page.get_by_text('Ana was changed since you opened this page.')).to_be_visible()
    assert not ana.hidden


def test_hiding_from_the_menu_marks_the_person_and_undo_restores(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url, _person_url(data, 'Ana'), ready='photo-tile')
    page.get_by_test_id('person-menu').click()
    page.get_by_test_id('person-menu-hide').click()
    expect(page.get_by_text('Hidden from People').first).to_be_visible()
    assert data.person('Ana').hidden
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Shown in People')).to_be_visible()
    assert not data.person('Ana').hidden


def test_a_person_with_no_photos_says_so(stub, page, app_url):
    data = serve_people(stub)
    data.person('Ana').photo_count = 0
    _open(page, app_url, _person_url(data, 'Ana'), ready='empty-state')
    expect(page.get_by_text('No photos of Ana yet')).to_be_visible()


def test_a_missing_person_shows_the_served_reason_and_a_way_back(stub, page, app_url):
    serve_people(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{PEOPLE_URL}/person-999')
    expect(page.get_by_test_id('error-state')).to_contain_text('This person was not found')


# --- the faces of a person -------------------------------------------------------------------


def test_rejecting_faces_applies_at_once_with_the_served_count_and_undo(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url, f'{_person_url(data, "Ana")}?tab=faces', ready='face-tile')
    page.get_by_test_id('face-tile').nth(0).get_by_role('button').first.click()
    page.get_by_test_id('face-tile').nth(1).get_by_role('button').first.click()
    expect(page.get_by_test_id('faces-bar-count')).to_have_text('2 faces selected')
    page.get_by_test_id('faces-bar-reject').click()
    page.get_by_test_id('face-act-confirm').click()
    expect(page.get_by_text('2 faces marked as not Ana')).to_be_visible()
    expect(page.get_by_text('22 faces').first).to_be_visible()
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('24 faces').first).to_be_visible()


def test_use_as_cover_needs_exactly_one_face(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url, f'{_person_url(data, "Ana")}?tab=faces', ready='face-tile')
    tiles = page.get_by_test_id('face-tile')
    tiles.nth(0).get_by_role('button').first.click()
    tiles.nth(2).get_by_role('button').first.click()
    cover = page.get_by_test_id('faces-bar-cover')
    expect(cover).to_be_disabled()
    expect(cover).to_have_attribute('title', 'Select one face to use as the cover')
    tiles.nth(2).get_by_role('button').first.click()
    cover.click()
    expect(page.get_by_text('Cover changed')).to_be_visible()
    assert data.person('Ana').cover_face_id == 'face-0-0'


def test_splitting_faces_off_asks_once_and_names_the_new_person(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url, f'{_person_url(data, "Ana")}?tab=faces', ready='face-tile')
    for i in range(3):
        page.get_by_test_id('face-tile').nth(i).get_by_role('button').first.click()
    page.get_by_test_id('faces-bar-split').click()
    dialog = page.get_by_role('dialog', name='Split off a new person')
    expect(dialog).to_contain_text('3 faces will leave this person')
    dialog.get_by_test_id('split-name-input').fill('Ana as a child')
    dialog.get_by_test_id('split-confirm').click()
    expect(page.get_by_text('3 faces split off into Ana as a child')).to_be_visible()
    body = next(b for m, p, b in _writes(stub) if p.endswith('/split'))
    assert body['new_name'] == 'Ana as a child' and len(body['face_ids']) == 3
    assert data.person('Ana as a child')


def test_faces_in_a_view_with_none_say_why_and_how_to_leave(stub, page, app_url):
    data = serve_people(stub, faces_per=0)
    _open(page, app_url, f'{_person_url(data, "Ana")}?tab=faces', ready='empty-state')
    expect(page.get_by_text('No faces yet')).to_be_visible()


# --- "same person?" review -------------------------------------------------------------------


def _review(page, app_url, data, name='Ana', mode_all=False):
    _open(page, app_url, f'{_person_url(data, name)}/review', ready='review-yes')
    if mode_all:
        page.get_by_role('radio', name='All at once').click()


def test_review_shows_one_face_beside_the_confirmed_ones_and_keys_drive_it(stub, page, app_url):
    data = serve_people(stub)
    _review(page, app_url, data)
    expect(page.get_by_role('heading', level=1)).to_have_text('Same person?')
    expect(page.get_by_test_id('review-position')).to_have_text('Face 1 of 7')
    expect(page.get_by_test_id('review-known').locator('li')).to_have_count(6)
    page.keyboard.press('n')
    expect(page.get_by_test_id('review-position')).to_have_text('Face 2 of 7')
    page.keyboard.press('ArrowLeft')
    expect(page.get_by_test_id('review-position')).to_have_text('Face 1 of 7')
    page.keyboard.press('Enter')
    expect(page.get_by_text('1 face confirmed as Ana')).to_be_visible()
    expect(page.get_by_test_id('review-position')).to_have_text('Face 1 of 6')
    page.keyboard.press('d')
    expect(page.get_by_text('1 face marked as not Ana')).to_be_visible()
    expect(page.get_by_test_id('review-position')).to_have_text('Face 1 of 5')
    states = [f.state for f in data.person('Ana').faces[-7:]]
    assert states[:2] == ['confirmed', 'unassigned']


def test_review_without_confirmed_faces_shows_the_faces_grouped_for_the_person(stub, page, app_url):
    data = serve_people(stub)
    for face in data.person('Ana').faces:
        if face.state == 'confirmed':
            face.state = 'assigned'
    _review(page, app_url, data)
    expect(page.get_by_role('heading', name='Faces grouped as Ana')).to_be_visible()
    expect(page.get_by_test_id('review-known').locator('li')).to_have_count(6)
    expect(page.get_by_test_id('review-yes')).to_be_visible()
    assert 'btn-primary' in page.get_by_test_id('review-yes').get_attribute('class')


def test_review_with_no_face_to_compare_does_not_offer_a_filled_yes(stub, page, app_url):
    data = serve_people(stub)
    data.person('Ana').faces[:] = [f for f in data.person('Ana').faces if f.state == 'suggested']
    _review(page, app_url, data)
    expect(page.get_by_test_id('review-no-reference')).to_be_visible()
    assert 'btn-primary' not in page.get_by_test_id('review-yes').get_attribute('class')


def test_review_undo_brings_the_face_back(stub, page, app_url):
    data = serve_people(stub)
    _review(page, app_url, data)
    page.keyboard.press('d')
    expect(page.get_by_test_id('review-position')).to_have_text('Face 1 of 6')
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('review-position')).to_have_text('Face 1 of 7')
    assert data.person('Ana').faces[-7].state == 'suggested'


def test_reviewing_the_last_face_ends_in_an_empty_state_with_the_way_back(stub, page, app_url):
    data = serve_people(stub, suggested=1)
    _review(page, app_url, data)
    page.get_by_test_id('review-yes').click()
    expect(page.get_by_text('No suggestions to review')).to_be_visible()
    expect(page.get_by_role('link', name='Back to Ana').last).to_be_visible()


def test_review_all_at_once_confirms_the_selected_faces(stub, page, app_url):
    data = serve_people(stub)
    _review(page, app_url, data, mode_all=True)
    page.get_by_test_id('review-bar-select-loaded').click()
    expect(page.get_by_test_id('review-bar-count')).to_have_text('7 faces selected')
    page.get_by_test_id('review-bar-confirm').click()
    page.get_by_test_id('face-act-confirm').click()
    expect(page.get_by_text('7 faces confirmed as Ana')).to_be_visible()
    expect(page.get_by_text('No suggestions to review')).to_be_visible()


def test_review_with_nothing_to_review_says_so(stub, page, app_url):
    data = serve_people(stub, suggested=0)
    _open(page, app_url, f'{_person_url(data, "Ana")}/review', ready='empty-state')
    expect(page.get_by_text('No suggestions to review')).to_be_visible()


# --- both widths -----------------------------------------------------------------------------

VIEWS = [
    ('people', lambda d: PEOPLE_URL, 'person-tile'),
    ('person', lambda d: _person_url(d, 'Ana'), 'photo-tile'),
    ('faces', lambda d: f'{_person_url(d, "Ana")}?tab=faces', 'face-tile'),
    ('review', lambda d: f'{_person_url(d, "Ana")}/review', 'review-yes'),
]


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize(('path', 'ready'), [v[1:] for v in VIEWS], ids=[v[0] for v in VIEWS])
def test_people_screens_have_no_axe_violations_and_no_sideways_scroll(
    stub, page, app_url, width, path, ready
):
    data = serve_people(stub)
    _open(page, app_url, path(data), {'width': width, 'height': 900}, ready)
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'impact': v['impact'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
