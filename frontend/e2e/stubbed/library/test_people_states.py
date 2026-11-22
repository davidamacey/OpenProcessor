"""The states of a person's page and the People grid's contrast (UX rule 5, 3.6, 6.4): the
loading page draws the avatar, the header act, the tabs and the photo grid; an empty photos tab
or faces tab gives one next step from the served counts; "Unnamed person" is readable."""

from __future__ import annotations

from contrast_js import SURFACE_RATIO
from harness.constants import ACTION_TIMEOUT_MS
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import hold


DESKTOP = {'width': 1440, 'height': 900}


def _person_url(data, name='Ana', query=''):
    return f'{LIBRARY_URL}/people/{data.person(name).id}{query}'


def test_a_loading_person_shows_the_avatar_the_acts_the_tabs_and_the_grid(stub, page, app_url):
    data = serve_people(stub)
    hold(stub, r'/library/people/person-[0-9]+$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{_person_url(data)}')
    loading = page.get_by_test_id('person-screen')
    expect(loading.get_by_test_id('person-avatar-skeleton')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(loading.get_by_test_id('person-actions-skeleton')).to_be_visible()
    expect(loading.get_by_test_id('person-tabs-skeleton')).to_be_visible()
    expect(loading.get_by_test_id('grid-skeleton-heading').first).to_be_visible()


def test_a_loading_person_draws_title_and_count_bars_not_the_word_person(stub, page, app_url):
    data = serve_people(stub)
    hold(stub, r'/library/people/person-[0-9]+$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{_person_url(data)}')
    loading = page.get_by_test_id('person-screen')
    expect(loading.get_by_test_id('title-skeleton')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(loading.get_by_test_id('description-skeleton')).to_be_visible()
    expect(loading.get_by_text('Person', exact=True)).to_have_count(0)
    expect(loading.get_by_role('heading', name='Person', exact=True)).to_have_count(0)


def test_a_loading_review_draws_the_toggle_and_the_action_row(stub, page, app_url):
    data = serve_people(stub)
    hold(stub, r'/library/people/person-[0-9]+/suggestions$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{_person_url(data)}/review')
    loading = page.get_by_test_id('review-loading')
    expect(loading).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('review-toggle-skeleton')).to_be_visible()
    expect(loading.get_by_test_id('review-acts-skeleton')).to_be_visible()


def _no_photos(stub):
    serve_library(stub, total=0)


def test_an_empty_photos_tab_offers_the_review_when_there_are_suggestions(stub, page, app_url):
    data = serve_people(stub)
    _no_photos(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{_person_url(data)}')
    empty = page.get_by_test_id('empty-state')
    expect(empty).to_contain_text('No photos of Ana yet', timeout=ACTION_TIMEOUT_MS)
    expect(empty.locator('.btn-primary')).to_have_count(1)
    expect(empty.get_by_test_id('person-empty-review')).to_have_text('Review 7 suggestions')


def test_an_empty_photos_tab_offers_the_faces_when_there_is_nothing_to_review(stub, page, app_url):
    data = serve_people(stub, suggested=0)
    _no_photos(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{_person_url(data)}')
    empty = page.get_by_test_id('empty-state')
    expect(empty).to_contain_text('No photos of Ana yet', timeout=ACTION_TIMEOUT_MS)
    expect(empty.locator('.btn-primary')).to_have_count(1)
    expect(empty.get_by_test_id('person-empty-faces')).to_have_attribute(
        'href', f'{_person_url(data, query="?tab=faces")}'
    )


def test_an_empty_faces_tab_offers_the_review_and_a_filtered_one_offers_all_faces(
    stub, page, app_url
):
    data = serve_people(stub)
    ana = data.person('Ana')
    ana.faces = [f for f in ana.faces if f.state == 'suggested']
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{_person_url(data, query="?tab=faces")}')
    empty = page.get_by_test_id('person-faces').get_by_test_id('empty-state')
    expect(empty).to_contain_text('No faces yet', timeout=ACTION_TIMEOUT_MS)
    expect(empty.locator('.btn-primary')).to_have_count(1)
    expect(empty.get_by_test_id('faces-empty-review')).to_have_text('Review 7 suggestions')

    bruno = data.person('Bruno')
    for f in bruno.faces:
        if f.state != 'suggested':
            f.state = 'assigned'
    page.goto(f'{app_url}{_person_url(data, "Bruno", "?tab=faces")}')
    page.get_by_role('radio', name='Confirmed', exact=True).click()
    filtered = page.get_by_test_id('person-faces').get_by_test_id('empty-state')
    expect(filtered).to_contain_text('No faces in this view', timeout=ACTION_TIMEOUT_MS)
    expect(filtered.locator('.btn-primary')).to_have_count(1)
    filtered.get_by_role('button', name='Show all faces').click()
    expect(page.get_by_test_id('face-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_unnamed_person_text_reaches_4_5_to_1_on_the_people_grid(stub, page, app_url):
    serve_people(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/people')
    page.get_by_test_id('person-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    unnamed = page.locator(
        '[data-testid=person-tile] span.truncate', has_text='Unnamed person'
    ).first
    expect(unnamed).to_be_visible()
    ratio = unnamed.evaluate(SURFACE_RATIO)
    assert ratio >= 4.5, ratio


def test_an_empty_person_tab_keeps_one_primary_act_on_the_screen(stub, page, app_url):
    data = serve_people(stub)
    _no_photos(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{_person_url(data)}')
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'No photos of Ana yet', timeout=ACTION_TIMEOUT_MS
    )
    screen = page.get_by_test_id('person-screen')
    expect(screen.locator('.btn-primary')).to_have_count(1)
    expect(screen.get_by_test_id('person-review')).to_be_visible()

    data.person('Ana').faces = [f for f in data.person('Ana').faces if f.state == 'suggested']
    page.goto(f'{app_url}{_person_url(data, query="?tab=faces")}')
    expect(page.get_by_test_id('person-faces').get_by_test_id('empty-state')).to_contain_text(
        'No faces yet', timeout=ACTION_TIMEOUT_MS
    )
    expect(screen.locator('.btn-primary')).to_have_count(1)
    expect(screen.get_by_test_id('person-review')).to_be_visible()
