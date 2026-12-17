"""The knowledge graph's facts on screen: who a person is often with and their groups, why a
memory was made and what it is about, the new memory kinds, and the home the library inferred."""

from __future__ import annotations

import re

from calendar_stub import serve_calendar as serve_library_calendar
from harness.constants import ACTION_TIMEOUT_MS
from memories_stub import MEMORY_URL, add_graph_memories, default_memories, serve_memories
from people_stub import group_of, relation, serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library, serve_ranking
from stub_places_search import serve_search


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
PEOPLE_URL = f'{LIBRARY_URL}/people'
SETTINGS = f'{LIBRARY_URL}/settings'


def _scrolls_sideways(page) -> int:
    return page.evaluate('document.documentElement.scrollWidth - window.innerWidth')


def _serve_related(stub):
    """People where Ana is often with Bruno and an unnamed person, and in one group of three."""
    data = serve_people(stub)
    ana, bruno, unnamed = data.person('Ana'), data.person('Bruno'), data.people['person-002']
    ana.often_with = [relation(bruno, 12), relation(unnamed, 1, None)]
    ana.groups = [group_of([ana, bruno, data.person('Carla')], 9)]
    return data


def _open_person(page, app_url, person_id='person-000', viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{PEOPLE_URL}/{person_id}')
    expect(page.get_by_test_id('person-screen')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


# --- the person page -----------------------------------------------------------------------


def test_a_person_page_lists_who_they_are_often_with_and_their_groups(stub, page, app_url):
    _serve_related(stub)
    _open_person(page, app_url)
    often = page.get_by_test_id('person-often-with')
    expect(often.get_by_role('heading', name='Often with')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(often.get_by_role('link')).to_have_text(['Bruno 12 days', 'Unnamed person 1 day'])
    expect(often.get_by_role('link').first).to_have_attribute(
        'title', re.compile(r'^Last together')
    )
    groups = page.get_by_test_id('person-groups')
    expect(groups.get_by_role('heading', name='Groups')).to_be_visible()
    expect(groups.get_by_role('link')).to_have_text(['Bruno', 'Carla'])
    expect(groups).to_contain_text('9 days together')


def test_a_person_chip_opens_that_persons_page_and_back_returns(stub, page, app_url):
    _serve_related(stub)
    _open_person(page, app_url)
    page.get_by_test_id('person-often-with').get_by_role('link', name=re.compile('^Bruno')).click()
    expect(page).to_have_url(f'{app_url}{PEOPLE_URL}/person-001', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('heading', level=1)).to_have_text('Bruno')
    expect(page.get_by_test_id('person-relations')).to_have_count(0)
    # Back returns to the People page, not the browser's previous entry (9f4811c2d5).
    page.get_by_test_id('page-back').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('People')


def test_a_person_the_graph_has_not_related_shows_no_relations_row(stub, page, app_url):
    serve_people(stub)
    _open_person(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Ana')
    expect(page.get_by_test_id('person-relations')).to_have_count(0)


def test_the_person_page_at_430_px_wraps_its_chips(stub, page, app_url):
    _serve_related(stub)
    _open_person(page, app_url, viewport=NARROW)
    expect(page.get_by_test_id('person-relations')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _scrolls_sideways(page) <= 0
    for link in page.get_by_test_id('person-relations').get_by_role('link').all():
        box = link.bounding_box()
        assert box and box['height'] >= 24, box


# --- the memory page -----------------------------------------------------------------------


def _open_memory(stub, page, app_url, memory_id, viewport=DESKTOP):
    data = default_memories()
    add_graph_memories(data)
    serve_memories(stub, data)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{MEMORY_URL}/{memory_id}')
    expect(page.get_by_test_id('memory-why')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_group_memory_says_why_and_what_it_is_about_with_links_where_there_is_a_page(
    stub, page, app_url
):
    _open_memory(stub, page, app_url, 'mem-101')
    why = page.get_by_test_id('memory-why')
    expect(page.get_by_role('heading', name='Why this memory')).to_be_visible()
    expect(why).to_contain_text('The three of you were together on 9 days over 4 years.')
    expect(why.get_by_role('heading', name='About')).to_be_visible()
    about = page.get_by_test_id('memory-about')
    expect(about.locator('li')).to_have_text(
        ['Ana, Bruno and Carla', 'Ana', 'Saturday in Sintra', 'Sintra']
    )
    expect(about.get_by_role('link')).to_have_text(['Ana', 'Saturday in Sintra', 'Sintra'])
    expect(about.get_by_role('link').first).to_have_attribute(
        'href', re.compile(r'/library/people/person-000$')
    )
    expect(about.get_by_role('link').nth(1)).to_have_attribute(
        'href', re.compile(r'/library/events/evt-1$')
    )
    expect(about.get_by_role('link').last).to_have_attribute(
        'href', re.compile(r'/library/search\?.*place=locality%3A2267057')
    )


def test_a_last_seen_memory_lists_each_served_sentence_and_links_its_trip(stub, page, app_url):
    _open_memory(stub, page, app_url, 'mem-102')
    expect(page.get_by_test_id('memory-why').locator('ul').first.locator('li')).to_have_text(
        ['You last saw Ana 14 months ago.', 'You were together on most weekends before that.']
    )
    expect(
        page.get_by_test_id('memory-about').get_by_role('link', name='Trip to Porto')
    ).to_have_attribute('href', re.compile(r'/library/events/trip-1$'))


def test_a_memory_the_graph_did_not_touch_keeps_its_reasons_and_gains_no_subject_chips(
    stub, page, app_url
):
    serve_memories(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{MEMORY_URL}/mem-1')
    expect(page.get_by_test_id('memory-reasons')).to_contain_text(
        'Photos in this memory', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('memory-about')).to_have_count(0)
    expect(page.get_by_role('heading', name='Why this memory')).to_have_count(1)


def test_the_memory_page_at_430_px_does_not_scroll_sideways(stub, page, app_url):
    _open_memory(stub, page, app_url, 'mem-101', viewport=NARROW)
    assert _scrolls_sideways(page) <= 0


def test_the_new_kinds_are_listed_by_their_served_labels(stub, page, app_url):
    data = default_memories()
    add_graph_memories(data)
    serve_memories(stub, data)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{MEMORY_URL}')
    kinds = page.get_by_test_id('memory-kinds')
    expect(kinds.get_by_role('button', name=re.compile(r'^Groups\s+1$'))).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(
        kinds.get_by_role('button', name=re.compile(r'^Last time together\s+1$'))
    ).to_be_visible()


# --- the settings page ---------------------------------------------------------------------


def _open_settings(stub, page, app_url, viewport=DESKTOP):
    data = serve_library_calendar(stub)
    serve_ranking(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{SETTINGS}')
    expect(page.get_by_test_id('setting-memories-enabled')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return data


def test_the_inferred_home_is_offered_with_its_date_and_confirmed_by_a_press(stub, page, app_url):
    _open_settings(stub, page, app_url)
    card = page.get_by_test_id('home-suggestion')
    expect(card).to_contain_text('We think home is Portugal, since Mar 4, 2025.')
    page.get_by_role('button', name='Confirm Portugal as home').click()
    expect(page.get_by_test_id('home-place-name')).to_have_text(
        'Portugal', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('home-suggestion')).to_have_count(0)
    patches = [body for (method, _path, body) in stub.calls if method == 'PATCH']
    assert patches[-1]['home_place'] == 'country:PT'


def test_no_home_is_offered_when_the_library_found_none_or_one_is_set(stub, page, app_url):
    data = serve_library_calendar(stub)
    serve_ranking(stub)
    data.settings.update(home_inferred=None, home_inferred_since=None)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{SETTINGS}')
    expect(page.get_by_test_id('home-place-name')).to_have_text(
        'Not set', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('home-suggestion')).to_have_count(0)
    data.settings.update(
        home_place={'key': 'country:ES', 'name': 'Spain'},
        home_inferred={'key': 'country:PT', 'name': 'Portugal'},
        home_inferred_since='2025-03-04',
    )
    page.reload()
    expect(page.get_by_test_id('home-place-name')).to_have_text('Spain', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('home-suggestion')).to_have_count(0)


def test_the_home_offer_at_430_px_fits_and_its_button_is_44_px_high(stub, page, app_url):
    _open_settings(stub, page, app_url, NARROW)
    assert _scrolls_sideways(page) <= 0
    box = page.get_by_test_id('use-suggested-home').bounding_box()
    assert box and box['height'] >= 44, box


def test_a_place_chip_opens_the_photos_taken_there_and_back_returns(stub, page, app_url):
    _open_memory(stub, page, app_url, 'mem-101')
    serve_library(stub)
    serve_search(stub)  # the place chip lands on the search screen
    page.get_by_test_id('memory-about').get_by_role('link', name='Sintra', exact=True).click()
    expect(page).to_have_url(re.compile(r'/library/search\?.*place=locality%3A2267057'))
    expect(page.get_by_test_id('search-screen')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.go_back()
    expect(page.get_by_test_id('memory-why')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
