"""A person's birth date: the offer on a named person's page, the dialog (day, month, optional
year), the server's refusal shown in the dialog, the served age on the page and "Remove birth
date"."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from people_stub import SENTENCE_NO_SUCH_DAY, serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
PEOPLE_URL = f'{LIBRARY_URL}/people'


def _open(page, app_url, data, name='Ana', viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{PEOPLE_URL}/{data.person(name).id}')
    expect(page.get_by_test_id('person-birth')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _fill(page, day, month, year=''):
    page.get_by_test_id('birth-day').fill(day)
    page.get_by_test_id('birth-month').select_option(month)
    page.get_by_test_id('birth-year').fill(year)


def test_a_named_person_offers_to_add_a_birth_date_and_the_page_shows_the_served_age(
    stub, page, app_url
):
    data = serve_people(stub)
    _open(page, app_url, data)
    expect(page.get_by_test_id('person-birth')).to_have_text('Add birth date')
    page.get_by_test_id('person-birth').click()
    expect(page.get_by_test_id('birth-save')).to_be_disabled()
    expect(page.get_by_test_id('birth-remove')).to_have_count(0)
    _fill(page, '12', '3', '2020')
    page.get_by_test_id('birth-save').click()
    expect(page.get_by_test_id('person-birth')).to_have_text('Born Mar 12, 2020, 6 years old')
    assert data.person('Ana').birth == {'day': 12, 'month': 3, 'year': 2020}
    stub.assert_fail_closed()


def test_a_day_the_month_lacks_is_refused_with_the_served_sentence_and_the_dialog_stays(
    stub, page, app_url
):
    data = serve_people(stub)
    _open(page, app_url, data)
    page.get_by_test_id('person-birth').click()
    _fill(page, '31', '4')
    page.get_by_test_id('birth-save').click()
    expect(page.get_by_test_id('birth-error')).to_have_text(SENTENCE_NO_SUCH_DAY)
    expect(page.get_by_test_id('birth-day')).to_be_visible()
    assert data.person('Ana').birth is None
    stub.assert_fail_closed()


def test_a_date_without_a_year_has_no_age_and_can_be_removed(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url, data)
    page.get_by_test_id('person-birth').click()
    _fill(page, '29', '2')
    page.get_by_test_id('birth-save').click()
    expect(page.get_by_test_id('person-birth')).to_have_text('Born February 29')
    page.get_by_test_id('person-birth').click()
    page.get_by_test_id('birth-remove').click()
    expect(page.get_by_test_id('person-birth')).to_have_text('Add birth date')
    assert data.person('Ana').birth is None
    stub.assert_fail_closed()


def test_the_dialog_is_reachable_by_keyboard_at_430(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url, data, viewport=NARROW)
    page.get_by_test_id('person-birth').focus()
    page.keyboard.press('Enter')
    expect(page.get_by_test_id('birth-day')).to_be_focused()
    page.keyboard.press('Tab')
    expect(page.get_by_test_id('birth-month')).to_be_focused()
    page.keyboard.press('Tab')
    expect(page.get_by_test_id('birth-year')).to_be_focused()
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('birth-day')).to_have_count(0)
    stub.assert_fail_closed()


def test_an_unnamed_person_has_no_birth_date_control(stub, page, app_url):
    data = serve_people(stub)
    unnamed = next(p for p in data.people.values() if p.name is None)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{PEOPLE_URL}/{unnamed.id}')
    expect(page.get_by_test_id('person-name')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('person-birth')).to_have_count(0)
    stub.assert_fail_closed()


def test_closing_the_dialog_returns_focus_to_the_button_that_opened_it(stub, page, app_url):
    data = serve_people(stub)
    _open(page, app_url, data)
    page.get_by_test_id('person-birth').click()
    expect(page.get_by_test_id('birth-save')).to_be_visible()
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('birth-save')).to_have_count(0)
    expect(page.get_by_test_id('person-birth')).to_be_focused()
