"""Search understands a sentence (lane F10a): Enter on words shows one chip per thing the product
understood (served label, icon, a remove button), the words left over and the served note. A chip
taken out searches again without it; a chip with other readings has a menu; a `rule` chip opens the
grouped-filter builder; a question to the model (offered only when the served `questions` setting is
not `off`) shows a busy state and then the same chips, the model's marked. Answered by the stub
(`stub_understand.py`); the search itself by `stub_places_search.py`."""

from __future__ import annotations

import re

from browse_stub import serve_browse
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_understand import (
    ASK_FAILURE,
    ASK_NOTE,
    FAILED_NOTE,
    FAILURE,
    MODEL_LABEL,
    REFUSED_NOTE,
    UNSURE_NOTE,
    serve_understand,
)


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
SEARCH = f'{LIBRARY_URL}/search'


def _open(stub, page, app_url, query='', viewport=DESKTOP, **serve):
    live = serve_browse(stub, compiled=('rule',))
    seen = serve_understand(stub, **serve)
    seen['requests'] = []
    page.on('request', lambda request: seen['requests'].append(request.url))
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{SEARCH}{query}')
    expect(page.get_by_test_id('search-screen')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return live, seen


def _search(page, words):
    box = page.get_by_test_id('search-input')
    box.fill(words)
    box.press('Enter')


def _chips(page):
    return page.get_by_test_id('understood-chip')


def _results(page):
    return page.get_by_test_id('photo-tile')


def test_a_sentence_becomes_chips_and_the_words_left_over(stub, page, app_url):
    _, seen = _open(stub, page, app_url)
    _search(page, 'pizza in Italy 2019')
    expect(page).to_have_url(re.compile(r'search\?q=pizza\+in\+Italy\+2019$'))
    expect(_chips(page)).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    expect(_chips(page).nth(0)).to_contain_text('Italy')
    expect(_chips(page).nth(0)).to_have_attribute('data-kind', 'place')
    expect(_chips(page).nth(1)).to_contain_text('2019')
    expect(_chips(page).nth(1).locator('svg').first).to_be_visible()
    expect(page.get_by_test_id('understood-words')).to_have_text('Also searching for: pizza')
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert seen['understand'][-1]['q'] == ['pizza in Italy 2019']
    assert 'drop' not in seen['understand'][-1]


def test_the_search_carries_the_served_filter_and_the_words_left_over(stub, page, app_url):
    _, seen = _open(stub, page, app_url)
    _search(page, 'pizza in Italy 2019')
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    last = [u for u in seen['requests'] if '/library/search?' in u][-1]
    assert 'q=pizza&' in last + '&' and 'place=country%3AIT' in last
    assert 'taken_from=2019-01-01' in last and 'taken_to=2019-12-31' in last


def test_an_offered_chip_is_ranked_not_filtered_until_it_is_tapped(stub, page, app_url):
    _, seen = _open(stub, page, app_url, '?q=cats+in+Italy')
    offered = page.get_by_role('button', name='Only photos with Cat — tap to filter')
    expect(offered).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(_chips(page).nth(0)).to_have_attribute('data-applied', 'false')
    expect(_chips(page).nth(1)).to_have_attribute('data-applied', 'true')
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # the search carries the sentence's words and the applied place, and no class filter
    last = [u for u in seen['requests'] if '/library/search?' in u][-1]
    assert 'q=cats&' in last + '&' and 'place=country%3AIT' in last and 'class_name=cat' not in last
    offered.click()
    expect(page).to_have_url(re.compile(r'apply=class%3Acat'))
    assert seen['understand'][-1]['apply'] == ['class:cat']
    expect(_chips(page).nth(0)).to_have_attribute('data-applied', 'true', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('button', name=re.compile('^Only photos with'))).to_have_count(0)
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    last = [u for u in seen['requests'] if '/library/search?' in u][-1]
    assert 'class_name=cat' in last and 'q=' not in last


def test_taking_a_chip_out_searches_again_and_its_words_go_back(stub, page, app_url):
    _, seen = _open(stub, page, app_url, '?q=pizza+in+Italy+2019')
    expect(_chips(page)).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('button', name='Remove Italy').click()
    expect(page).to_have_url(re.compile(r'drop=place%3Acountry%3AIT'))
    expect(_chips(page)).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('understood-words')).to_have_text(
        'Also searching for: pizza in Italy'
    )
    assert seen['understand'][-1]['drop'] == ['place:country:IT']
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_delete_on_a_focused_chip_takes_it_out_and_focus_moves_on(stub, page, app_url):
    _open(stub, page, app_url, '?q=pizza+in+Italy+2019')
    expect(_chips(page)).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('button', name='Remove Italy').focus()
    page.keyboard.press('Delete')
    expect(_chips(page)).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    focused = page.evaluate(
        "() => document.activeElement?.closest('[data-testid=understood-chip]')?.dataset.kind"
    )
    assert focused == 'date'


def test_a_chip_with_other_readings_is_chosen_by_keyboard(stub, page, app_url):
    _, seen = _open(stub, page, app_url, '?q=Paris')
    expect(_chips(page)).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    expect(_chips(page)).to_contain_text('Paris, the city')
    page.get_by_role('button', name='Other readings of Paris, the city').focus()
    page.keyboard.press('Enter')
    item = page.get_by_role('menuitem', name='Paris, the person')
    expect(item).to_be_focused()
    page.keyboard.press('Escape')
    expect(item).to_have_count(0)
    expect(page.get_by_role('button', name='Other readings of Paris, the city')).to_be_focused()
    page.keyboard.press('Enter')
    page.keyboard.press('Enter')
    expect(page).to_have_url(re.compile(r'pick=person%3Aparis-1'))
    expect(_chips(page)).to_contain_text('Paris, the person', timeout=ACTION_TIMEOUT_MS)
    assert seen['understand'][-1]['pick'] == ['person:paris-1']


def test_a_rule_chip_opens_the_grouped_filter_builder_and_is_removed_as_one(stub, page, app_url):
    _, seen = _open(stub, page, app_url, '?q=not+at+the+beach')
    expect(_chips(page)).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    expect(_chips(page)).to_have_attribute('data-kind', 'rule')
    page.get_by_test_id('understood-rule-open').click()
    dialog = page.get_by_test_id('grouped-filter-dialog')
    expect(dialog.get_by_test_id('rule-condition').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
    expect(dialog).to_have_count(0)
    page.get_by_role('button', name='Remove Advanced rule: not Objects: beach').click()
    expect(page).to_have_url(re.compile(r'drop=rule%3Ad7c152451df0'))
    expect(_chips(page)).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert seen['understand'][-1]['drop'] == ['rule:d7c152451df0']


def test_nothing_understood_says_the_served_note(stub, page, app_url):
    _open(stub, page, app_url, '?q=xyzzy')
    expect(page.get_by_test_id('understood-note')).to_have_text(
        UNSURE_NOTE, timeout=ACTION_TIMEOUT_MS
    )
    expect(_chips(page)).to_have_count(0)
    expect(page.get_by_test_id('understood-words')).to_have_count(0)
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_sentence_that_could_not_be_read_is_searched_as_typed_with_the_served_error(
    stub, page, app_url
):
    _open(stub, page, app_url, '?q=beach', fail=True)
    expect(page.get_by_test_id('understood-note')).to_contain_text(
        FAILURE['detail'], timeout=ACTION_TIMEOUT_MS
    )
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_box_keeps_its_suggestions_beside_the_chips(stub, page, app_url):
    _open(stub, page, app_url, '?q=pizza+in+Italy+2019')
    expect(_chips(page)).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    box = page.get_by_test_id('search-input')
    box.fill('por')
    options = page.get_by_role('listbox', name='Suggestions').get_by_role('option')
    expect(options).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    box.press('Escape')
    expect(options).to_have_count(0)
    expect(page.get_by_test_id('search-input')).to_be_focused()
    box.fill('port')
    expect(options).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    box.press('ArrowDown')
    box.press('Enter')
    expect(page).to_have_url(re.compile(r'place=country%3APT'))
    expect(page.get_by_test_id('filter-chip').first).to_contain_text('Portugal')


# ------------------------------------------------------------------ questions


def test_the_question_switch_is_absent_while_questions_are_off(stub, page, app_url):
    _open(stub, page, app_url)
    expect(page.get_by_test_id('search-input')).to_be_visible()
    expect(page.get_by_test_id('ask-toggle')).to_have_count(0)


def test_a_question_shows_a_busy_state_and_then_chips_with_the_model_marked(stub, page, app_url):
    _, seen = _open(stub, page, app_url, questions='local', running_polls=2)
    toggle = page.get_by_test_id('ask-toggle')
    expect(toggle).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    toggle.check()
    _search(page, 'What did we eat in Italy 2019')
    expect(page).to_have_url(re.compile(r'ask=1'))
    expect(page.get_by_test_id('understood-busy')).to_contain_text('Asking the model')
    expect(_chips(page)).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    model = page.locator('[data-testid=understood-chip][data-source=model]')
    expect(model).to_have_count(1)
    expect(model.get_by_test_id('chip-model-mark')).to_contain_text(MODEL_LABEL)
    expect(page.get_by_test_id('understood-note')).to_have_text(ASK_NOTE)
    assert seen['ask'] == [{'question': 'What did we eat in Italy 2019'}]
    assert len(set(seen['ask_reads'])) == 1 and len(seen['ask_reads']) >= 3
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_refused_or_failed_question_says_the_served_note_and_searches_as_typed(
    stub, page, app_url
):
    _open(stub, page, app_url, '?q=Refuse+me&ask=1', questions='local', running_polls=0)
    expect(page.get_by_test_id('understood-note')).to_have_text(
        REFUSED_NOTE, timeout=ACTION_TIMEOUT_MS
    )
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.goto(f'{page.url.split("?")[0]}?q=Fail+me&ask=1')
    expect(page.get_by_test_id('understood-note')).to_have_text(
        FAILED_NOTE, timeout=ACTION_TIMEOUT_MS
    )


def test_a_question_that_errors_shows_the_error_and_no_results_until_the_switch_is_turned_off(
    stub, page, app_url
):
    _open(stub, page, app_url, '?q=What+did+we+eat&ask=1', questions='local', ask_fail=True)
    error = page.get_by_role('alert').filter(has_text=ASK_FAILURE['detail'])
    expect(error).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(_results(page)).to_have_count(0)
    toggle = page.get_by_test_id('ask-toggle')
    expect(toggle).to_be_checked()
    toggle.uncheck()
    expect(page).not_to_have_url(re.compile(r'ask=1'))
    expect(_results(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(error).to_have_count(0)


def test_the_question_switch_follows_the_address_and_resets_when_ask_leaves_it(stub, page, app_url):
    _open(stub, page, app_url, questions='local', running_polls=0)
    toggle = page.get_by_test_id('ask-toggle')
    expect(toggle).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    toggle.check()
    _search(page, 'What did we eat in Italy 2019')
    expect(page).to_have_url(re.compile(r'ask=1'))
    expect(_chips(page)).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    page.go_back()
    expect(page).not_to_have_url(re.compile(r'ask=1'))
    expect(toggle).not_to_be_checked()
    _search(page, 'paris')
    expect(page).not_to_have_url(re.compile(r'ask=1'))


def test_it_fits_a_phone_with_chips_and_a_note(stub, page, app_url):
    _open(stub, page, app_url, '?q=pizza+in+Italy+2019', viewport=NARROW)
    expect(_chips(page)).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('() => document.documentElement.scrollWidth <= window.innerWidth')
    for button in page.get_by_role('button', name=re.compile('^Remove (Italy|2019)$')).all():
        assert button.bounding_box()['height'] >= 24
