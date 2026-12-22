"""Rules with actions and imports on stub data. Rules: the list with each rule's trigger, actions
and on or off state, the editor (name, trigger, the filter in the rule builder, actions from the
closed list, a served preview count before saving), saving, turning a rule off, deleting it, and
the runs with Undo. Imports: the served sentence and the items earlier imports brought in. Every
sentence checked is the stub's."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from held_library_reads import HeldReads
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from tidy_stub import (
    KEYWORD_RULE_ID,
    RECEIPTS_ID,
    SENTENCE_IMPORTS_EMPTY,
    SENTENCE_IMPORTS_LIST,
    SENTENCE_RULE_OFF,
    SENTENCE_RUN_BUSY,
    serve_tidy,
)


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
RULES = f'{LIBRARY_URL}/rules'
IMPORTS = f'{LIBRARY_URL}/imports'


def _open(page, app_url, path=RULES, ready='rule-row', viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _row(page, title):
    return page.get_by_test_id('rule-row').filter(has_text=title)


def test_the_list_shows_each_rule_with_its_trigger_actions_and_state(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Rules')
    expect(page.get_by_test_id('rule-row')).to_have_count(2)
    receipts = _row(page, 'Receipts to Family')
    expect(receipts.get_by_test_id('rule-state')).to_have_text('On')
    expect(receipts).to_contain_text('When text is read')
    expect(receipts).to_contain_text('Add to an album')
    expect(_row(page, 'Invoices get a keyword').get_by_test_id('rule-state')).to_have_text('Off')


def test_there_is_one_primary_button_and_it_makes_a_rule(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    assert page.locator('main .btn-primary').count() == 1
    expect(page.get_by_test_id('rule-new')).to_have_class(re.compile('btn-primary'))


def test_a_new_rule_previews_by_the_server_then_saves_as_a_new_rule(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    page.get_by_test_id('rule-new').click()
    page.get_by_test_id('rule-title').fill('Favorites to Family')
    page.get_by_test_id('rule-trigger').select_option('ingested')
    expect(page.get_by_test_id('rule-preview-incomplete')).to_be_visible()
    page.get_by_test_id('rule-action-kind').first.select_option('set_favourite')
    expect(page.get_by_test_id('rule-preview')).to_have_text(
        'The rule would act on 38 photos now.', timeout=ACTION_TIMEOUT_MS
    )
    assert data.previews and data.previews[-1][1]['title'] == 'Favorites to Family'
    page.get_by_test_id('rule-save').click()
    expect(page.get_by_text('Rule saved')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    rule_id, body = data.puts[-1]
    assert body['trigger'] == {'kind': 'ingested'}
    assert [a['kind'] for a in body['actions']] == ['set_favourite']
    assert body['actions'][0]['action_id'] is None
    assert rule_id in data.automations
    expect(_row(page, 'Favorites to Family')).to_be_visible()


def test_an_action_that_needs_an_album_or_a_keyword_asks_for_it(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    page.get_by_test_id('rule-new').click()
    page.get_by_test_id('rule-title').fill('Paperwork')
    save = page.get_by_test_id('rule-save')
    page.get_by_test_id('rule-action-kind').first.select_option('add_to_album')
    expect(page.get_by_test_id('rule-action-album').first).to_be_visible()
    page.get_by_test_id('rule-action-kind').first.select_option('add_keyword')
    keyword = page.get_by_test_id('rule-action-keyword').first
    expect(keyword).to_be_visible()
    expect(save).to_have_attribute('aria-disabled', 'true')
    keyword.fill('Paperwork')
    expect(save).not_to_have_attribute('aria-disabled', 'true')


def test_editing_keeps_the_action_ids_and_saves_against_the_rule(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    _row(page, 'Receipts to Family').get_by_test_id('rule-edit').click()
    expect(page.get_by_test_id('rule-title')).to_have_value('Receipts to Family')
    page.get_by_test_id('rule-title').fill('Receipts to Family album')
    page.get_by_test_id('rule-save').click()
    expect(page.get_by_text('Rule saved')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    rule_id, body = data.puts[-1]
    assert rule_id == RECEIPTS_ID and body['actions'][0]['action_id'] == 'act-1'


def test_a_rule_is_turned_off_and_on_at_once_with_undo(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    _row(page, 'Receipts to Family').get_by_test_id('rule-toggle').click()
    expect(page.get_by_text('Rule turned off')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.automations[RECEIPTS_ID]['enabled'] is False
    page.get_by_role('button', name='Undo').click()
    expect(_row(page, 'Receipts to Family').get_by_test_id('rule-state')).to_have_text(
        'On', timeout=ACTION_TIMEOUT_MS
    )
    assert data.automations[RECEIPTS_ID]['enabled'] is True


def test_run_now_starts_the_rule_and_says_so(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    run = _row(page, 'Receipts to Family').get_by_test_id('rule-run')
    run.click()
    expect(page.get_by_text('Run the rules started')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.started == [RECEIPTS_ID]
    expect(page.get_by_test_id('followed-job')).to_have_text(
        'Receipts to Family finished', timeout=ACTION_TIMEOUT_MS
    )
    expect(run).to_be_enabled()


def test_run_now_shows_the_served_sentence_when_a_run_is_going_on(stub, page, app_url):
    data = serve_tidy(stub)
    data.run_busy = True
    _open(page, app_url)
    _row(page, 'Receipts to Family').get_by_test_id('rule-run').click()
    expect(page.get_by_text(SENTENCE_RUN_BUSY)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.started == []


def test_run_now_on_a_rule_that_is_off_shows_the_served_sentence(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    _row(page, 'Invoices get a keyword').get_by_test_id('rule-run').click()
    expect(page.get_by_text(SENTENCE_RULE_OFF)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.started == []


def test_deleting_a_rule_asks_once(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    _row(page, 'Invoices get a keyword').get_by_test_id('rule-delete').click()
    expect(page.get_by_role('dialog')).to_contain_text('Delete this rule?')
    page.get_by_role('button', name='Delete rule', exact=True).click()
    expect(_row(page, 'Invoices get a keyword')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert data.deleted == [KEYWORD_RULE_ID]


def test_the_runs_of_a_rule_have_their_served_sentences_and_undo(stub, page, app_url):
    data = serve_tidy(stub)
    _open(page, app_url)
    _row(page, 'Receipts to Family').get_by_test_id('rule-runs').click()
    runs = page.get_by_test_id('run-row')
    expect(runs).to_have_count(4, timeout=ACTION_TIMEOUT_MS)
    expect(runs.first).to_contain_text('Added 12 photos to Receipts.')
    expect(runs.nth(2).get_by_test_id('run-undone')).to_be_visible()
    expect(runs.nth(2).get_by_test_id('run-undo')).to_have_count(0)
    runs.first.get_by_test_id('run-undo').click()
    expect(page.get_by_text('Run undone')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.undone == ['op-run-0']


def test_a_rule_with_no_runs_says_so(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url)
    _row(page, 'Invoices get a keyword').get_by_test_id('rule-runs').click()
    expect(page.get_by_test_id('runs-empty')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_no_rules_is_an_empty_state_with_the_one_next_step(stub, page, app_url):
    data = serve_tidy(stub)
    data.automations.clear()
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{RULES}')
    state = page.get_by_test_id('empty-state')
    expect(state).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(state.get_by_test_id('rule-new')).to_be_visible()


def test_the_list_loads_and_fails_with_its_states(stub, page, app_url):
    serve_tidy(stub)
    held = HeldReads(stub, r'/library/automations$')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{RULES}')
    expect(page.get_by_test_id('rules-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    held.fail(500, '{"detail": "The rules could not be read."}')
    expect(page.get_by_test_id('error-state-message')).to_have_text(
        'The rules could not be read.', timeout=ACTION_TIMEOUT_MS
    )


def test_the_editor_is_usable_at_430(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url, viewport=NARROW)
    page.get_by_test_id('rule-new').click()
    expect(page.get_by_test_id('rule-title')).to_be_visible()
    assert (
        page.evaluate('document.documentElement.scrollWidth - document.documentElement.clientWidth')
        <= 0
    )
    box = page.get_by_test_id('rule-save').bounding_box()
    assert box is not None and box['height'] >= 44


# --- imports -----------------------------------------------------------------------------


def test_imports_show_the_served_sentence_and_what_came_in(stub, page, app_url):
    serve_tidy(stub)
    _open(page, app_url, IMPORTS, ready='import-row')
    expect(page.get_by_role('heading', level=1)).to_have_text('Imports')
    expect(page.get_by_test_id('imports-sentence')).to_have_text(SENTENCE_IMPORTS_LIST)
    expect(page.get_by_test_id('import-row')).to_have_count(6)
    expect(page.get_by_test_id('import-row').first).to_contain_text(
        'Google Photos/Trip/IMG_0000.JPG'
    )


def test_a_long_import_list_pages_with_a_count(stub, page, app_url):
    serve_tidy(stub, many=True)
    _open(page, app_url, IMPORTS, ready='import-row')
    page.set_viewport_size(DESKTOP)
    # Only the rows near the screen are drawn; the served count says how many there are, and
    # scrolling to the end reaches the last one.
    expect(page.get_by_text('30 items brought in from other services.')).to_be_visible()
    feed = page.get_by_role('feed', name='Imported items')
    expect(feed.get_by_role('article').first).to_have_attribute('aria-setsize', '30')
    assert page.get_by_test_id('import-row').count() < 30
    page.mouse.move(DESKTOP['width'] / 2, DESKTOP['height'] / 2)
    page.mouse.wheel(0, 100000)
    expect(page.get_by_text('Google Photos/Trip/IMG_0029.JPG')).to_be_visible()


def test_no_imports_says_why_and_what_to_do(stub, page, app_url):
    data = serve_tidy(stub)
    data.imports.clear()
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{IMPORTS}')
    state = page.get_by_test_id('empty-state')
    expect(state).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(state).to_contain_text(SENTENCE_IMPORTS_EMPTY)
    expect(state).not_to_contain_text('again')


def test_imports_fail_with_the_served_sentence(stub, page, app_url):
    serve_tidy(stub)
    stub.on('GET', r'/library/imports(\?|$)', (500, {'detail': 'The imports could not be read.'}))
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{IMPORTS}')
    expect(page.get_by_test_id('error-state-message')).to_have_text(
        'The imports could not be read.', timeout=ACTION_TIMEOUT_MS
    )
