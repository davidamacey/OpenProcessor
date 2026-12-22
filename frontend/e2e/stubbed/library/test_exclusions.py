"""The exclusion screens on stub data: the rule list with served counts, the new-rule form with
its served preview (levels, kinds, the holiday picker), the entries "Exclude…" of a person and
an object chip, a rule's page (level, on or off, note, coverage with photos still waiting,
remove with Undo), the reset, the no-visible-face switch, and the notice in the viewer."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from exclusions_stub import serve_excluded_viewer, serve_exclusions
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
EXCLUSIONS_URL = f'{LIBRARY_URL}/exclusions'
AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _open(page, app_url, path=EXCLUSIONS_URL, viewport=DESKTOP, ready='rule-row'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    page.get_by_test_id(ready).first.wait_for(timeout=ACTION_TIMEOUT_MS)


def _writes(stub):
    return [(m, p.split('/library/')[-1], b) for m, p, b in stub.calls]


def _row(page, label):
    return page.get_by_test_id('rule-row').filter(has_text=label)


# --- the list -------------------------------------------------------------------------------


def test_the_list_shows_every_rule_with_its_served_counts_and_level(stub, page, app_url):
    serve_exclusions(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Exclusions')
    expect(page.get_by_text('4 rules').first).to_be_visible()
    ana = _row(page, 'Ana')
    expect(ana.get_by_test_id('rule-counts')).to_have_text('412 photos left out 3 to review')
    expect(ana).to_contain_text('Hide')
    expect(ana.locator('img')).to_have_count(1)
    expect(ana.get_by_role('checkbox', name='Leave out photos of Ana')).to_be_checked()
    expect(_row(page, 'bicycle').locator('img')).to_have_count(0)
    expect(ana.get_by_role('link', name='Review 3 photos')).to_be_visible()
    freedom = _row(page, 'Freedom Day')
    expect(freedom).to_contain_text('Off')
    expect(freedom.get_by_test_id('rule-counts')).to_contain_text('4 not processed yet')
    expect(freedom.get_by_test_id('rule-review-link')).to_have_count(0)


def test_turning_a_rule_off_writes_against_its_revision_and_undo_turns_it_on(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url)
    _row(page, 'bicycle').get_by_test_id('rule-enabled').uncheck()
    expect(page.get_by_text('Rule for bicycle is off')).to_be_visible()
    method, path, body = _writes(stub)[-1]
    assert (method, path) == ('PATCH', 'exclusions/rule-002')
    assert body == {'enabled': False, 'expected_revision': 1}
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Rule for bicycle is on')).to_be_visible()
    assert data.rule('rule-002')['enabled'] is True


def test_the_switch_of_a_rule_has_one_label_on_the_list_and_on_the_rule_page(stub, page, app_url):
    serve_exclusions(stub)
    _open(page, app_url)
    on_list = page.get_by_test_id('rule-row').first.locator('label:has([data-testid=rule-enabled])')
    expect(on_list).to_have_text('Leave these photos out')
    _open(page, app_url, f'{EXCLUSIONS_URL}/rule-004', ready='coverage')
    on_page = page.locator('label:has([data-testid=rule-enabled])')
    expect(on_page).to_have_text('Leave these photos out')


def test_no_rules_says_why_and_offers_one_next_step(stub, page, app_url):
    serve_exclusions(stub, rules=[])
    _open(page, app_url, ready='empty-state')
    expect(page.get_by_text('No exclusion rules yet')).to_be_visible()
    expect(page.get_by_test_id('exclusions-new-empty')).to_have_class(re.compile('btn-primary'))
    expect(page.get_by_test_id('exclusions-new')).to_have_count(0)
    expect(page.get_by_test_id('exclusions-reset')).to_have_count(0)


# --- a new rule -----------------------------------------------------------------------------


def test_a_person_menu_opens_the_form_with_the_person_and_the_preview_is_served(
    stub, page, app_url
):
    data = serve_exclusions(stub)
    ana = data.people.person('Ana')
    _open(page, app_url, f'{LIBRARY_URL}/people/{ana.id}', ready='person-menu')
    page.get_by_test_id('person-menu').click()
    page.get_by_role('menuitem', name='Exclude…').click()
    form = page.get_by_role('dialog', name='New exclusion rule')
    expect(form).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(form.get_by_test_id('subject-person')).to_have_value(ana.id)
    expect(form.get_by_test_id('rule-preview-surfaces')).to_contain_text('Timeline')
    expect(form.get_by_test_id('rule-preview-candidates')).to_contain_text(
        '9 photos might also match'
    )
    expect(form.get_by_test_id('rule-preview-waiting')).to_contain_text(
        '2 photos are not processed yet'
    )
    expect(form.get_by_test_id('person-limit-note')).to_contain_text('face is not visible')
    form.get_by_test_id('rule-add').click()
    expect(
        page.get_by_text('Rule for Ana added. Your photos are being looked through now.')
    ).to_be_visible()
    body = data.created[0]
    assert body == {
        'subject_kind': 'person',
        'subject': {'person_id': ana.id},
        'level': 'hide',
        'note': None,
    }
    expect(page).to_have_url(f'{app_url}{EXCLUSIONS_URL}')
    expect(page.get_by_test_id('rule-row')).to_have_count(5)
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('rule-row')).to_have_count(4)
    assert ('DELETE', 'exclusions/rule-010') in [(m, p) for m, p, _ in _writes(stub)]


def test_an_object_chip_menu_opens_the_form_with_the_class(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url, f'{LIBRARY_URL}?class=bicycle', ready='class-chip')
    page.get_by_test_id('class-chip-menu').click()
    page.get_by_role('menuitem', name='Exclude…').click()
    expect(page.get_by_test_id('subject-class')).to_have_value('bicycle', timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('radio', name='Block').click()
    expect(page.get_by_test_id('rule-level-help')).to_contain_text('never appear in memories')
    expect(page.get_by_test_id('rule-preview-surfaces')).not_to_contain_text('Timeline')
    page.get_by_test_id('rule-add').click()
    expect(page.get_by_text('Rule for bicycle added')).to_be_visible()
    assert data.created[-1]['level'] == 'block'
    assert data.created[-1]['subject'] == {'class_name': 'bicycle'}


def test_the_form_asks_for_a_complete_subject_before_it_can_add(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url)
    page.get_by_test_id('exclusions-new').click()
    add = page.get_by_test_id('rule-add')
    expect(add).to_be_disabled()
    expect(page.get_by_test_id('rule-preview')).to_contain_text('Fill in the form')
    page.get_by_test_id('rule-kind').select_option('date_range')
    page.get_by_test_id('subject-from').fill('2019-06-10')
    page.get_by_test_id('subject-to').fill('2019-06-01')
    expect(add).to_be_disabled()
    page.get_by_test_id('subject-to').fill('2019-06-30')
    expect(add).to_be_enabled()
    expect(page.get_by_test_id('rule-preview-surfaces')).to_be_visible()
    assert data.previews[-1]['subject'] == {'from': '2019-06-10', 'to': '2019-06-30'}
    page.get_by_test_id('rule-note').fill('Holiday I do not want to see')
    add.click()
    expect(page.get_by_test_id('rule-row')).to_have_count(5)
    assert data.created[0]['note'] == 'Holiday I do not want to see'


def test_the_holiday_picker_lists_the_served_holidays_of_the_library_country(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url)
    page.get_by_test_id('exclusions-new').click()
    page.get_by_test_id('rule-kind').select_option('annual_date')
    page.get_by_role('radio', name='A holiday').click()
    page.get_by_test_id('subject-holiday').select_option('Christmas Day')
    page.get_by_test_id('rule-add').click()
    expect(page.get_by_text('Rule for Christmas Day added')).to_be_visible()
    assert data.created[0]['subject'] == {
        'month': None,
        'day': None,
        'span_days': 0,
        'holiday': 'Christmas Day',
    }


def test_a_date_of_every_year_is_sent_as_numbers(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url)
    page.get_by_test_id('exclusions-new').click()
    page.get_by_test_id('rule-kind').select_option('annual_date')
    page.get_by_test_id('subject-month').select_option('12')
    page.get_by_test_id('subject-day').fill('24')
    page.get_by_test_id('subject-span').fill('1')
    page.get_by_test_id('rule-add').click()
    expect(page.get_by_test_id('rule-row')).to_have_count(5)
    assert data.created[0]['subject'] == {'month': 12, 'day': 24, 'span_days': 1, 'holiday': None}


def test_without_a_holiday_country_the_picker_says_where_to_set_one(stub, page, app_url):
    serve_exclusions(stub, holiday_country=None)
    _open(page, app_url)
    page.get_by_test_id('exclusions-new').click()
    page.get_by_test_id('rule-kind').select_option('annual_date')
    page.get_by_role('radio', name='A holiday').click()
    expect(page.get_by_test_id('subject-holiday-empty')).to_contain_text(
        'no holiday country is set'
    )
    # The sidebar also has a Library settings link (lane L-CF1): read the picker's own.
    expect(
        page.get_by_test_id('subject-holiday-empty').get_by_role('link', name='library settings')
    ).to_have_attribute('href', f'{LIBRARY_URL}/settings')


def test_the_server_refusal_of_a_new_rule_is_shown_in_the_form(stub, page, app_url):
    serve_exclusions(stub)
    _open(page, app_url)
    page.get_by_test_id('exclusions-new').click()
    page.get_by_test_id('rule-kind').select_option('text')
    page.get_by_test_id('subject-text').fill('invoice')
    stub.on(
        'POST',
        r'/library/exclusions$',
        (422, {'detail': 'Text rules need at least 3 letters. Add more of the phrase.'}),
    )
    page.get_by_test_id('rule-add').click()
    expect(page.get_by_test_id('rule-failure')).to_have_text(
        'Text rules need at least 3 letters. Add more of the phrase.'
    )
    expect(page.get_by_role('dialog')).to_be_visible()


# --- a rule's page ----------------------------------------------------------------------------


def test_a_rule_page_shows_its_coverage_with_the_photos_still_waiting(stub, page, app_url):
    serve_exclusions(stub)
    _open(page, app_url, f'{EXCLUSIONS_URL}/rule-004', ready='coverage')
    expect(page.get_by_role('heading', level=1)).to_have_text('Freedom Day')
    expect(page.get_by_test_id('coverage-waiting')).to_contain_text(
        '4 photos are not processed yet'
    )
    expect(page.get_by_test_id('coverage-waiting')).to_contain_text('not finished')
    expect(page.get_by_test_id('rule-sweep')).to_have_count(0)


def test_a_person_rule_page_shows_the_audit_and_searches_again_on_request(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url, f'{EXCLUSIONS_URL}/rule-001', ready='coverage')
    expect(page.get_by_test_id('coverage-facts')).to_contain_text('412')
    expect(page.get_by_test_id('coverage-sweep')).to_contain_text('finished')
    expect(page.get_by_role('table', name='Earlier runs of this rule')).to_contain_text('Failed')
    expect(page.get_by_test_id('rule-review')).to_have_text('Review 3 photos')
    page.get_by_test_id('rule-sweep').click()
    expect(page.get_by_text('Search for more photos started')).to_be_visible()
    expect(page.get_by_test_id('followed-job')).to_have_text(
        'Search for more photos finished', timeout=ACTION_TIMEOUT_MS
    )
    assert data.sweeps == ['rule-001']


def test_changing_the_level_and_the_note_writes_only_what_changed(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url, f'{EXCLUSIONS_URL}/rule-001', ready='coverage')
    page.get_by_role('radio', name='Block').click()
    expect(page.get_by_text('Rule for Ana now says Block')).to_be_visible()
    assert _writes(stub)[-1][2] == {'level': 'block', 'expected_revision': 3}
    page.get_by_test_id('rule-note').fill('A new reminder')
    page.get_by_test_id('rule-note-save').click()
    expect(page.get_by_text('Note saved')).to_be_visible()
    assert _writes(stub)[-1][2] == {'note': 'A new reminder', 'expected_revision': 4}
    assert data.rule('rule-001')['revision'] == 5


def test_a_rule_changed_elsewhere_shows_the_served_sentence_and_rereads(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url, f'{EXCLUSIONS_URL}/rule-001', ready='coverage')
    data.rule('rule-001')['revision'] = 9
    page.get_by_role('radio', name='Show less').click()
    expect(page.get_by_text('The rule for Ana was changed since you opened it.')).to_be_visible()
    page.get_by_role('radio', name='Show less').click()
    expect(page.get_by_text('Rule for Ana now says Show less')).to_be_visible()


def test_removing_a_rule_says_how_many_photos_come_back_and_undo_restores_it(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url, f'{EXCLUSIONS_URL}/rule-002', ready='coverage')
    page.get_by_test_id('rule-remove').click()
    expect(page.get_by_text('Rule for bicycle removed, 340 photos back in view')).to_be_visible()
    expect(page).to_have_url(f'{app_url}{EXCLUSIONS_URL}')
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Undone')).to_be_visible()
    assert any(r['rule_id'] == 'rule-002' for r in data.rules)


def test_a_rule_that_is_gone_says_so_and_links_back(stub, page, app_url):
    serve_exclusions(stub)
    _open(page, app_url, f'{EXCLUSIONS_URL}/rule-099', ready='error-state')
    expect(page.get_by_text('This rule was not found. It may have been removed.')).to_be_visible()
    expect(page.get_by_role('link', name='Back to Exclusions')).to_be_visible()


# --- reset and the switch ---------------------------------------------------------------------


def test_remove_all_rules_shows_the_served_count_and_sends_it_back(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url)
    page.get_by_test_id('exclusions-reset').click()
    dialog = page.get_by_role('dialog', name='Remove all rules')
    expect(dialog.get_by_test_id('reset-count')).to_have_text('4 rules will be removed.')
    dialog.get_by_role('button', name='Remove 4 rules').click()
    expect(page.get_by_text('4 rules removed')).to_be_visible()
    assert data.resets[-1] == {'dry_run': False, 'confirm_count': 4}
    expect(page.get_by_text('No exclusion rules yet')).to_be_visible()


def test_the_no_visible_face_switch_is_the_library_setting(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url)
    switch = page.get_by_test_id('body-link-switch')
    expect(switch).not_to_be_checked()
    expect(page.get_by_test_id('body-link-section')).to_contain_text(
        "Photos where the person's face is not visible may still appear. Review candidates to catch more."
    )
    switch.check()
    expect(page.get_by_text('Looking for bodies as well as faces')).to_be_visible()
    assert _writes(stub)[-1] == ('PATCH', 'settings', {'body_link': True, 'expected_revision': 3})
    assert data.settings['body_link'] is True


def test_a_failed_settings_read_says_why_and_retries(stub, page, app_url):
    serve_exclusions(stub)
    stub.on('GET', r'/library/settings$', (500, {'detail': 'The settings could not be read.'}))
    _open(page, app_url)
    expect(page.get_by_test_id('body-link-error')).to_have_text('The settings could not be read.')
    expect(page.get_by_role('button', name='Try again')).to_be_visible()


# --- the viewer -------------------------------------------------------------------------------


def test_a_photo_covered_by_rules_carries_a_notice_and_a_section_in_its_panel(stub, page, app_url):
    serve_excluded_viewer(
        stub,
        [
            {'rule_id': 'rule-001', 'level': 'hide', 'reason_label': 'Ana'},
            {
                'rule_id': 'rule-003',
                'level': 'block',
                'reason_label': 'June 1, 2019 to June 30, 2019',
            },
        ],
    )
    _open(
        page, app_url, f'{LIBRARY_URL}/photo/{photo_id("2024-12", 2)}?info=1', ready='photo-viewer'
    )
    banner = page.get_by_test_id('excluded-banner')
    expect(banner).to_contain_text('Ana')
    expect(banner).to_contain_text('June 1, 2019 to June 30, 2019')
    expect(banner).not_to_contain_text('(hide)')
    expect(banner.get_by_role('link', name='See the rules')).to_have_attribute(
        'href', EXCLUSIONS_URL
    )
    section = page.get_by_test_id('info-exclusions')
    expect(section.get_by_role('link', name='Ana')).to_have_attribute(
        'href', f'{EXCLUSIONS_URL}/rule-001'
    )


def test_a_photo_no_rule_covers_has_no_notice(stub, page, app_url):
    serve_excluded_viewer(stub, [])
    _open(page, app_url, f'{LIBRARY_URL}/photo/{photo_id("2024-12", 2)}', ready='photo-viewer')
    expect(page.get_by_test_id('excluded-banner')).to_have_count(0)


# --- both widths ------------------------------------------------------------------------------

VIEWS = [
    ('list', EXCLUSIONS_URL, 'rule-row'),
    ('rule', f'{EXCLUSIONS_URL}/rule-001', 'coverage'),
]


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize(('path', 'ready'), [v[1:] for v in VIEWS], ids=[v[0] for v in VIEWS])
def test_exclusion_screens_have_no_axe_violations_and_no_sideways_scroll(
    stub, page, app_url, width, path, ready
):
    serve_exclusions(stub)
    _open(page, app_url, path, {'width': width, 'height': 900}, ready)
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'impact': v['impact'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


@pytest.mark.parametrize('width', [1440, 430])
def test_the_new_rule_form_fits_both_widths(stub, page, app_url, width):
    serve_exclusions(stub)
    _open(page, app_url, EXCLUSIONS_URL, {'width': width, 'height': 900})
    page.get_by_test_id('exclusions-new').click()
    page.get_by_test_id('rule-kind').select_option('annual_date')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)
    box = page.get_by_role('dialog').bounding_box()
    assert box is not None and box['x'] >= 0 and box['x'] + box['width'] <= width
