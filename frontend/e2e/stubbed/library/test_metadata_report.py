"""The metadata report: cameras, headline counts, the sidecar export and the page's states, on
the wire model's example served by `stub_data.serve_report`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fixtures.contract import job
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, camera_row, metadata_report, serve_report


AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'
URL = f'{LIBRARY_URL}/metadata'
DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
NO_CONTENT = {'cameras': 0, 'undated': 0, 'unreadable': 0, 'with_location': 0, 'tracks': 0}
ERROR_SENTENCE = 'The metadata report is not available right now. Try again in a moment.'


def _open(page, app_url, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')


def _ready(page):
    page.get_by_test_id('report-stats').wait_for(timeout=ACTION_TIMEOUT_MS)


def test_the_page_shows_counts_and_one_row_per_camera(stub, page, app_url):
    serve_report(stub)
    _open(page, app_url)
    _ready(page)
    expect(page.get_by_role('heading', level=1)).to_have_text('Metadata')
    expect(page.get_by_test_id('report-stat-undated')).to_contain_text('12')
    expect(page.get_by_test_id('report-stat-unreadable')).to_contain_text('1')
    expect(page.get_by_test_id('report-stat-with-location')).to_contain_text('800')
    expect(page.get_by_test_id('report-stat-tracks')).to_contain_text('4')
    rows = page.get_by_role('table', name='Cameras in the library').locator('tbody tr')
    expect(rows).to_have_count(3)
    first = rows.first
    expect(first).to_contain_text('Fujifilm X-T3')
    expect(first.get_by_role('cell').first).to_have_attribute('title', 'Fujifilm X-T3')
    expect(first).not_to_contain_text('…')
    expect(first).to_contain_text('4821')
    expect(first).to_contain_text('1,200')
    expect(first).to_contain_text('Camera clock')
    expect(first).to_contain_text('1,190')
    expect(first).to_contain_text('+01:00')
    expect(first).to_contain_text('Not recorded')
    parser = page.get_by_test_id('report-parser')
    expect(parser).to_contain_text('Read with the metadata reader')
    expect(parser).not_to_contain_text('capture@2')
    parser.get_by_test_id('copy-id-open').click()
    expect(parser.get_by_test_id('copy-id-value')).to_have_text('capture@2')


def test_the_first_and_last_taken_tooltips_read_in_the_locale_not_as_iso(stub, page, app_url):
    serve_report(stub)
    _open(page, app_url)
    _ready(page)
    first_row = page.get_by_role('table', name='Cameras in the library').locator('tbody tr').first
    titles = first_row.locator(
        'td:nth-child(5) span[title], td:nth-child(6) span[title]'
    ).evaluate_all('(els) => els.map((e) => e.title)')
    assert len(titles) == 2
    for title in titles:
        assert 'T' not in title, title
    assert titles[0] == page.evaluate(
        """() => new Intl.DateTimeFormat(undefined, {
            dateStyle: 'medium', timeStyle: 'medium', timeZone: 'UTC',
        }).format(new Date('2016-05-01T09:00:00Z'))"""
    )


def test_a_camera_name_never_repeats_its_make(stub, page, app_url):
    serve_report(stub)
    _open(page, app_url)
    _ready(page)
    cell = page.get_by_role('cell', name='Canon EOS R5', exact=True)
    expect(cell).to_be_visible()


def test_the_cameras_sort_by_a_column(stub, page, app_url):
    serve_report(stub)
    _open(page, app_url)
    _ready(page)
    table = page.get_by_role('table', name='Cameras in the library')
    table.get_by_role('button', name='Photos').click()  # was descending; now ascending
    expect(table.locator('tbody tr').first).to_contain_text('Canon EOS R5')


def test_export_sidecars_queues_a_job_and_says_when_it_is_done(stub, page, app_url):
    serve_report(stub)
    posts = []

    def export(request, _match):
        posts.append(request.post_data_json)
        return (
            202,
            {
                'kind': 'library_sidecar_export',
                'kind_label': 'Sidecar export',
                'id': 'job-sc',
                'label': 'Sidecar export',
                'started_at': None,
            },
        )

    stub.on('POST', r'/library/sidecars/export$', export)
    stub.on('GET', r'/jobs/job-sc$', job('job-sc', 'completed', kind='library_sidecar_export'))
    _open(page, app_url)
    _ready(page)
    page.get_by_test_id('export-sidecars').click()
    expect(page.get_by_text('Sidecar files are ready.')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert posts == [{'selection': None, 'destination': 'mirror'}]
    expect(page.get_by_test_id('export-sidecars')).to_be_enabled()


def test_a_refused_export_shows_the_served_sentence(stub, page, app_url):
    serve_report(stub)
    stub.on(
        'POST',
        r'/library/sidecars/export$',
        (409, {'detail': 'Sidecar files are switched off for this library.'}),
    )
    _open(page, app_url)
    _ready(page)
    page.get_by_test_id('export-sidecars').click()
    expect(page.get_by_text('Sidecar files are switched off for this library.')).to_be_visible()
    expect(page.get_by_test_id('export-sidecars')).to_be_enabled()


def test_a_failed_export_job_shows_its_reason(stub, page, app_url):
    serve_report(stub)
    stub.on(
        'POST',
        r'/library/sidecars/export$',
        (
            202,
            {
                'kind': 'library_sidecar_export',
                'kind_label': 'Sidecar export',
                'id': 'job-bad',
                'label': 'Sidecar export',
                'started_at': None,
            },
        ),
    )
    stub.on(
        'GET',
        r'/jobs/job-bad$',
        job('job-bad', 'failed', error_message='The export folder is full.'),
    )
    _open(page, app_url)
    _ready(page)
    page.get_by_test_id('export-sidecars').click()
    expect(page.get_by_text('The export folder is full.')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_an_empty_library_says_why_and_disables_the_export(stub, page, app_url):
    serve_report(stub, metadata_report(**NO_CONTENT))
    _open(page, app_url)
    expect(page.get_by_test_id('empty-state')).to_contain_text('No metadata yet')
    button = page.get_by_test_id('export-sidecars')
    expect(button).to_be_disabled()
    expect(button).to_have_attribute('title', 'There are no photos to export yet')


def test_the_loading_state_is_a_skeleton_and_the_export_waits(stub, page, app_url):
    serve_report(stub)
    page.route('**/library/metadata/report', lambda route: None)
    _open(page, app_url)
    expect(page.get_by_test_id('report-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('export-sidecars')).to_be_disabled()


def test_a_failed_read_shows_the_served_sentence_and_retry_loads_it(stub, page, app_url):
    served = serve_report(stub)
    state = {'fail': True}

    def read(_request, _match):
        if state['fail']:
            return (500, {'detail': ERROR_SENTENCE})
        return served

    stub.on('GET', r'/library/metadata/report$', read)
    _open(page, app_url)
    expect(page.get_by_test_id('error-state-message')).to_have_text(ERROR_SENTENCE)
    state['fail'] = False
    page.get_by_role('button', name='Retry').click()
    _ready(page)
    expect(page.get_by_test_id('error-state')).to_have_count(0)


def test_many_cameras_show_a_page_at_a_time_and_the_next_when_the_end_is_near(stub, page, app_url):
    cameras = [camera_row(i, serial_suffix=f'{i:04d}') for i in range(60)]
    serve_report(stub, metadata_report(cameras=0) | {'cameras': cameras})
    # A low window, so the end of 25 rows is more than a screen below the fold (c-nomore, 716cfb196:
    # nothing to press, the next page is read when the foot comes within a screen).
    _open(page, app_url, {'width': 1440, 'height': 500})
    _ready(page)
    rows = page.get_by_role('table', name='Cameras in the library').locator('tbody tr')
    expect(rows).to_have_count(25)
    expect(page.get_by_text('Showing 25 of 60 cameras')).to_be_visible()
    expect(page.get_by_role('button', name='Show more cameras')).to_have_count(0)
    foot = page.get_by_test_id('cameras-more')
    foot.scroll_into_view_if_needed()
    expect(rows).to_have_count(50)
    foot.scroll_into_view_if_needed()
    expect(rows).to_have_count(60)
    expect(foot).to_have_count(0)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')


def test_at_430_the_page_does_not_scroll_sideways_and_the_export_is_reachable(stub, page, app_url):
    serve_report(stub)
    _open(page, app_url, NARROW)
    _ready(page)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    box = page.get_by_test_id('export-sidecars').bounding_box()
    assert box is not None
    assert box['height'] >= 44, box
    assert box['x'] >= 0 and box['x'] + box['width'] <= 430, box


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize('kind', ['full', 'empty'])
def test_the_report_has_no_axe_violations(stub, page, app_url, width, kind):
    if kind == 'full':
        serve_report(stub)
        ready = '[data-testid=report-stats]'
    else:
        serve_report(stub, metadata_report(**NO_CONTENT))
        ready = '[data-testid=empty-state]'
    _open(page, app_url, {'width': width, 'height': 900})
    expect(page.locator(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'impact': v['impact'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)


@pytest.mark.parametrize('viewport', [{'width': 360, 'height': 900}, {'width': 768, 'height': 900}])
def test_the_camera_table_stacks_on_a_phone_and_a_tablet(stub, page, app_url, viewport):
    serve_report(stub)
    _open(page, app_url, viewport)
    _ready(page)
    table = page.get_by_role('table', name='Cameras in the library')
    assert table.evaluate('el => getComputedStyle(el).display') == 'block'
    cell = table.locator('tbody tr').first.locator('td').nth(6)
    assert cell.get_attribute('data-label') == 'Where the time came from (photos)'
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
