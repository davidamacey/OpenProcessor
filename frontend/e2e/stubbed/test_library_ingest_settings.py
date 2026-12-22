"""A library's Ingest and Settings leave out what its routes refuse (`409 project_is_library`).

- Ingest has no Import dataset tab, no clustering hand-off and no cluster run in the Pipeline rail,
  and it never asks `/datasets`, `/clusters` or `/pipeline/auto_label`; `?tab=import` and the import
  job page land on the Ingest tabs
- Settings lists no Curation scores, and `/settings/scores` lands on the settings home

Set OP_E2E_SHOT_DIR=<dir> to save the Ingest page at 1440 and 430 px.
"""

from __future__ import annotations

import re

from fixtures.contract import fill
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from library.stub_data import LIBRARY_SLUG, serve_library
from playwright.sync_api import expect
from test_ingest import FIXTURES, _base_ingest_stubs, _ingested


HOME = f'/p/{LIBRARY_SLUG}'
REFUSED = re.compile(r'/(datasets|clusters|pipeline/auto_label)([/?]|$)')


def _asked(page) -> list[str]:
    asked: list[str] = []
    page.on('request', lambda request: asked.append(request.url))
    return asked


def _serve_ingest(stub) -> None:
    serve_library(stub)
    _base_ingest_stubs(stub)


def _refused(asked: list[str]) -> list[str]:
    return [u for u in asked if REFUSED.search(u)]


def test_a_library_ingest_has_no_import_tab_clustering_or_refused_call(stub, page, app_url):
    _serve_ingest(stub)
    asked = _asked(page)
    page.set_viewport_size({'width': 1440, 'height': 1000})
    page.goto(f'{app_url}{HOME}/ingest')
    page.get_by_test_id('ingest-pipeline-rail').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_load_state('networkidle')
    expect(page.locator('[data-tab="import"]')).to_have_count(0)
    expect(page.locator('[data-tab="upload"]')).to_be_visible()
    # The rail's Stages card names the served `clustering` stage (a library clusters faces, 90d064deb7);
    # what a library lacks is the cluster run with its Activate button.
    expect(
        page.get_by_test_id('ingest-pipeline-rail').get_by_test_id('cluster-run-panel')
    ).to_have_count(0)
    expect(page.get_by_text('Clustering', exact=False)).to_have_count(0)
    assert _refused(asked) == []
    shot(page, 'library-ingest', widths=(1440, 430))


def test_a_library_asking_for_the_import_tab_lands_on_upload(stub, page, app_url):
    _serve_ingest(stub)
    asked = _asked(page)
    page.goto(f'{app_url}{HOME}/ingest?tab=import')
    page.wait_for_url(re.compile(rf'{HOME}/ingest$'), timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('ingest-pipeline-rail').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert _refused(asked) == []


def test_a_library_asking_for_the_import_job_page_lands_on_ingest(stub, page, app_url):
    _serve_ingest(stub)
    asked = _asked(page)
    page.goto(f'{app_url}{HOME}/ingest/imports/imp_1')
    page.wait_for_url(re.compile(rf'{HOME}/ingest$'), timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('ingest-pipeline-rail').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert _refused(asked) == []


def test_a_library_upload_speaks_of_photos_and_ends_with_a_link_to_them(stub, page, app_url):
    _serve_ingest(stub)
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})
    stub.on('POST', r'/ingest/upload', _ingested)
    page.set_viewport_size({'width': 1440, 'height': 1000})
    page.goto(f'{app_url}{HOME}/ingest')
    page.locator('input[type=file]').first.set_input_files(
        [
            {
                'name': 'a.jpg',
                'mimeType': 'image/jpeg',
                'buffer': (FIXTURES / 'a.jpg').read_bytes(),
            },
            {'name': 'notes.txt', 'mimeType': 'text/plain', 'buffer': b'not a photo'},
        ]
    )
    expect(page.get_by_test_id('ingest-left-out')).to_contain_text('1 file left out (.txt)')
    page.get_by_role('button', name='Start', exact=True).click()
    see = page.get_by_test_id('ingest-see-photos')
    expect(see).to_have_attribute('href', f'{HOME}/library', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text('added 1')).to_be_visible()
    expect(page.get_by_text('crops indexed')).to_have_count(0)
    shot(page, 'library-upload-done', widths=(1440, 430), height=1400)


def _serve_settings(stub) -> None:
    serve_library(stub)
    stub.on('GET', r'/methods(\?|$)', {'strategies': [], 'flags': {}})
    stub.on('GET', r'/settings(\?|$)', (200, fill('CurationSettingsResponse')))


def test_a_library_settings_has_no_curation_scores(stub, page, app_url):
    _serve_settings(stub)
    page.set_viewport_size({'width': 1440, 'height': 1000})
    page.goto(f'{app_url}{HOME}/settings')
    expect(page.get_by_test_id('settings-content')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('link', name='Keyboard shortcuts')).to_be_visible()
    expect(page.get_by_role('link', name='Curation scores')).to_have_count(0)


def test_a_library_asking_for_the_scores_lands_on_the_settings_home(stub, page, app_url):
    _serve_settings(stub)
    asked = _asked(page)
    page.goto(f'{app_url}{HOME}/settings/scores')
    page.wait_for_url(re.compile(rf'{HOME}/settings$'), timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('settings-content')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert [u for u in asked if '/scores/' in u] == []
