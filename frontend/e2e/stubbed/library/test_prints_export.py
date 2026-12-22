"""Prints and books: the export panel (what the profile makes, the soft and low photos, the stale
refusal, progress, the download link) and the three acts that start a document from a memory, an
album and a selection, on `prints_stub.py`. The list, the create dialog and the editor are in
`test_prints.py`."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from memories_stub import MEMORY_URL
from playwright.sync_api import expect
from prints_stub import PRINTS_URL, WORDS, L, model, serve_prints
from stub_data import LIBRARY_URL
from viewer_stub import serve_sends


DESKTOP = {'width': 1440, 'height': 900}
OUTPUT_URL = r'/library/prints/([^/]+)/output$'


def _output(status, progress=1.0, **over):
    fields = {
        'output_id': 'out-1',
        'status': status,
        'progress': progress,
        'media': 'pdf',
        'size_bytes': 12_400_000 if status == 'done' else None,
        'page_count': 24 if status == 'done' else None,
        'file_url': f'{L}/prints/print-1/output/file' if status == 'done' else None,
    }
    # `layout_revision` is L-PX's addition to the wire: the strict model builder does not know it
    # until the contract carries it, so it is added to the body after.
    stamp = {k: over.pop(k) for k in ('layout_revision',) if k in over}
    return {**model('PrintOutput', **{**fields, **over}), **stamp}


def _editor(page, app_url, print_id='print-1'):
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{PRINTS_URL}/{print_id}')
    expect(page.get_by_test_id('export-panel')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_panel_names_the_profile_and_lists_each_soft_photo_with_a_link(stub, page, app_url):
    data = serve_prints(stub)
    _editor(page, app_url)
    expect(page.get_by_test_id('export-profile')).to_be_visible()
    soft = page.get_by_test_id('export-soft')
    expect(soft).to_contain_text(WORDS['soft'])
    # The drawn cover is itself soft, so the first link would land on the page the editor opens on:
    # the last one proves the jump moves.
    pages = data.docs['print-1']['pages']
    soft_pages = [
        n for n, p in enumerate(pages, 1) if any(s['ppi_level'] == 'soft' for s in p['slots'])
    ]
    assert soft_pages[-1] > 1
    soft.get_by_test_id('export-jump').last.click()
    expect(page.get_by_test_id('editor-position')).to_have_text(
        f'Page {soft_pages[-1]} of {len(pages)}'
    )


def test_an_export_is_followed_to_a_download_link_with_size_and_pages(stub, page, app_url):
    serve_prints(stub)
    reads = iter([_output('running', 0.4), _output('done')])
    stub.on(
        'POST', r'/library/prints/([^/]+)/export$', (202, {'output_id': 'out-1', 'job_id': 'j1'})
    )
    stub.on('GET', OUTPUT_URL, lambda _r, _m: next(reads, _output('done')))
    _editor(page, app_url)
    page.get_by_test_id('export-start').click()
    status = page.get_by_test_id('export-status')
    expect(status).to_contain_text('12.4 MB', timeout=ACTION_TIMEOUT_MS)
    expect(status).to_contain_text('24 pages')
    expect(page.get_by_test_id('export-download')).to_have_attribute(
        'href', f'{L}/prints/print-1/output/file'
    )


def test_a_failed_export_shows_the_served_sentence(stub, page, app_url):
    serve_prints(stub)
    sentence = 'The print program stopped before the file was written.'
    failed = _output(
        'failed',
        warnings=[{'code': 'print_failed', 'sentence': sentence, 'page_id': None, 'slot_id': None}],
    )
    stub.on(
        'POST', r'/library/prints/([^/]+)/export$', (202, {'output_id': 'out-1', 'job_id': 'j1'})
    )
    stub.on('GET', OUTPUT_URL, failed)
    _editor(page, app_url)
    page.get_by_test_id('export-start').click()
    expect(page.get_by_test_id('export-status')).to_contain_text(
        sentence, timeout=ACTION_TIMEOUT_MS
    )


def test_an_output_from_an_earlier_layout_is_marked_and_has_no_link(stub, page, app_url):
    data = serve_prints(stub)
    doc = data.docs['print-1']
    data.docs['print-1'] = {**doc, 'output': _output('done', layout_revision=doc['revision'] - 1)}
    _editor(page, app_url)
    expect(page.get_by_test_id('export-stale')).to_be_visible()
    expect(page.get_by_test_id('export-download')).to_have_count(0)


def test_a_memory_starts_a_document_with_its_photos_chosen(stub, page, app_url):
    data = serve_prints(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{MEMORY_URL}/mem-1')
    page.get_by_test_id('memory-print').click()
    dialog = page.get_by_test_id('print-create-dialog')
    expect(dialog).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_test_id('print-start').click()
    expect(page.get_by_test_id('page-view').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.created[0]['source']['memory_id'] == 'mem-1'


def test_an_album_starts_a_document_with_its_photos_chosen(stub, page, app_url):
    data = serve_prints(stub)
    stub.on(
        'GET',
        r'/library/albums/alb-1$',
        model(
            'Album',
            album_id='alb-1',
            title='Garden',
            member_count=48,
            sort='taken_desc',  # the month timeline, whose photos `serve_prints` answers
        ),
    )
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/albums/alb-1')
    page.get_by_test_id('album-print').click()
    dialog = page.get_by_test_id('print-create-dialog')
    expect(dialog).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_test_id('print-start').click()
    expect(page.get_by_test_id('page-view').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.created[0]['source']['album_id'] == 'alb-1'


def test_a_selection_starts_a_document_from_the_more_menu(stub, page, app_url):
    serve_sends(stub)
    data = serve_prints(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('select-month').first.click()
    page.get_by_test_id('bulk-more').click()
    page.get_by_test_id('bulk-print').click()
    dialog = page.get_by_test_id('print-create-dialog')
    expect(dialog).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_test_id('print-start').click()
    expect(page.get_by_test_id('page-view').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.created[0]['source']['selection'] is not None
