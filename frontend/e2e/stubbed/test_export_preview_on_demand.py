"""/export asks the server for the export counts on a press, never on load.

`POST /export/yolo/preview` carries the item filter in its body, so it is a POST although it
writes nothing. The live read-only tier fails any page that POSTs on load, and a page that
writes (or looks like it does) on load is wrong for the same reason: opening /export must send
reads only. Once the counts were asked for, they follow the options.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled
from playwright.sync_api import expect


PREVIEW = {
    'image_count': 7,
    'object_count': 12,
    'images_dropped_not_fully_labeled': 0,
    'images_with_unlabeled_items': 0,
    'unlabeled_items_on_exported_images': 0,
    'warning': None,
}


def _serve_export_page(stub):
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/stats/classes(\?|$)', {'classes': [], 'thresholds': {}})
    stub.on(
        'GET',
        r'/stats/dataset(\?|$)',
        {'total_crops': 200, 'validated': 34, 'test_holdout': 5, 'by_source': []},
    )
    stub.on(
        'GET',
        r'/test_holdout/stats(\?|$)',
        {'total': 0, 'by_class': [], 'min_test_per_class': 5},
    )
    stub.on('GET', r'/export/status(\?|$)', {'status': 'idle', 'last_run': None})
    stub.on('GET', r'/export/datasets(\?|$)', {'datasets': []})
    stub.on('POST', r'/export/yolo/preview(\?|$)', PREVIEW)


def _is_preview(request):
    return request.method == 'POST' and request.url.endswith('/export/yolo/preview')


def _previews(stub):
    return [c for c in stub.calls if c[1].endswith('/export/yolo/preview')]


def test_export_page_sends_no_preview_post_until_the_counts_are_asked_for(stub, page, app_url):
    _serve_export_page(stub)
    with expect_handled(page, lambda r: '/export/datasets' in r.url):
        page.goto(f'{app_url}/p/default/export')
    button = page.get_by_test_id('export-show-counts')
    expect(button).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # An absence has no event to wait for: observe for longer than the 400 ms debounce the
    # on-load read used.
    page.wait_for_timeout(1500)
    assert _previews(stub) == [], 'opening /export must not POST'
    expect(page.get_by_test_id('export-preview')).to_have_count(0)

    with expect_handled(page, _is_preview):
        button.click()
    expect(page.get_by_test_id('export-preview')).to_contain_text('12', timeout=ACTION_TIMEOUT_MS)
    assert len(_previews(stub)) == 1


def test_counts_follow_an_option_once_they_were_asked_for(stub, page, app_url):
    _serve_export_page(stub)
    page.goto(f'{app_url}/p/default/export')
    with expect_handled(page, _is_preview):
        page.get_by_test_id('export-show-counts').click()
    expect(page.get_by_test_id('export-preview')).to_be_visible(timeout=ACTION_TIMEOUT_MS)

    with expect_handled(page, _is_preview):
        page.get_by_test_id('export-collapse-near-dup').check()
    assert len(_previews(stub)) == 2
