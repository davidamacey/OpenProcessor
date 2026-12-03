"""The audit tooling's own tests, on small fixture pages built for the purpose.

No app, no stub: each page is set as HTML, so a failure here is the tool's, not the product's.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import pytest
from audit_support import CLEAN, ICON, failures_of, media_matches, run_outside_the_event_loop
from playwright.sync_api import sync_playwright


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')
press_controls = importlib.import_module('press_controls')
collect_words = importlib.import_module('collect_words')
states = importlib.import_module('states')


def test_a_button_with_no_name_is_reported(page):
    found = failures_of(page, '<button style="width:40px;height:32px"></button>')
    assert any('no accessible name' in f for f in found)


def test_an_icon_only_button_without_a_tooltip_is_reported(page):
    found = failures_of(
        page, f'<button aria-label="Delete" style="width:32px;height:32px">{ICON}</button>'
    )
    assert [f for f in found if 'icon-only without a tooltip' in f]
    assert not [f for f in found if 'no accessible name' in f]


def test_a_16_px_target_is_reported(page):
    found = failures_of(page, '<button style="width:16px;height:16px">x</button>')
    assert any('under 24' in f for f in found)


def test_text_wider_than_its_box_is_reported(page):
    html = (
        '<div style="width:60px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis">'
        'A label far longer than its box</div>'
    )
    assert any('wider than its box' in f for f in failures_of(page, html))


ELLIPSIS_BOX = 'width:60px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis'


def test_text_cut_with_an_ellipsis_and_a_tooltip_with_the_whole_text_is_not_reported(page):
    # UX rule 6.2: cut text carries an ellipsis and a tooltip; that is the rule met, not broken.
    html = (
        f'<a href="/x" title="A label far longer than its box" style="display:block;{ELLIPSIS_BOX}">'
        'A label far longer than its box</a>'
        f'<div title="Another label far longer than its box" style="{ELLIPSIS_BOX}">'
        '<span>Another label far longer than its box</span></div>'
    )
    assert not any('wider than its box' in f or 'clipped' in f for f in failures_of(page, html))


def test_text_cut_with_an_ellipsis_and_a_tooltip_about_something_else_is_reported(page):
    html = f'<div title="Open" style="{ELLIPSIS_BOX}">A label far longer than its box</div>'
    assert any('wider than its box' in f for f in failures_of(page, html))


def test_text_cut_hard_without_an_ellipsis_is_reported_even_with_a_tooltip(page):
    html = (
        '<div title="A label far longer than its box" '
        'style="width:60px;overflow:hidden;white-space:nowrap">A label far longer than its box</div>'
    )
    assert any('wider than its box' in f for f in failures_of(page, html))


def test_a_field_whose_value_is_longer_than_its_box_is_not_clipped_text(page):
    # A field scrolls its value; reading all of it is what focusing the field is for.
    html = (
        '<input aria-label="Description" value="A description far longer than its box" '
        'style="width:60px;height:32px;text-overflow:ellipsis">'
    )
    assert not any('clipped' in f for f in failures_of(page, html))


def test_a_drawing_surface_that_clips_its_picture_is_not_clipped_text(page):
    html = (
        '<div role="application" aria-label="Canvas" tabindex="0" '
        'style="width:100px;height:60px;overflow:hidden"><div style="width:400px;height:40px">'
        'picture</div></div>'
    )
    assert not any('clipped' in f for f in failures_of(page, html))


def test_a_target_the_size_of_a_drawn_box_is_not_reported_but_an_ordinary_one_is(page):
    drawn = (
        '<button data-target-size="drawn" aria-label="box" style="width:10px;height:12px"></button>'
    )
    assert not any('under 24' in f for f in failures_of(page, drawn))
    assert any(
        'under 24' in f for f in failures_of(page, drawn.replace('data-target-size="drawn"', ''))
    )


def test_a_page_wider_than_its_screen_is_reported_at_every_width(page):
    wide = '<div style="width:3000px;height:20px;background:#ccc">wide</div>'
    for width in (360, 430, 768, 1024, 1440, 2560):
        assert any('scrolls sideways' in f for f in failures_of(page, wide, width)), width
    fits = '<div style="width:300px;height:20px;background:#ccc">fits</div>'
    for width in (360, 2560):
        assert not any('scrolls sideways' in f for f in failures_of(page, fits, width)), width


SR_ONLY = (
    'position:absolute;width:1px;height:1px;margin:-1px;padding:0;overflow:hidden;'
    'clip:rect(0,0,0,0);white-space:nowrap'
)


def test_visually_hidden_text_is_not_reported_as_clipped(page):
    # `sr-only` text is meant for a screen reader: wider than its one-pixel box, and not a finding.
    html = f'<h1 style="{SR_ONLY}">A heading only a screen reader hears</h1><p>Visible</p>'
    assert not any('wider than its box' in f for f in failures_of(page, html))


def test_a_visibly_clipped_label_next_to_hidden_text_is_still_reported(page):
    html = (
        f'<span style="{SR_ONLY}">Hidden</span>'
        '<div style="width:60px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis">'
        'A label far longer than its box</div>'
    )
    found = [f for f in failures_of(page, html) if 'wider than its box' in f]
    assert len(found) == 1
    assert 'A label far' in found[0]


def test_a_full_width_scroller_is_not_a_page_that_scrolls_sideways(page):
    # The page itself fits 430 px; the table scrolls inside its own box. That is listed in the
    # inventory for the vision audit, but it is not the page scrolling.
    html = (
        '<div style="overflow-x:auto;width:100%"><div style="width:900px;height:20px">table</div>'
        '</div>'
    )
    assert not any('scrolls sideways' in f for f in failures_of(page, html, 430))
    assert collect_controls.inspect_page(page)['wide_containers']


def test_a_checkbox_inside_a_wide_label_has_the_labels_target(page):
    # Pressing the words toggles the box, so the target is the label, not the 13 px square.
    labelled = (
        '<label style="display:flex;width:200px;height:32px"><input type="checkbox"> Show</label>'
    )
    assert not any('under 24' in f for f in failures_of(page, labelled))
    bare = '<input type="checkbox" aria-label="Show" style="width:13px;height:13px">'
    assert any('under 24' in f for f in failures_of(page, bare))


def test_a_clean_page_reports_nothing(page):
    assert failures_of(page, CLEAN) == []
    assert failures_of(page, CLEAN, 430) == []


def test_the_inventory_lists_what_a_person_sees_and_hears(page):
    page.set_content(CLEAN)
    by_role = {(c['role'], c['name']): c for c in collect_controls.inspect_page(page)['controls']}
    delete = by_role[('button', 'Delete')]
    assert delete['icon_only'] is True
    assert delete['tooltip'] == 'Delete'
    assert (delete['width'], delete['height']) == (32, 32)
    assert by_role[('textbox', 'Name')]['label'] == 'Name'


def test_every_route_of_the_app_has_a_view_or_is_reported():
    routes = states.app_routes()
    assert '/p/[project]/classes' in routes
    uncovered = states.uncovered_routes(states.all_views())
    assert '/p/[project]/classes' not in uncovered
    fake = [states.View('fake', '/p/default/ghost', ())]
    assert '/p/[project]/classes' in states.uncovered_routes(fake)


def test_no_route_of_the_app_is_left_without_a_view():
    assert states.uncovered_routes(states.all_views()) == []


PRESS_PAGE = """
<main>
  <button id="works" style="width:90px;height:32px"
    onclick="document.getElementById('out').textContent='done'">Works</button>
  <button id="dead" style="width:90px;height:32px">Does nothing</button>
  <button id="open-good" style="width:90px;height:32px" onclick="openDialog('good')">Good dialog</button>
  <button id="open-stuck" style="width:90px;height:32px" onclick="openDialog('stuck')">Stuck dialog</button>
  <p id="out"></p>
  <div id="dlg" role="dialog" hidden style="padding:8px">
    <button id="inside" style="width:60px;height:32px">Inside</button>
  </div>
</main>
<script>
  let opener = null, kind = '';
  function openDialog(k) {
    kind = k; opener = document.activeElement;
    document.getElementById('dlg').hidden = false;
    document.getElementById('inside').focus();
  }
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || kind !== 'good') return;
    document.getElementById('dlg').hidden = true;
    opener.focus();
  });
</script>
"""


def press_records(page) -> dict[str, dict]:
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(PRESS_PAGE)
    log = collect_controls.PageLog(page)
    records = press_controls.press_all(page, log)
    return {r['name']: r for r in records}


def test_a_view_state_whose_time_budget_ran_out_names_the_controls_not_pressed(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(PRESS_PAGE)
    log = collect_controls.PageLog(page)
    records = press_controls.press_all(page, log, budget_s=0)
    assert records
    assert all(r['skipped'] == press_controls.BUDGET_SKIPPED for r in records)
    (finding,) = press_controls.budget_failures(records, 0)
    assert f'{len(records)} of {len(records)} controls were not pressed' in finding
    # A skipped record is not judged as a press that did nothing.
    assert all(press_controls.press_failures(r) == [] for r in records)


def test_a_slow_view_state_stops_pressing_when_its_budget_is_used_up(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(PRESS_PAGE)
    log = collect_controls.PageLog(page)
    ticks = iter([0.0, 0.0, 0.0, 100.0] + [100.0] * 50)
    records = press_controls.press_all(page, log, budget_s=10, clock=lambda: next(ticks))
    pressed = [r for r in records if r['skipped'] != press_controls.BUDGET_SKIPPED]
    assert 1 <= len(pressed) < len(records)
    assert press_controls.budget_failures(records, 10)


def test_a_view_state_inside_its_budget_reports_nothing_about_it(page):
    records = list(press_records(page).values())
    assert press_controls.budget_failures(records, press_controls.STATE_BUDGET_S) == []


def test_each_finished_view_state_writes_a_progress_line():
    line = collect_controls.progress_line(
        {'view': 'train', 'state': 'full', 'width': 430, 'failures': ['a', 'b']}, 12.4
    )
    assert line == 'train/full at 430 px: 2 failures, 12 s\n'


def test_a_button_that_does_nothing_is_reported(page):
    records = press_records(page)
    assert press_controls.press_failures(records['Works']) == []
    assert any('does nothing' in f for f in press_controls.press_failures(records['Does nothing']))


def test_a_dialog_that_closes_on_escape_and_returns_focus_is_clean(page):
    assert press_controls.press_failures(press_records(page)['Good dialog']) == []


def test_a_dialog_that_ignores_escape_is_reported(page):
    found = press_controls.press_failures(press_records(page)['Stuck dialog'])
    assert any('does not close on Escape' in f for f in found)


def test_a_console_error_after_a_press_is_reported(page):
    page.set_content(
        '<button style="width:90px;height:32px" onclick="console.error(\'boom\')">Breaks</button>'
    )
    log = collect_controls.PageLog(page)
    (record,) = press_controls.press_all(page, log)
    assert any('boom' in f for f in press_controls.press_failures(record))


def test_a_request_the_stub_does_not_serve_is_a_stub_gap_not_a_failure(page):
    # The harness stub answers a request nobody registered with 501. That is a hole in the audit's
    # stubs, listed on its own so it is fixed there, and not a finding about the product.
    pages = {'/a': '<main><p>x</p></main>'}
    serve_site(page, pages)
    page.route(
        f'{SITE}/curation/**',
        lambda route: route.fulfill(
            status=501 if 'unserved' in route.request.url else 404, body='{}'
        ),
    )
    page.goto(f'{SITE}/a')
    log = collect_controls.PageLog(page)
    page.evaluate("Promise.all([fetch('/curation/unserved'), fetch('/curation/missing')])")
    page.wait_for_timeout(200)
    assert [f for f in log.failures() if '/curation/unserved' in f] == []
    assert any('/curation/missing 404' in f for f in log.failures())
    assert any('/curation/unserved' in g for g in log.stub_gaps)


def test_a_request_the_stub_could_not_answer_is_a_stub_gap_too(page):
    class RaisingStub:
        handler_errors = [f'GET {SITE}/curation/broken: ValueError()']

    serve_site(page, {'/a': '<main><p>x</p></main>'})
    page.route(f'{SITE}/curation/**', lambda route: route.fulfill(status=500, body='{}'))
    page.goto(f'{SITE}/a')
    log = collect_controls.PageLog(page)
    log.stub = RaisingStub()
    page.evaluate("Promise.all([fetch('/curation/broken'), fetch('/curation/down')])")
    page.wait_for_timeout(200)
    assert any('/curation/broken' in g for g in log.stub_gaps)
    assert [f for f in log.failures() if '/curation/down 500' in f]
    assert not [f for f in log.failures() if '/curation/broken' in f]
    assert not [f for f in log.failures() if f.startswith('console: Failed to load')]


def test_a_request_the_page_cancels_itself_is_not_a_failure(page):
    # A map drops the tiles of the zoom level it just left; that is the page working.
    serve_site(page, {'/a': '<main><p>x</p></main>'})
    page.route(f'{SITE}/slow', lambda route: page.wait_for_timeout(500) or route.abort())
    page.goto(f'{SITE}/a')
    log = collect_controls.PageLog(page)
    page.evaluate(
        "() => { const c = new AbortController(); fetch('/slow', {signal: c.signal}).catch(() => 0);"
        ' setTimeout(() => c.abort(), 100); }'
    )
    page.wait_for_timeout(900)
    assert log.failures() == []


SITE = 'http://fixture.test'
NAV_BUTTON = 'style="display:inline-block;width:90px;height:32px"'


def serve_site(page, pages: dict[str, str]) -> None:
    """Answers `http://fixture.test/<path>` from `pages`; any other path is a 404."""

    def handle(route):
        path = route.request.url.removeprefix(SITE).split('?')[0]
        if path in pages:
            route.fulfill(status=200, content_type='text/html', body=pages[path])
        else:
            route.fulfill(status=404, content_type='application/json', body='{}')

    page.route(f'{SITE}/**', handle)


def press_site(page, pages: dict[str, str]) -> list[dict]:
    serve_site(page, pages)
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.goto(f'{SITE}/a')
    return press_controls.press_all(page, collect_controls.PageLog(page))


def test_a_link_that_opens_a_screen_is_judged_by_that_screen_loading(page):
    # The next screen makes a request this page's stub never served; that is the next screen's own
    # audit, not a failure of the link.
    pages = {
        '/a': f'<main><a href="/b" {NAV_BUTTON}>Next screen</a></main>',
        '/b': '<main><h1>Next</h1></main><script>fetch("/missing")</script>',
    }
    (record,) = press_site(page, pages)
    assert record['destination_loaded'] is True
    assert any('/missing' in f for f in record['new_log_failures'])
    assert press_controls.press_failures(record) == []


def test_a_control_that_leaves_the_page_during_a_press_is_a_change_not_a_timeout(page):
    # A client-side router moves the address first and replaces the page a moment later, so the
    # control can vanish between two reads of it. Reading it again must not wait for it.
    page.set_content('<main><button data-audit-id="0">Go</button></main>')
    gone = page.locator('[data-audit-id="7"]')
    started = time.monotonic()
    assert press_controls.own_state(gone) is None
    assert time.monotonic() - started < 3
    here = press_controls.own_state(page.locator('[data-audit-id="0"]'))
    assert here is not None
    assert press_controls.focus_is_back(gone) is False


def test_focus_that_returns_after_the_next_render_counts_as_returned(page):
    # A grid or map re-renders after its dialog closes and only then puts focus back on the
    # opener; reading focus at once would call that a failure.
    page.set_content(
        '<main><button data-audit-id="0" id="opener">Open</button><input id="other"></main>'
        '<script>document.getElementById("other").focus();'
        'setTimeout(() => document.getElementById("opener").focus(), 300);</script>'
    )
    opener = page.locator('[data-audit-id="0"]')
    assert press_controls.focus_is_back(opener, wait_ms=press_controls.ESCAPE_WAIT_MS) is True
    page.locator('#other').focus()
    assert press_controls.focus_is_back(opener) is False


def test_focus_on_the_re_rendered_twin_of_the_opener_counts_as_returned(page):
    # A screen that is left and returned to draws its controls again: the opener is a new element
    # without the audit's tag. Focus on the twin (same kind of control, same photo) is focus back.
    page.set_content(
        '<main><a href="/p/1" data-audit-id="0" data-testid="photo-along" data-image-id="p1">A</a>'
        '<input id="other"></main>'
        '<script>const old = document.querySelector("a"); old.remove();'
        'const twin = document.createElement("a"); twin.href = "/p/1";'
        'twin.dataset.testid = "photo-along"; twin.dataset.imageId = "p1"; twin.textContent = "A";'
        'document.querySelector("main").prepend(twin);'
        'setTimeout(() => twin.focus(), 200);</script>'
    )
    opener = page.locator('[data-audit-id="0"]')
    signature = {'tag': 'A', 'testid': 'photo-along', 'imageId': 'p1', 'href': '/p/1'}
    assert press_controls.focus_is_back(opener, wait_ms=500) is False
    assert press_controls.focus_is_back(opener, wait_ms=500, twin=signature) is True
    page.locator('#other').focus()
    assert press_controls.focus_is_back(opener, wait_ms=100, twin=signature) is False


SLOW_ROUTER = {
    '/a': f"""<main>
      <a href="/b" {NAV_BUTTON} onclick="event.preventDefault();
        setTimeout(() => {{ history.pushState({{}}, '', '/b');
          document.body.innerHTML = '<main><h1>Next</h1></main>'; }}, 400)">Go</a>
      <button {NAV_BUTTON} onclick="document.title = 'other'">Other</button></main>""",
}


def test_a_link_that_moves_the_address_late_is_followed_and_the_rest_are_still_pressed(page):
    # Without waiting for the address, the page is replaced under the next presses and every one of
    # them is skipped as "gone from the page".
    serve_site(page, SLOW_ROUTER)
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.goto(f'{SITE}/a')
    log = collect_controls.PageLog(page)

    def reopen():
        page.goto(f'{SITE}/a')
        return page, log

    records = {r['name']: r for r in press_controls.press_all(page, log, reopen)}
    assert records['Go']['left_screen'] is True
    assert records['Go']['destination_loaded'] is True
    # A slow view is told apart by where its time went: the press or the page opened again.
    assert 0 < records['Go']['reopen_ms'] <= records['Go']['elapsed_ms']
    assert records['Other']['skipped'] == ''
    assert records['Other']['changed'] is True


def test_a_button_that_opens_the_file_chooser_did_something(page):
    pages = {
        '/a': f"""<main><input id="f" type="file" hidden>
          <button {NAV_BUTTON} onclick="document.getElementById('f').click()">Choose files</button>
          </main>"""
    }
    records = press_site(page, pages)
    (record,) = [r for r in records if r['name'] == 'Choose files']
    assert record['changed'] is True
    assert press_controls.press_failures(record) == []


def test_a_download_link_that_starts_a_download_did_something(page):
    # The page does not change and the app makes no request: the browser saves a file.
    pages = {
        '/a': (
            f'<main><a href="/report.csv" download="report.csv" {NAV_BUTTON}>Download report</a></main>'
        ),
        '/report.csv': 'a,b\n1,2\n',
    }
    (record,) = press_site(page, pages)
    assert record['download'] == 'report.csv'
    assert record['changed'] is True
    assert press_controls.press_failures(record) == []


def test_a_link_that_downloads_nothing_and_changes_nothing_is_still_reported(page):
    pages = {'/a': f'<main><a href="#" onclick="return false" {NAV_BUTTON}>Dead</a></main>'}
    (record,) = press_site(page, pages)
    assert record['download'] == ''
    assert any('does nothing visible' in f for f in press_controls.press_failures(record))


COUNT_HIT_TESTS_JS = """
() => {
  window.__hitTests = 0;
  const from = document.elementFromPoint.bind(document);
  document.elementFromPoint = (x, y) => { window.__hitTests += 1; return from(x, y); };
}
"""
STRETCHED = """
<style>.stretch { position: relative } .stretch::after { content: ''; position: absolute; inset: -8px }</style>
<main>
  <button class="stretch" aria-label="Edit" style="width:32px;height:32px"></button>
  <a class="stretch" href="/x" style="display:inline-block;width:60px;height:24px" role="button"
     aria-pressed="true">Go</a>
  <button disabled style="width:32px;height:32px">Off</button>
</main>
"""


def test_the_lean_inspection_for_pressing_skips_the_pixel_scan_of_stretched_targets(page):
    # The scan hit-tests every pixel around a control with a ::before or ::after laid over it; for
    # a page with many such controls, read again after each screen a press leaves, it took seconds.
    page.set_content(STRETCHED)
    page.evaluate(COUNT_HIT_TESTS_JS)
    lean = collect_controls.inspect_page(page, lean=True)
    assert page.evaluate('window.__hitTests') == 0
    assert set(lean) == {'controls'}
    by_name = {c['name']: c for c in lean['controls']}
    assert set(by_name['Edit']) == {
        'audit_id',
        'element',
        'role',
        'name',
        'scroll_region',
        'pressed',
        'enabled',
    }
    assert by_name['Go']['pressed'] is True
    assert by_name['Off']['enabled'] is False
    collect_controls.inspect_page(page, focus_reveal=False)
    assert page.evaluate('window.__hitTests') > 0


def test_the_lean_inspection_tags_the_same_controls_as_the_full_one(page):
    page.set_content(STRETCHED)
    full = collect_controls.inspect_page(page, focus_reveal=False)['controls']
    lean = collect_controls.inspect_page(page, lean=True)['controls']
    key = ('audit_id', 'element', 'role', 'name', 'enabled', 'pressed', 'scroll_region')
    assert [{k: c[k] for k in key} for c in lean] == [{k: c[k] for k in key} for c in full]


def test_the_audit_context_lets_a_copy_button_reach_the_clipboard(fixture_site):
    def copy() -> str:
        with sync_playwright() as pw:
            own = pw.chromium.launch()
            context = collect_controls.audit_context(own, 1440)
            page = context.new_page()
            page.goto(fixture_site)
            page.evaluate("navigator.clipboard.writeText('copied')")
            text = page.evaluate('navigator.clipboard.readText()')
            own.close()
            return text

    assert run_outside_the_event_loop(copy) == 'copied'


def test_a_link_whose_screen_shows_nothing_is_reported(page):
    pages = {'/a': f'<main><a href="/b" {NAV_BUTTON}>Next screen</a></main>', '/b': ''}
    (record,) = press_site(page, pages)
    assert any('destination shows nothing' in f for f in press_controls.press_failures(record))


def test_a_failed_request_after_a_press_that_stays_on_the_screen_is_reported(page):
    pages = {'/a': f'<main><button {NAV_BUTTON} onclick="fetch(\'/missing\')">Load</button></main>'}
    (record,) = press_site(page, pages)
    assert any('/missing' in f for f in press_controls.press_failures(record))


class _FailedRequest:
    method = 'GET'
    url = 'http://app/_app/immutable/chunks/x.js'

    def __init__(self, failure):
        self.failure = failure


@pytest.mark.parametrize(
    ('failure', 'counted'),
    [
        ('net::ERR_ABORTED', False),
        ('net::ERR_ABORTED; maybe frame was detached?', False),
        ('net::ERR_CONNECTION_REFUSED', True),
        ('net::ERR_FAILED', True),
        (None, True),
    ],
)
def test_a_load_the_page_abandoned_is_not_a_failed_request(failure, counted):
    class FakePage:
        def on(self, name, handler):
            if name == 'requestfailed':
                self.handler = handler

    fake = FakePage()
    log = collect_controls.PageLog(fake)
    fake.handler(_FailedRequest(failure))
    assert bool(log.failed_requests) is counted


def test_failed_requests_of_a_state_that_expects_them_are_not_reported(page):
    pages = {'/a': f'<main><button {NAV_BUTTON} onclick="fetch(\'/missing\')">Load</button></main>'}
    (record,) = press_site(page, pages)
    assert press_controls.press_failures(record, expects_failures=True) == []


class _Response:
    def __init__(self, status, method='POST', url='http://app/curation/x/freeze'):
        self.status = status
        self.url = url
        self.request = type('Request', (), {'method': method})()


def _log_answered(refusals, *statuses):
    class FakePage:
        def on(self, name, handler):
            if name == 'response':
                self.handler = handler

    fake = FakePage()
    log = collect_controls.PageLog(fake, refusals=refusals)
    for status in statuses:
        fake.handler(_Response(status))
    return log


def test_a_refusal_the_view_declares_is_not_a_failed_request():
    assert _log_answered((409,), 409).failures() == []


def test_any_other_status_is_still_a_failed_request_in_a_view_that_declares_a_refusal():
    (found,) = _log_answered((409,), 409, 500).failures()
    assert found.endswith(' 500')
    (found,) = _log_answered((409,), 404).failures()
    assert found.endswith(' 404')


def test_a_view_with_no_declared_refusal_fails_on_a_409():
    assert _log_answered((), 409).failures()


def test_the_stale_freeze_view_declares_its_served_409_and_no_other_view_declares_one_blanket():
    by_id = {v.id: v for v in states.all_views()}
    assert by_id['export-freeze-stale'].state('full').refusals == (409,)
    assert by_id['export-freeze-stale'].state('full').quiet is False
    assert not by_id['export-freeze-dialog'].state('full').refusals


def test_the_states_that_show_a_failure_on_purpose_are_quiet():
    def serve(_stub):
        return None

    assert states.State('failed', serve).quiet
    assert states.State('loading', serve).quiet
    assert not states.State('full', serve).quiet
    assert states.State('full', serve, expects_failures=True).quiet
    by_id = {v.id: v for v in states.all_views()}
    assert by_id['review-source-missing'].state('full').quiet
    assert not by_id['workspace-review'].state('full').quiet


COVERED_PAGE = """
<main>
  <button id="under" style="position:absolute;left:10px;top:10px;width:90px;height:32px"
    onclick="document.title='pressed'">Under the dialog</button>
  <div role="dialog" style="position:fixed;inset:0;background:#0003;z-index:5">
    <button id="inside" style="position:absolute;left:400px;top:300px;width:90px;height:32px"
      onclick="document.title='inside'">Inside</button>
  </div>
</main>
"""


def test_a_control_behind_an_open_dialog_is_skipped_not_failed(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(COVERED_PAGE)
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    assert 'covered' in records['Under the dialog']['skipped']
    assert press_controls.press_failures(records['Under the dialog']) == []
    assert records['Inside']['skipped'] == ''
    assert page.title() == 'inside'


LOADING_COVER_PAGE = """
<main>
  <button id="link" style="position:absolute;left:10px;top:10px;width:90px;height:32px"
    onclick="document.title='pressed'">Today link</button>
  <div id="strip" data-testid="today-strip-loading"
    style="position:absolute;left:0;top:0;width:200px;height:60px;background:#ccc">Loading</div>
</main>
<script>setTimeout(() => document.getElementById('strip').remove(), 300);</script>
"""


def test_a_control_under_a_loading_strip_is_pressed_once_the_strip_is_gone(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(LOADING_COVER_PAGE)
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    assert records['Today link']['skipped'] == ''
    assert page.title() == 'pressed'


def test_a_skipped_cover_names_the_element_that_covers(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(COVERED_PAGE)
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    assert 'covered by another element (div:' in records['Under the dialog']['skipped']


NESTED_PAGE = """
<main>
  <div role="dialog" aria-label="Viewer" style="padding:8px">
    <button id="open" style="width:110px;height:32px" onclick="openInner()">Open inner</button>
    <div id="inner" role="dialog" hidden style="padding:8px">
      <button style="width:60px;height:32px">Inside</button>
    </div>
  </div>
</main>
<script>
  let opener = null;
  function openInner() {
    opener = document.activeElement;
    document.getElementById('inner').hidden = false;
  }
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || document.getElementById('inner').hidden) return;
    document.getElementById('inner').hidden = true;
    opener.focus();
  });
</script>
"""


def test_a_dialog_opened_inside_another_closes_on_escape_when_only_it_closes(page):
    # The photo viewer is itself a dialog; Escape closing the one opened above it is correct.
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(NESTED_PAGE)
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    assert records['Open inner']['dialog_opened'] is True
    assert press_controls.press_failures(records['Open inner']) == []


CHOICES_PAGE = """
<main>
  <div role="radiogroup" aria-label="Where">
    <button role="radio" aria-checked="true" style="width:100px;height:32px">Here</button>
    <button role="radio" aria-checked="false" style="width:100px;height:32px"
      onclick="this.setAttribute('aria-checked', 'true')">There</button>
  </div>
</main>
"""


def test_an_already_chosen_radio_is_skipped_not_reported_as_doing_nothing(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(CHOICES_PAGE)
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    assert 'already chosen' in records['Here']['skipped']
    assert press_controls.press_failures(records['Here']) == []
    assert records['There']['skipped'] == ''
    assert records['There']['changed'] is True


SECTION_AND_TOOLS_PAGE = """
<main style="height:1600px">
  <a href="#later" style="display:inline-block;width:120px;height:32px">To the later part</a>
  <div role="group" aria-label="Tool">
    <button aria-pressed="true" style="width:100px;height:32px"
      onclick="this.setAttribute('aria-pressed','true')">Select</button>
    <button aria-pressed="false" style="width:100px;height:32px"
      onclick="document.querySelectorAll('[aria-pressed]').forEach((b) =>
        b.setAttribute('aria-pressed', String(b === this)))">Draw</button>
  </div>
  <div role="group" aria-label="View">
    <button aria-pressed="true" style="width:100px;height:32px"
      onclick="this.dataset.x = '1'">Dead toggle</button>
  </div>
  <section aria-label="Profiles" tabindex="0" style="overflow-x:auto;width:300px;height:40px">
    <table><tr><td>wide wide wide wide wide wide wide wide wide wide wide wide wide</td></tr></table>
  </section>
  <div id="later" style="margin-top:900px">The later part</div>
</main>
"""


def test_a_link_to_a_section_of_the_same_page_is_a_change_and_the_page_is_not_reopened(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(SECTION_AND_TOOLS_PAGE)
    reopened: list[int] = []

    def reopen():
        reopened.append(1)
        return page, collect_controls.PageLog(page)

    records = {
        r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page), reopen)
    }
    link = records['To the later part']
    assert link['skipped'] == ''
    assert link['fragment_changed'] is True
    assert press_controls.press_failures(link) == []
    assert reopened == []


def test_the_one_pressed_tool_of_a_group_is_skipped_and_a_lone_dead_toggle_is_not(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(SECTION_AND_TOOLS_PAGE)
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    assert 'already chosen' in records['Select']['skipped']
    assert records['Draw']['skipped'] == ''
    assert records['Draw']['changed'] is True
    # A toggle on its own that is pressed and does nothing is a product fault the audit must show.
    assert records['Dead toggle']['skipped'] == ''


def test_a_focusable_scroll_region_is_a_tab_stop_not_a_control_to_press(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(SECTION_AND_TOOLS_PAGE)
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    assert 'scroll region' in records['Profiles']['skipped']
    assert press_controls.press_failures(records['Profiles']) == []


def test_pressing_does_not_wait_for_the_focus_check_of_hidden_controls(page):
    html = '<button style="width:80px;height:32px;opacity:0">Delete</button>'
    page.set_content(html)
    (hidden,) = collect_controls.inspect_page(page, focus_reveal=False)['controls']
    assert hidden['hover_only'] is True


WORDS_PAGE = """
<title>Fixture screen</title>
<main>
  <h1>Photos</h1>
  <label for="f">Folder</label>
  <input id="f" placeholder="Pick a folder" aria-describedby="h" style="height:32px">
  <p id="h">The folder is read, never changed.</p>
  <button title="Starts the import" style="width:90px;height:32px">Import</button>
  <div role="status">Nothing yet</div>
</main>
"""


def test_the_words_come_in_reading_order_with_their_kind(page):
    page.set_content(WORDS_PAGE)
    words = [(w['kind'], w['text']) for w in collect_words.collect_words(page)]
    assert words == [
        ('title', 'Fixture screen'),
        ('heading', 'Photos'),
        ('label', 'Folder'),
        ('placeholder', 'Pick a folder'),
        ('help', 'The folder is read, never changed.'),
        ('button', 'Import'),
        ('tooltip', 'Starts the import'),
        ('message', 'Nothing yet'),
    ]


def test_a_run_writes_the_pictures_and_the_json_and_exits_zero_on_a_clean_page(
    fixture_site, tmp_path, monkeypatch
):
    view = states.View('fixture', '/', (states.State('full', lambda _stub: None),))
    monkeypatch.setattr(states, 'uncovered_routes', lambda _views: [])
    out = tmp_path / 'out'
    code = run_outside_the_event_loop(
        lambda: collect_controls.main([str(out), '--app-url', fixture_site], [view])
    )
    report = json.loads((out / 'controls.json').read_text())
    assert [r['failures'] for r in report['results']] == [[]] * len(collect_controls.WIDTHS)
    assert [r['width'] for r in report['results']] == list(collect_controls.WIDTHS)
    for width in collect_controls.WIDTHS:
        assert (out / 'fixture' / f'full-{width}.png').stat().st_size > 0
    assert not list((out / 'fixture').glob('*light*'))  # the app is dark only
    focus = report['results'][0]['focus']
    assert (out / focus['picture']).stat().st_size > 0
    assert 'button' in focus['control']
    assert code == 0


def test_a_state_that_fails_to_open_once_is_opened_again(fixture_site):
    attempts: list[int] = []

    def flaky(_stub):
        attempts.append(1)
        if len(attempts) == 1:
            raise collect_controls.PlaywrightError('net::ERR_FAILED')

    view = states.View('fixture', '/', (states.State('full', flaky),))

    def open_it() -> int:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            session = collect_controls.Session(browser, fixture_site, view, view.states[0], 1440)
            session.reopen()
            browser.close()
        return len(attempts)

    assert run_outside_the_event_loop(open_it) == 2


def test_a_run_exits_non_zero_when_a_check_fails(fixture_site, tmp_path, monkeypatch):
    view = states.View('fixture', '/', (states.State('full', lambda _stub: None),))
    monkeypatch.setattr(states, 'uncovered_routes', lambda _views: ['/p/[project]/ghost'])
    code = run_outside_the_event_loop(
        lambda: collect_controls.main([str(tmp_path / 'out'), '--app-url', fixture_site], [view])
    )
    assert code == 1


@pytest.mark.parametrize('argv', [['out'], ['out', '--route', 'x']])
def test_the_scripts_take_an_output_folder_and_an_optional_route(argv):
    args = collect_controls.parse_args('t', argv)
    assert args.out == Path('out')
    assert args.route == ([argv[2]] if len(argv) > 2 else None)


# ---- the states a person really sees: held and failed reads (UX-T3 A1, A4, A5)


def answer_of(page, path: str) -> tuple[int, str]:
    """What the page's fetch of `path` gets, on a page whose own address is served."""
    return page.evaluate(
        'async (p) => { const r = await fetch(p); return [r.status, await r.text()]; }', path
    )


def open_served_state(page, view_id: str, state_name: str):
    """The real stub of `view_id`'s `state_name` on a fixture origin; the page answers its own `/`."""
    serve_site(page, {'/': '<main>fixture</main>'})
    page.goto(f'{SITE}/')
    stub = states.load('harness.stub').Stub(page)
    view = {v.id: v for v in states.all_views()}[view_id]
    view.state(state_name).serve(stub)
    return stub


def test_a_failed_read_says_what_failed_and_what_to_do_not_the_word_failed(page):
    stub = open_served_state(page, 'library-duplicates', 'failed')
    status, body = answer_of(page, f'{stub.api_prefix}/projects/p/near_duplicates/groups')
    assert status == 500
    detail = json.loads(body)['detail']
    assert detail != 'failed'
    assert 'could not be read' in detail
    assert 'Try again' in detail


def test_the_projects_page_own_list_read_fails_in_the_failed_state_and_the_root_read_is_served(
    page,
):
    # The root load reads the list bare and must succeed or the page never mounts; the page's own
    # read carries a query and is the one that fails.
    stub = open_served_state(page, 'projects', 'failed')
    assert answer_of(page, f'{stub.api_prefix}/projects')[0] == 200
    status, body = answer_of(page, f'{stub.api_prefix}/projects?limit=50')
    assert status == 500
    assert 'could not be read' in json.loads(body)['detail']


def test_the_projects_page_own_list_read_is_served_in_full_and_held_in_loading(page):
    stub = open_served_state(page, 'projects', 'full')
    own = f'{stub.api_prefix}/projects?limit=50'
    assert answer_of(page, f'{stub.api_prefix}/projects')[0] == 200
    assert answer_of(page, own)[0] == 200
    page.unroute_all()
    stub = open_served_state(page, 'projects', 'loading')
    assert answer_of(page, f'{stub.api_prefix}/projects')[0] == 200
    held = page.evaluate(
        """async (p) => {
          const ctl = new AbortController();
          setTimeout(() => ctl.abort(), 700);
          try { await fetch(p, { signal: ctl.signal }); return 'answered'; } catch { return 'held'; }
        }""",
        own,
    )
    assert held == 'held'


@pytest.mark.parametrize(
    ('view_id', 'path', 'subject'),
    [
        ('library-person', 'library/people/person-000', 'person'),
        ('library-person-faces', 'library/people/person-000/faces', 'faces'),
        ('library-person-review', 'library/people/person-000/suggestions', 'suggestions'),
    ],
)
def test_each_people_failure_names_its_own_subject(page, view_id, path, subject):
    stub = open_served_state(page, view_id, 'failed')
    status, body = answer_of(page, f'{stub.api_prefix}/projects/holiday/{path}')
    assert status == 500
    detail = json.loads(body)['detail']
    assert subject in detail
    assert 'people' not in detail


# ---- more states: the missing original, the File section, confirmations, capped totals (A2, A3, A6, A7, A13)


def view_of(view_id: str):
    return {v.id: v for v in states.all_views()}[view_id]


def test_the_orphan_photo_is_served_as_a_missing_original_and_the_others_as_present(page):
    bundles = states.load('library.bundles_stub')
    stub = open_served_state(page, 'library-photo-orphan-file', 'full')
    data = states.load('library.stub_data')
    first = data.photo_id('2024-12', bundles.ORPHAN)
    other = data.photo_id('2024-12', bundles.RAW)
    served = f'{data.LIBRARY_PREFIX}/library/photos'
    assert json.loads(answer_of(page, f'{served}/{first}')[1])['source_state'] == 'missing'
    assert json.loads(answer_of(page, f'{served}/{other}')[1])['source_state'] == 'present'
    assert stub.handler_errors == []


@pytest.mark.parametrize(
    'view_id', ['library-photo-raw', 'library-photo-bundle-files', 'library-photo-orphan-file']
)
def test_the_file_section_of_a_bundle_photo_has_a_state_scrolled_to_it(view_id):
    state = view_of(view_id).state('files')
    assert state is not None
    assert state.reveal is not None


def test_the_refused_send_waits_for_the_served_sentence_not_the_check_skeleton():
    from unittest.mock import MagicMock

    fake = MagicMock()
    view_of('library-send-to-project').state('failed').reveal(fake)
    assert fake.get_by_test_id.call_args_list[-1].args == ('send-error',)


def test_the_confirmation_views_are_registered_once_each():
    ids = [v.id for v in states.all_views()]
    assert len(ids) == len(set(ids))
    for wanted in (
        'library-trash-empty-confirm',
        'library-trash-emptied',
        'library-trash-restored',
        'library-person-forget-busy',
        'library-person-forget-failed',
        'library-album-delete',
        'library-album-edit',
        'library-keyword-menu',
        'library-keyword-new',
        'library-smart-album-delete',
        'library-search-selecting',
    ):
        assert wanted in ids


class RecordedRoute:
    def __init__(self, body: dict):
        self.request = type('Req', (), {'post_data_json': body})()
        self.done: list[str] = []

    def fallback(self):
        self.done.append('fallback')

    def fulfill(self, **kw):
        self.done.append(f'{kw["status"]}:{kw["body"]}')


def test_forgetting_counts_are_the_stubs_own_and_the_erasure_is_held_or_refused():
    confirm_views = importlib.import_module('confirm_views')
    dry = RecordedRoute({'dry_run': True})
    confirm_views.forget_answer(hold=False)(dry)
    assert dry.done == ['fallback']
    held = RecordedRoute({'dry_run': False})
    confirm_views.forget_answer(hold=True)(held)
    assert held.done == []
    refused = RecordedRoute({'dry_run': False})
    confirm_views.forget_answer(hold=False)(refused)
    assert refused.done[0].startswith('500:') and 'Try again' in refused.done[0]
    assert view_of('library-person-forget-busy').state('loading')
    assert view_of('library-person-forget-failed').state('failed').quiet


@pytest.mark.parametrize('view_id', ['library-hidden', 'library-archived', 'library-smart-album'])
def test_the_many_state_of_a_photo_list_serves_a_capped_total_and_full_does_not(page, view_id):
    data = states.load('library.stub_data')
    query = '?bucket=2024-12&limit=5'
    path = f'{data.LIBRARY_PREFIX}/library/timeline/photos{query}'
    open_served_state(page, view_id, 'many')
    many = json.loads(answer_of(page, path)[1])
    assert many['total_capped'] is True
    page.unroute_all()
    open_served_state(page, view_id, 'full')
    assert json.loads(answer_of(page, path)[1])['total_capped'] is False


# ---- the library stubs answer every address a press can reach (A11)


def post_status(page, path: str) -> int:
    return page.evaluate(
        "async (p) => (await fetch(p, {method: 'POST', headers: {'content-type': "
        "'application/json'}, body: JSON.stringify({selection: null, destination: 'x'})})).status",
        path,
    )


def test_the_library_stubs_serve_what_a_press_on_a_photo_album_person_or_track_opens(page):
    serve_site(page, {'/': '<main>fixture</main>'})
    page.goto(f'{SITE}/')
    stub = states.load('harness.stub').Stub(page)
    states.baseline.serve_library_family(stub)
    data = states.load('library.stub_data')
    base = data.LIBRARY_PREFIX
    photo = data.photo_id('2024-12', 3)
    detail = json.loads(answer_of(page, f'{base}/library/photos/{photo}')[1])
    # The links of a served photo lead to a served album and person.
    faces_photo = detail['albums'][0]['album_id']
    assert answer_of(page, f'{base}/library/albums/{faces_photo}')[0] == 200
    for path in (
        f'{base}/library/photos/along-3',
        f'{base}/library/photos/along-3/neighbours',
        f'{base}/library/photos/by_content/{photo}',
        f'{base}/library/tracks/trk-2',
        f'{base}/library/people/person-000',
    ):
        assert answer_of(page, path)[0] == 200, path
    assert json.loads(answer_of(page, f'{base}/library/tracks/trk-2')[1])['track_id'] == 'trk-2'
    assert post_status(page, f'{base}/library/sidecars/export') == 202
    assert answer_of(page, f'{base}/jobs/job-sidecars')[0] == 200
    assert stub.handler_errors == []
    assert stub.unhandled == []


# ---- what the pictures and checks show (A8, A9, A10, A12)


def png_height(path: Path) -> int:
    import struct

    return struct.unpack('>I', path.read_bytes()[20:24])[0]


def test_a_picture_shows_the_whole_of_a_scroll_container_not_only_the_window(page, tmp_path):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(
        '<div style="height:600px;overflow-y:auto"><div style="height:3000px">tall</div></div>'
    )
    out = tmp_path / 'tall.png'
    collect_controls.capture_whole(page, out)
    assert png_height(out) >= 3000
    assert page.viewport_size == {'width': 800, 'height': 600}


def test_a_page_with_no_scroll_container_is_pictured_at_the_window(page, tmp_path):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content('<p>short</p>')
    out = tmp_path / 'short.png'
    collect_controls.capture_whole(page, out)
    assert png_height(out) == 600


def test_the_picture_waits_for_slow_images(page):
    held = []
    serve_site(page, {'/': '<img src="/img.svg" width="4" height="4">'})

    def hold(route):
        held.append(route)

    page.route(f'{SITE}/img.svg', hold)  # later routes win
    page.goto(f'{SITE}/', wait_until='commit')
    page.wait_for_function('() => document.images.length === 1')
    assert page.evaluate('() => document.images[0].complete') is False
    held[0].fulfill(
        status=200,
        content_type='image/svg+xml',
        body='<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>',
    )
    collect_controls.settle_images(page)
    assert page.evaluate('() => document.images[0].complete') is True


def test_a_keyboard_focus_picture_names_the_control_that_took_focus(page, tmp_path):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content('<main><button style="width:80px;height:32px">First</button></main>')
    out = tmp_path / 'focus.png'
    described = collect_controls.capture_focus(page, out)
    assert described is not None and 'First' in described
    assert out.stat().st_size > 0


def test_a_page_with_nothing_to_focus_has_no_focus_picture(page, tmp_path):
    page.set_content('<p>text</p>')
    assert collect_controls.capture_focus(page, tmp_path / 'none.png') is None


def test_a_primary_button_under_44_px_is_reported_at_430_only(page):
    small = '<button class="btn-primary" style="width:90px;height:32px">Save</button>'
    assert any('main act' in f for f in failures_of(page, small, 430))
    assert not any('main act' in f for f in failures_of(page, small, 1440))
    big = '<button class="btn-primary" style="width:90px;height:44px">Save</button>'
    assert not any('main act' in f for f in failures_of(page, big, 430))
    plain = '<button style="width:90px;height:32px">Cancel</button>'
    assert not any('main act' in f for f in failures_of(page, plain, 430))


def test_a_link_that_is_most_of_a_row_is_judged_as_the_row(page):
    row = '<ul><li style="box-sizing:border-box;height:48px;padding:12px"><a href="/x" style="display:inline">Holiday 2019</a></li></ul>'
    page.set_viewport_size({'width': 430, 'height': 800})
    page.set_content(row)
    (link,) = collect_controls.inspect_page(page)['controls']
    assert link['inline_link'] is False
    assert link['height'] == 48
    prose = '<p>A long sentence that mentions <a href="/x">one thing</a> among many other words in it.</p>'
    page.set_content(prose)
    (link,) = collect_controls.inspect_page(page)['controls']
    assert link['inline_link'] is True


def test_a_control_that_shows_only_on_hover_is_reported(page):
    html = '<button style="width:80px;height:32px;opacity:0">Delete</button>'
    assert any('visible only on hover' in f for f in failures_of(page, html))
    assert not any('visible only on hover' in f for f in failures_of(page, CLEAN))


def test_a_control_that_also_shows_on_focus_is_not_hover_only(page):
    # The photo-tile check of a grid shows on hover and on keyboard focus (and always on touch):
    # a keyboard user reaches it, so it is not a hover-only control.
    html = (
        '<style>.chk{opacity:0;transition:opacity 150ms}.chk:hover,.chk:focus-visible,'
        '.tile:focus-within .chk{opacity:1}</style>'
        '<div class="tile"><button class="chk" aria-label="Select" title="Select"'
        ' style="width:44px;height:44px">o</button></div>'
    )
    assert not any('visible only on hover' in f for f in failures_of(page, html))


# ---- UX-T4: what the audit tooling measured wrongly or missed (T1 to T13)


def test_the_phone_width_pass_emulates_touch_and_the_desktop_pass_does_not(page):
    # T3: a control shown only under `@media (hover: none)` is there on a phone.
    assert media_matches(page, 430, '(hover: none)') is True
    assert media_matches(page, 430, '(pointer: coarse)') is True
    assert media_matches(page, 1440, '(hover: hover)') is True
    assert media_matches(page, 1440, '(hover: none)') is False


def test_no_light_scheme_is_offered_until_the_app_has_one(page):
    # T1: the pictures are dark only, so the browser is never asked for a light scheme.
    assert media_matches(page, 1440, '(prefers-color-scheme: dark)') is True
    assert media_matches(page, 430, '(prefers-color-scheme: light)') is False


def test_the_hit_area_of_a_pseudo_element_counts_as_the_targets_size(page):
    # T4: a 16 px chip button whose ::after stretches the hit area to 32 px is a 32 px target.
    html = (
        '<style>.x{position:absolute;left:50px;top:50px;width:16px;height:16px;padding:0;border:0}'
        '.x::after{content:"";position:absolute;inset:-8px}</style>'
        '<div style="padding:30px"><button class="x" aria-label="Remove" title="Remove">'
        f'{ICON}</button></div>'
    )
    found = failures_of(page, html)
    assert not [f for f in found if 'under 24' in f]
    (button,) = collect_controls.inspect_page(page)['controls']
    # Hit testing rounds a pixel at the edge, so the reach is the box widened by 8 px a side, +-1.
    assert 32 <= button['width'] <= 33 and 32 <= button['height'] <= 33


def test_a_small_button_with_no_pseudo_element_is_still_small(page):
    html = '<div style="padding:30px"><button aria-label="Remove" title="Remove" style="width:16px;height:16px">x</button></div>'
    assert any('under 24' in f for f in failures_of(page, html))


REPLACED = """
<main>
  <div id="host"><button id="b">Select all</button> <button id="c">Empty trash</button></div>
  <script>
    document.getElementById('b').onclick = () => {
      document.getElementById('host').innerHTML =
        '<button id="b2">Selected</button> <button id="c2" onclick="this.textContent = 1 + 1">Empty trash</button>';
    };
  </script>
</main>
"""


def test_a_control_the_page_drew_again_is_found_again_and_pressed(page):
    # T5: pressing "Select all" re-draws the toolbar; "Empty trash" is then a new element.
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(REPLACED)
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    trash = records['Empty trash']
    assert trash['skipped'] == ''
    assert trash['changed'] is True


def test_a_control_that_is_really_gone_is_skipped_with_that_reason(page):
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.set_content(
        '<main><button onclick="document.getElementById(\'gone\').remove()">Remove</button>'
        '<button id="gone">Vanishing</button></main>'
    )
    records = {r['name']: r for r in press_controls.press_all(page, collect_controls.PageLog(page))}
    assert 'gone' in records['Vanishing']['skipped']


LATE_IMAGE = (
    '<main><div id="host"></div></main><script>setTimeout(() => {'
    'const i = new Image(); i.src = "/late.svg"; i.width = 4; i.height = 4;'
    'document.getElementById("host").append(i); }, 100);</script>'
)


def test_the_picture_waits_for_an_image_the_page_adds_after_it_looked(page):
    # T6: the count of images was zero when the old wait looked, so it returned at once.
    serve_site(page, {'/': LATE_IMAGE})

    def slow(route):
        page.wait_for_timeout(600)
        route.fulfill(
            status=200,
            content_type='image/svg+xml',
            body='<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>',
        )

    page.route(f'{SITE}/late.svg', slow)
    page.goto(f'{SITE}/')
    collect_controls.settle_images(page)
    assert page.evaluate('() => document.images.length === 1 && document.images[0].complete')


def test_the_picture_loads_images_the_page_would_load_only_when_scrolled_to(page):
    serve_site(
        page,
        {
            '/': '<div style="height:5000px"></div><img loading="lazy" src="/low.svg" width="4" height="4">',
            '/low.svg': '',
        },
    )
    page.route(
        f'{SITE}/low.svg',
        lambda r: r.fulfill(
            status=200,
            content_type='image/svg+xml',
            body='<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"/>',
        ),
    )
    page.set_viewport_size({'width': 800, 'height': 600})
    page.goto(f'{SITE}/')
    collect_controls.settle_images(page)
    assert page.evaluate('() => document.images[0].complete && document.images[0].naturalWidth')


def test_the_route_option_can_be_given_more_than_once_and_keeps_every_match():
    # T7: one run can shoot `library` and `projects`.
    views = [
        states.View('library-a', '/p/x/library', ()),
        states.View('projects', '/projects', ()),
        states.View('settings', '/settings', ()),
    ]
    args = collect_controls.parse_args('d', ['out', '--route', 'library', '--route', 'projects'])
    assert args.route == ['library', 'projects']
    assert [v.id for v in states.select(views, args.route)] == ['library-a', 'projects']
    assert len(states.select(views, None)) == 3


def test_the_hidden_and_archived_many_states_hold_far_more_photos_than_full(page):
    # T8: with a capped total the list is long, not the 14 or 37 of the full state.
    data = states.load('library.stub_data')
    path = f'{data.LIBRARY_PREFIX}/library/timeline/buckets'
    for view_id, visibility in (('library-hidden', 'hidden'), ('library-archived', 'archived')):
        totals = {}
        for name in ('full', 'many'):
            open_served_state(page, view_id, name)
            body = answer_of(page, f'{path}?visibility={visibility}')[1]
            totals[name] = json.loads(body)['total']
            page.unroute_all()
        assert totals['many'] > 100 * totals['full'] / 14, (view_id, totals)


def test_the_viewer_has_a_state_for_the_open_more_menu_and_the_smart_album_pin_both_ways():
    # T9
    assert view_of('library-photo-more').state('full').reveal is not None
    pin = view_of('library-smart-album-pin')
    assert pin.state('full') is not None and pin.state('on').reveal is not None
    assert view_of('library-photo-live').state('playing').reveal is not None


def test_the_viewer_serves_a_grouped_face_state_and_an_ungrouped_face_state(page):
    # T13
    data = states.load('library.stub_data')
    detail = f'{data.LIBRARY_PREFIX}/library/photos/{data.photo_id("2024-12", 3)}'
    open_served_state(page, 'library-photo-faces', 'full')
    faces = json.loads(answer_of(page, detail)[1])['faces']
    assert len(faces) >= 2 and all(f['person_id'] for f in faces)
    page.unroute_all()
    open_served_state(page, 'library-photo-ungrouped-face', 'full')
    faces = json.loads(answer_of(page, detail)[1])['faces']
    assert [bool(f['person_id']) for f in faces] == [True, False]


DIALOG_PAGE = (
    '<main><div style="height:3000px">long</div></main>'
    '<div role="dialog" style="position:fixed;top:100px;left:100px;width:300px;height:200px;background:#fff">'
    '<button>Close</button></div>'
)


def test_a_state_with_an_open_dialog_is_pictured_at_the_window_not_8000_px(page, tmp_path):
    # T10
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(
        '<div style="height:600px;overflow-y:auto"><div style="height:5000px">tall</div></div>'
        '<div role="dialog" style="position:fixed;top:100px;left:100px;width:300px;height:200px">'
        '<button>Close</button></div>'
    )
    out = tmp_path / 'dlg.png'
    crops = collect_controls.capture_whole(page, out)
    assert png_height(out) == 600
    assert crops == []


def test_a_long_scroller_also_gets_its_top_and_its_end_at_full_size(page, tmp_path):
    page.set_viewport_size({'width': 800, 'height': 600})
    page.set_content(
        '<div style="height:600px;overflow-y:auto"><div style="height:5000px">'
        '<p>first</p><p style="position:absolute;top:4900px">last</p></div></div>'
    )
    out = tmp_path / 'long.png'
    crops = collect_controls.capture_whole(page, out)
    assert [c.name for c in crops] == ['long-top.png', 'long-end.png']
    assert all(png_height(c) == 600 for c in crops)
    assert page.viewport_size == {'width': 800, 'height': 600}


def test_the_work_is_split_over_jobs_by_state_count_and_kept_in_order():
    # The whole audit in one run: views go to N workers, results come back in view order.
    views = [
        states.View(
            f'v{i}', '/', tuple(states.State(n, lambda _s: None) for n in 'abc'[: 1 + i % 3])
        )
        for i in range(10)
    ]
    parts = collect_controls.split_work(views, 3)
    assert sorted(i for part in parts for i in part) == list(range(10))
    sizes = [sum(len(views[i].states) for i in part) for part in parts]
    assert max(sizes) - min(sizes) <= 3
    assert collect_controls.split_work(views, 1) == [list(range(10))]


# ---- the chapter 2 screens: export, the training set on it, the cluster list's needs-review filter


def test_the_chapter_two_views_are_registered_once_each_with_their_states():
    ids = [v.id for v in states.all_views()]
    assert len(ids) == len(set(ids))
    names = {v: [s.name for s in view_of(v).states] for v in ids if v.startswith('export-')}
    assert {'full', 'held-out', 'empty', 'blocked', 'loading', 'failed'} <= set(
        names['export-page']
    )
    assert {'full', 'detector-off', 'left-out', 'empty', 'no-detector', 'loading', 'failed'} <= set(
        names['export-training-set-states']
    )
    for wanted in ('export-freeze-dialog', 'export-freeze-stale', 'export-run-complete'):
        assert wanted in names
    assert view_of('clusters-needs-review').path.endswith('needs_review=true')


def test_the_training_set_without_a_detector_is_served_as_none_and_the_failure_names_the_read(
    page,
):
    stub = open_served_state(page, 'export-training-set-states', 'no-detector')
    status, body = answer_of(page, f'{stub.api_prefix}/projects/default/training_set')
    assert status == 200
    assert json.loads(body)['detectors'] == []
    page.unroute_all()
    stub = open_served_state(page, 'export-training-set-states', 'failed')
    status, body = answer_of(page, f'{stub.api_prefix}/projects/default/training_set')
    assert status == 500
    assert 'training set could not be read' in json.loads(body)['detail']


class _FakePage:
    def on(self, *_args):
        pass


def test_the_reads_of_a_screen_a_press_opened_are_parked_and_the_views_own_stay_gaps():
    # Fail-closed for the view's own reads: only what arrived after the mark moves out.
    log = collect_controls.PageLog(_FakePage())
    log.stub_gaps.append('GET /curation/own 501')
    mark = len(log.stub_gaps)
    log.stub_gaps += ['GET /curation/memories 501', 'GET /curation/music 501']
    assert log.park_gaps(mark) == ['GET /curation/memories 501', 'GET /curation/music 501']
    assert log.stub_gaps == ['GET /curation/own 501']
    assert log.left_screen_gaps == ['GET /curation/memories 501', 'GET /curation/music 501']
    log.stub_gaps.append('GET /curation/own2 501')
    assert log.park_gaps(len(log.stub_gaps)) == []
    assert log.stub_gaps == ['GET /curation/own 501', 'GET /curation/own2 501']


def test_a_press_that_opens_another_screen_does_not_count_its_unserved_reads_as_the_views(page):
    pages = {
        '/a': """<main><a href="/b" data-testid="go" onclick="event.preventDefault();
          history.pushState({}, '', '/b');
          document.body.innerHTML = '<main><h1>Next</h1></main>';
          fetch('/curation/destination')">Go</a></main>""",
    }
    serve_site(page, pages)
    page.route(f'{SITE}/curation/**', lambda route: route.fulfill(status=501, body='{}'))
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.goto(f'{SITE}/a')
    log = collect_controls.PageLog(page)
    (record,) = press_controls.press_all(page, log)
    assert record['left_screen'] is True
    assert any('/curation/destination' in g for g in log.left_screen_gaps)
    assert not any('/curation/destination' in g for g in log.stub_gaps)
    assert record['left_screen_gaps'] == log.left_screen_gaps
