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
from audit_support import CLEAN, ICON, SITE, failures_of, run_outside_the_event_loop, serve_site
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
  <button id="locks" style="width:90px;height:32px"
    onclick="document.getElementById('late').setAttribute('aria-disabled', 'true')">Locks next</button>
  <button id="late" style="width:90px;height:32px"
    onclick="document.getElementById('out').textContent='late'">Late</button>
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


def test_a_control_another_press_made_disabled_is_skipped_not_a_failure_to_open(page):
    # A save button is offered, then an earlier press (an empty action added) disables it with a
    # reason: it is read again before it is pressed, and the rest of the state is still pressed.
    records = press_records(page)
    assert records['Late']['skipped'] == 'disabled'
    assert press_controls.press_failures(records['Late']) == []
    assert records['Good dialog']['dialog_opened']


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


NAV_BUTTON = 'style="display:inline-block;width:90px;height:32px"'


def press_site(page, pages: dict[str, str]) -> list[dict]:
    serve_site(page, pages)
    page.set_viewport_size({'width': 1440, 'height': 800})
    page.goto(f'{SITE}/a')
    return press_controls.press_all(page, collect_controls.PageLog(page))


SCREEN_DIALOG = """<main><h1>Next</h1><button id="home" style="width:90px;height:32px">Home</button></main>
<div id="dlg" role="dialog"><button id="inside" style="width:60px;height:32px">Inside</button></div>
<script>
  document.getElementById('inside').focus();
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    document.getElementById('dlg').hidden = true;
    FOCUS
  });
</script>"""


def test_a_dialog_the_next_screen_opens_returns_focus_to_that_screen_not_to_the_link(page):
    # The link that opened it is gone with the screen it was on: the next screen owns the dialog,
    # and focus on one of its own controls after Escape is what a person needs.
    pages = {
        '/a': f'<main><a href="/b" {NAV_BUTTON}>Next screen</a></main>',
        '/b': SCREEN_DIALOG.replace('FOCUS', "document.getElementById('home').focus();"),
    }
    (record,) = press_site(page, pages)
    assert record['left_screen'] and record['dialog_opened'] and record['closed_on_escape']
    assert press_controls.press_failures(record) == []


def test_a_dialog_the_next_screen_opens_that_drops_focus_on_the_page_is_reported(page):
    pages = {
        '/a': f'<main><a href="/b" {NAV_BUTTON}>Next screen</a></main>',
        '/b': SCREEN_DIALOG.replace('FOCUS', 'document.activeElement.blur();'),
    }
    (record,) = press_site(page, pages)
    assert any('focus does not return' in f for f in press_controls.press_failures(record))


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
        self.headers = {}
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


def test_a_control_under_an_inert_branch_is_not_collected(page):
    # The page under a dialog overlay sits in an `inert` wrapper: nothing in it can be reached or
    # pressed, so it is not a control of the view.
    page.set_content(
        '<main><div inert><button style="width:90px;height:44px">Retry</button></div>'
        '<button style="width:90px;height:44px">Open</button></main>'
    )
    for lean in (False, True):
        found = collect_controls.inspect_page(page, focus_reveal=False, lean=lean)['controls']
        assert [c['name'] for c in found] == ['Open']
