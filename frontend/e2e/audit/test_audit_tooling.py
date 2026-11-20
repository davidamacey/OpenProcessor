"""The audit tooling's own tests, on small fixture pages built for the purpose.

No app, no stub: each page is set as HTML, so a failure here is the tool's, not the product's.
"""

from __future__ import annotations

import concurrent.futures
import functools
import http.server
import importlib
import json
import sys
import threading
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')
states = importlib.import_module('states')

ICON = '<svg width="12" height="12" viewBox="0 0 12 12"><path d="M0 0h12v12z"/></svg>'

CLEAN = f"""
<main>
  <h1>Clean page</h1>
  <button style="width:80px;height:32px">Save</button>
  <button title="Delete" style="width:32px;height:32px">{ICON}</button>
  <label>Name <input style="height:32px"></label>
  <a href="/x" style="display:inline-block;width:40px;height:32px">Go</a>
</main>
"""


def failures_of(page, html: str, width: int = 1440) -> list[str]:
    page.set_viewport_size({'width': width, 'height': 800})
    page.set_content(html)
    return collect_controls.control_failures(collect_controls.inspect_page(page), width)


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


def test_a_page_wider_than_430_px_is_reported_only_at_430(page):
    wide = '<div style="width:900px;height:20px;background:#ccc">wide</div>'
    assert any('scrolls sideways' in f for f in failures_of(page, wide, 430))
    assert not any('scrolls sideways' in f for f in failures_of(page, wide, 1440))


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


def run_outside_the_event_loop(call):
    """The sync Playwright API refuses to start inside pytest-playwright's running loop."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(call).result(timeout=120)


@pytest.fixture
def fixture_site(tmp_path):
    """A tiny static server whose `/` is the clean page; stopped at teardown."""
    (tmp_path / 'site').mkdir()
    (tmp_path / 'site' / 'index.html').write_text(CLEAN)
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(tmp_path / 'site')
    )
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{server.server_port}'
    server.shutdown()
    thread.join(timeout=5)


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
    assert [r['failures'] for r in report['results']] == [[], []]
    assert (out / 'fixture' / 'full-1440.png').stat().st_size > 0
    assert (out / 'fixture' / 'full-430.png').stat().st_size > 0
    assert code == 0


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
    assert args.route == (argv[2] if len(argv) > 2 else None)
