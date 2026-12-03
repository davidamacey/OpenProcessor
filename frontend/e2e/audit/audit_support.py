"""Helpers the audit tooling's tests share: a clean fixture page, a fixture origin that answers set pages, the failures of a fixture page at
a width, a media query as the audit's browser answers it, and a call run off the event loop."""

from __future__ import annotations

import concurrent.futures
import importlib
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
collect_controls = importlib.import_module('collect_controls')

SITE = 'http://fixture.test'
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


def run_outside_the_event_loop(call):
    """The sync Playwright API refuses to start inside pytest-playwright's running loop."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(call).result(timeout=120)


def media_matches(page, width: int, query: str) -> bool:
    context = collect_controls.audit_context(page.context.browser, width)
    try:
        return bool(context.new_page().evaluate('(q) => matchMedia(q).matches', query))
    finally:
        context.close()


def serve_site(page, pages: dict[str, str]) -> None:
    """Answers `http://fixture.test/<path>` from `pages`; any other path is a 404."""

    def handle(route):
        path = route.request.url.removeprefix(SITE).split('?')[0]
        if path in pages:
            route.fulfill(status=200, content_type='text/html', body=pages[path])
        else:
            route.fulfill(status=404, content_type='application/json', body='{}')

    page.route(f'{SITE}/**', handle)


def view_of(states, view_id: str):
    """The registered view `view_id`."""
    return {v.id: v for v in states.all_views()}[view_id]


def served_read(page, states, view_id: str, state: str, path: str) -> tuple[int, object]:
    """What `path` answers (status, JSON body) in `state` of `view_id`, on the fixture origin."""
    serve_site(page, {'/': '<main>fixture</main>'})
    page.goto(f'{SITE}/')
    stub = states.load('harness.stub').Stub(page)
    view_of(states, view_id).state(state).serve(stub)
    status, body = page.evaluate(
        'async (p) => { const r = await fetch(p); return [r.status, await r.text()]; }',
        f'{stub.api_prefix}{path}',
    )
    return status, json.loads(body) if body else None
