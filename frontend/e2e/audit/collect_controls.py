"""Control inventory of every view state (UX audit, step A).

For every view and state of `states.py`, at 1440 and 430 px: a full-page picture, and every
button, link, input, tab and menu item with its role, visible label, accessible name, tooltip,
size, enabled state and whether its text is clipped; whether the page scrolls sideways; console
errors and failed requests. It exits non-zero when a control has no accessible name, an
icon-only control has no tooltip, a target is under 24 px, text is clipped, the page scrolls
sideways at 430 px, a view with no entry exists, or a request or the console failed.

Run from `frontend/` with the e2e environment:

    e2e/.venv/bin/python e2e/audit/collect_controls.py OUT_DIR [--route TEXT] [--app-url URL]

`E2E_APP_URL` (or `--app-url`) points at a built app served by `vite preview`; without it the app
is built and served here. `OUT_DIR` gets `controls.json` and `<view>/<state>-<width>.png`.
Destructive controls are never pressed here; this script only looks.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from playwright.sync_api import Error as PlaywrightError, sync_playwright


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module(
    'states'
)  # a script, not a package: its folder is put on the path above


WIDTHS = (1440, 430)
NARROW = 430
MIN_TARGET_PX = 24
OPEN_ATTEMPTS = 2
STUB_GAP_STATUS = 501  # the harness stub's answer to a request nobody registered
VIEWPORT_HEIGHT = 1000
NAV_TIMEOUT_MS = 20_000

INSPECT_JS = """
() => {
  const SELECTOR = [
    'button', 'a[href]', 'input:not([type=hidden])', 'select', 'textarea', 'summary',
    '[role=button]', '[role=link]', '[role=tab]', '[role=menuitem]', '[role=menuitemradio]',
    '[role=menuitemcheckbox]', '[role=checkbox]', '[role=radio]', '[role=switch]',
    '[role=combobox]', '[role=option]', '[tabindex]:not([tabindex="-1"])',
  ].join(',');
  const text = (el) => (el ? (el.innerText || el.textContent || '').trim().replace(/\\s+/g, ' ') : '');
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && el.checkVisibility({ visibilityProperty: true });
  };
  const ids = (el, attr) =>
    (el.getAttribute(attr) || '').split(/\\s+/).filter(Boolean)
      .map((id) => text(document.getElementById(id))).filter(Boolean).join(' ');
  // Text a screen reader hears but nobody sees (`sr-only`, the router's announcer): a one-pixel box
  // or a clipped one. Its text is meant to be wider than its box.
  const visuallyHidden = (el) => {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    return (r.width <= 1 && r.height <= 1) || cs.clip.replace(/[ px]/g, '') === 'rect(0,0,0,0)'
      || cs.clipPath === 'inset(50%)';
  };
  const labelOf = (el) => {
    const own = el.labels && el.labels.length ? text(el.labels[0]) : '';
    return own || text(el);
  };
  const nameOf = (el) =>
    ids(el, 'aria-labelledby') || (el.getAttribute('aria-label') || '').trim() || labelOf(el)
    || (el.querySelector('img[alt]')?.getAttribute('alt') || '').trim()
    || text(el.querySelector('svg title')) || (el.getAttribute('title') || '').trim();
  const roleOf = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'input') return el.type === 'checkbox' || el.type === 'radio' ? el.type : 'textbox';
    return { select: 'combobox', textarea: 'textbox', summary: 'button' }[tag] || tag;
  };
  const describe = (el) => {
    const tag = el.tagName.toLowerCase();
    const id = el.getAttribute('data-testid') || el.id;
    return id ? `${tag}[${id}]` : `${tag}.${(el.className && el.className.baseVal === undefined ? el.className : '').toString().split(/\\s+/)[0]}`;
  };
  const clipped = (el) => {
    const cs = getComputedStyle(el);
    const hides = cs.overflowX === 'hidden' || cs.overflowX === 'clip' || cs.textOverflow === 'ellipsis';
    return hides && el.scrollWidth > el.clientWidth + 1;
  };
  const controls = [...document.querySelectorAll(SELECTOR)].filter(visible).map((el, index) => {
    el.setAttribute('data-audit-id', String(index));
    const own = el.getBoundingClientRect();
    // Pressing a field's label presses the field, so the target is the larger of the two boxes.
    const wrap = el.labels && el.labels[0] && visible(el.labels[0])
      ? el.labels[0].getBoundingClientRect() : own;
    const r = wrap.width * wrap.height > own.width * own.height ? wrap : own;
    const cs = getComputedStyle(el);
    const label = labelOf(el);
    return {
      audit_id: index,
      element: describe(el),
      role: roleOf(el),
      label,
      name: nameOf(el),
      tooltip: (el.getAttribute('title') || ids(el, 'aria-describedby')
        || el.getAttribute('data-tooltip') || '').trim(),
      icon_only: !label && !!el.querySelector('svg, img'),
      inline_link: el.tagName === 'A' && cs.display === 'inline',
      visually_hidden: visuallyHidden(el),
      width: Math.round(r.width * 10) / 10,
      height: Math.round(r.height * 10) / 10,
      enabled: !(el.disabled || el.getAttribute('aria-disabled') === 'true'),
      clipped: clipped(el),
    };
  });
  const clippedText = [...document.querySelectorAll('body *')]
    .filter((el) => visible(el) && !visuallyHidden(el) && text(el) && !el.children.length
      && clipped(el))
    .map((el) => ({ element: describe(el), text: text(el).slice(0, 80) }));
  const root = document.documentElement;
  const wide = [...document.querySelectorAll('body *')].filter((el) => {
    const cs = getComputedStyle(el);
    return (cs.overflowX === 'auto' || cs.overflowX === 'scroll') && visible(el)
      && el.clientWidth >= window.innerWidth * 0.9 && el.scrollWidth > el.clientWidth + 1;
  }).map(describe);
  return {
    controls,
    clipped_text: clippedText,
    page_scroll_width: root.scrollWidth,
    viewport_width: window.innerWidth,
    scrolls_sideways: root.scrollWidth > window.innerWidth + 1,
    wide_containers: wide,
  };
}
"""


def inspect_page(page: Any) -> dict[str, Any]:
    """What the page's controls look like and sound like; no judgment."""
    return page.evaluate(INSPECT_JS)


def control_failures(data: dict[str, Any], width: int) -> list[str]:
    """The failing conditions of the audit's step A that `data` (from `inspect_page`) meets."""
    found = []
    for c in data['controls']:
        where = f'{c["role"]} {c["element"]}'
        if not c['name']:
            found.append(f'{where}: no accessible name')
        if c['icon_only'] and not c['tooltip']:
            found.append(f'{where} ({c["name"] or "unnamed"}): icon-only without a tooltip')
        small = min(c['width'], c['height']) < MIN_TARGET_PX
        if small and not c['inline_link'] and not c['visually_hidden']:
            found.append(f'{where} ({c["name"]}): target {c["width"]}x{c["height"]} px under 24')
        if c['clipped']:
            found.append(f'{where} ({c["name"]}): text is clipped')
    found += [
        f'{t["element"]}: text "{t["text"]}" is wider than its box' for t in data['clipped_text']
    ]
    if width <= NARROW and data['scrolls_sideways']:
        found.append(
            f'page scrolls sideways at {width} px (scroll width {data["page_scroll_width"]})'
        )
    return found


class PageLog:
    """Console errors and failed requests of one page; `stub_gaps` are the requests the audit's
    stub did not serve (501) or could not answer (its handler raised), kept apart because they are
    not findings about the product. Set `stub` to the page's stub to know the second kind."""

    def __init__(self, page: Any) -> None:
        self.console_errors: list[str] = []
        self.failed_requests: list[str] = []
        self.stub_gaps: list[str] = []
        self.stub: Any = None
        page.on('console', self._console)
        page.on('pageerror', lambda e: self.console_errors.append(f'pageerror: {e}'))
        page.on('requestfailed', self._request_failed)
        page.on('response', self._response)

    def _request_failed(self, request: Any) -> None:
        if request.failure != 'net::ERR_ABORTED':  # the page cancelled it itself
            self.failed_requests.append(f'{request.method} {request.url} failed')

    def _console(self, message: Any) -> None:
        # The browser's line for a failed load names no address; the response and
        # request-failed handlers have it, and classify it.
        if message.type == 'error' and not message.text.startswith('Failed to load resource'):
            self.console_errors.append(message.text)

    def _response(self, response: Any) -> None:
        line = f'{response.request.method} {response.url} {response.status}'
        if response.status == STUB_GAP_STATUS or self._stub_raised(response):
            self.stub_gaps.append(line)
        elif response.status >= 400:
            self.failed_requests.append(line)

    def _stub_raised(self, response: Any) -> bool:
        if response.status < 500 or self.stub is None:
            return False
        prefix = f'{response.request.method} {response.url}: '
        return any(e.startswith(prefix) for e in self.stub.handler_errors)

    def failures(self) -> list[str]:
        return [f'console: {m}' for m in self.console_errors] + [
            f'request: {r}' for r in self.failed_requests
        ]


@contextlib.contextmanager
def serve_app(preset: str | None) -> Iterator[str]:
    """The URL of the built app: `preset`, `E2E_APP_URL`, or a build served by `vite preview`."""
    url = preset or os.environ.get('E2E_APP_URL')
    if url:
        yield url.rstrip('/')
        return
    server = states.load('harness.server')
    build = subprocess.run(
        ['npm', 'run', 'build'],
        cwd=server.ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if build.returncode != 0:
        raise RuntimeError(f'npm run build failed:\n{build.stdout}\n{build.stderr}')
    port = server._free_port()
    proc = subprocess.Popen(
        ['npx', 'vite', 'preview', '--port', str(port), '--strictPort'],
        cwd=server.ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    base = f'http://localhost:{port}'
    try:
        server._wait_for_server(base, proc)
        yield base
    finally:
        server._stop_group(proc)


def parse_args(description: str, argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('out', type=Path, help='output folder')
    parser.add_argument('--route', help='only views whose id or path contains this text')
    parser.add_argument('--app-url', help='a running `vite preview` (default: build and serve)')
    return parser.parse_args(argv)


def run_audit(
    name: str,
    analyse: Analyse,
    argv: list[str] | None = None,
    *,
    fail_on_log: bool = True,
    views: list[Any] | None = None,
    widths: tuple[int, ...] = WIDTHS,
) -> int:
    """Open every selected view state at every width, picture it, run `analyse`, write `<name>.json`.

    `analyse(session)` returns a dict with a `failures` list. Returns the exit code:
    1 when any failure, an uncovered route or a state that would not open was recorded.
    """
    args = parse_args(__doc__ or name, argv)
    views = views if views is not None else states.all_views()
    selected = states.select(views, args.route)
    uncovered = [] if args.route else states.uncovered_routes(views)
    results: list[dict[str, Any]] = []
    with serve_app(args.app_url) as app_url, sync_playwright() as pw:
        browser = pw.chromium.launch(args=['--use-gl=angle', '--use-angle=gl-egl'])
        results.extend(
            _audit_one(browser, app_url, view, state, width, args.out, analyse, fail_on_log)
            for view in selected
            for state in view.states
            for width in widths
        )
        browser.close()
    failures = sum(len(r['failures']) for r in results) + len(uncovered)
    gaps = len({g for r in results for g in r.get('stub_gaps', [])})
    args.out.mkdir(parents=True, exist_ok=True)
    report = {'results': results, 'uncovered_routes': uncovered}
    (args.out / f'{name}.json').write_text(json.dumps(report, indent=2))
    sys.stdout.write(
        f'{name}: {len(results)} view states, {failures} failures, {gaps} stub gaps -> {args.out}\n'
    )
    return 1 if failures else 0


def audit_context(browser: Any, width: int) -> Any:
    """A browser context at `width`; the clipboard is allowed so that "Copy" buttons work."""
    return browser.new_context(
        viewport={'width': width, 'height': VIEWPORT_HEIGHT},
        permissions=['clipboard-read', 'clipboard-write'],
    )


class Session:
    """One view state open on a page of its own; `reopen` starts it again on a fresh page."""

    def __init__(self, browser: Any, app_url: str, view: Any, state: Any, width: int) -> None:
        self.browser, self.app_url, self.view, self.state, self.width = (
            browser,
            app_url,
            view,
            state,
            width,
        )
        self.context: Any = None
        self.page: Any = None
        self.stub: Any = None
        self.log: Any = None
        self.stub_gaps: list[str] = []  # of the pages this session has already closed

    def reopen(self) -> None:
        """Open the state on a fresh page; one retry, since a busy server sometimes drops a first
        navigation and that must not cost a whole view its results."""
        if self.log is not None:
            self.stub_gaps += self.log.stub_gaps
        for attempt in range(OPEN_ATTEMPTS):
            try:
                self._open()
                return
            except PlaywrightError:
                if attempt == OPEN_ATTEMPTS - 1:
                    raise

    def _open(self) -> None:
        self.close()
        self.context = audit_context(self.browser, self.width)
        self.page = self.context.new_page()
        self.page.set_default_timeout(NAV_TIMEOUT_MS)
        self.log = PageLog(self.page)
        self.stub = states.open_state(self.page, self.app_url, self.view, self.state)
        self.log.stub = self.stub

    def close(self) -> None:
        if self.context is not None:
            self.context.close()
            self.context = None


Analyse = Callable[[Session], dict[str, Any]]


def _audit_one(
    browser: Any,
    app_url: str,
    view: Any,
    state: Any,
    width: int,
    out: Path,
    analyse: Analyse,
    fail_on_log: bool,
) -> dict[str, Any]:
    entry: dict[str, Any] = {'view': view.id, 'state': state.name, 'width': width, 'failures': []}
    session = Session(browser, app_url, view, state, width)
    try:
        session.reopen()
        folder = out / view.id
        folder.mkdir(parents=True, exist_ok=True)
        picture = folder / f'{state.name}-{width}.png'
        session.page.screenshot(path=str(picture), full_page=True)
        entry['picture'] = str(picture.relative_to(out))
        entry.update(analyse(session))
        if fail_on_log and not state.quiet:
            entry['failures'] += session.log.failures()
        entry['console_errors'] = session.log.console_errors
        entry['failed_requests'] = session.log.failed_requests
        entry['stub_gaps'] = sorted(set(session.stub_gaps + session.log.stub_gaps))
    except (PlaywrightError, AssertionError) as exc:
        entry['failures'].append(f'could not open: {type(exc).__name__}: {str(exc)[:300]}')
    finally:
        session.close()
    return entry


def analyse_controls(session: Session) -> dict[str, Any]:
    data = inspect_page(session.page)
    return {**data, 'failures': control_failures(data, session.width)}


def main(argv: list[str] | None = None, views: list[Any] | None = None) -> int:
    return run_audit('controls', analyse_controls, argv, views=views)


if __name__ == '__main__':
    sys.exit(main())
