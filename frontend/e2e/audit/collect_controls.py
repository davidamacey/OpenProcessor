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
from dataclasses import dataclass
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
MAIN_ACT_PX = 44  # a primary or submit button on a phone-width screen
MAX_CAPTURE_PX = 8000  # the tallest picture of a scroll container
IMAGE_WAIT_MS = 5000
FOCUS_TABS = 4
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
    let r = wrap.width * wrap.height > own.width * own.height ? wrap : own;
    const cs = getComputedStyle(el);
    // A link that is most of a list row is pressed as the whole row, not as its line of text.
    const row = el.tagName === 'A' ? el.closest('li, tr, [role=listitem]') : null;
    const rowBlock = !!row && text(row).length > 0 && text(el).length >= text(row).length * 0.5;
    if (rowBlock) r = row.getBoundingClientRect();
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
      inline_link: el.tagName === 'A' && cs.display === 'inline' && !rowBlock,
      main_act: el.classList.contains('btn-primary') || el.classList.contains('btn-danger')
        || (el.tagName === 'BUTTON' && el.getAttribute('type') === 'submit'),
      hover_only: !el.checkVisibility({ opacityProperty: true }),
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


FOCUS_REVEAL_WAIT_MS = 600
"""How long a control hidden at rest may take to show after focus (a CSS opacity transition)."""


def inspect_page(page: Any) -> dict[str, Any]:
    """What the page's controls look like and sound like; no judgment."""
    data: dict[str, Any] = page.evaluate(INSPECT_JS)
    _clear_focus_revealed(page, data['controls'])
    return data


def _clear_focus_revealed(page: Any, controls: list[dict[str, Any]]) -> None:
    """A control hidden at rest that shows on keyboard focus is reachable without a mouse, so it
    is not hover-only. One control of each kind is focused (a grid repeats the same check on every
    tile) and the answer holds for the others of that kind."""
    revealed: dict[str, bool] = {}
    for control in controls:
        if not control['hover_only']:
            continue
        kind = control['element']
        if kind not in revealed:
            revealed[kind] = _shows_on_focus(page, control['audit_id'])
        if revealed[kind]:
            control['hover_only'] = False


def _shows_on_focus(page: Any, audit_id: int) -> bool:
    target = page.locator(f'[data-audit-id="{audit_id}"]')
    try:
        target.focus(timeout=FOCUS_REVEAL_WAIT_MS)
        page.wait_for_function(
            '(id) => document.querySelector(`[data-audit-id="${id}"]`)'
            '.checkVisibility({ opacityProperty: true })',
            arg=audit_id,
            timeout=FOCUS_REVEAL_WAIT_MS,
        )
    except PlaywrightError:
        return False
    finally:
        page.evaluate('() => document.activeElement && document.activeElement.blur()')
    return True


SCROLL_EXTRA_JS = """
() => Math.max(0, ...[...document.querySelectorAll('body *')].filter((el) => {
  const cs = getComputedStyle(el);
  return (cs.overflowY === 'auto' || cs.overflowY === 'scroll') && el.clientHeight > 200;
}).map((el) => el.scrollHeight - el.clientHeight));
"""


def settle_images(page: Any) -> None:
    """Wait until every picture on the page has loaded or failed, so a shot never shows a
    thumbnail or avatar half way in. A picture that never settles is shot as it is."""
    with contextlib.suppress(PlaywrightError):
        page.wait_for_function(
            '() => [...document.images].every((i) => i.complete)', timeout=IMAGE_WAIT_MS
        )


def capture_whole(page: Any, path: Path) -> None:
    """Picture the page with its scroll containers shown in full: the app scrolls inside its own
    box, so a plain full-page shot ends at the window. The window is made as tall as the longest
    scroller needs, then put back."""
    size = page.viewport_size
    extra = int(page.evaluate(SCROLL_EXTRA_JS))
    grown = extra > 0
    if grown:
        page.set_viewport_size(
            {'width': size['width'], 'height': min(size['height'] + extra, MAX_CAPTURE_PX)}
        )
    settle_images(page)
    page.screenshot(path=str(path), full_page=True)
    if grown:
        page.set_viewport_size(size)


def capture_focus(page: Any, path: Path) -> str | None:
    """Tab to the first control that shows a keyboard focus ring and picture the window; the
    control's description, or None when no control took focus."""
    for _ in range(FOCUS_TABS):
        page.keyboard.press('Tab')
        described = page.evaluate(
            """() => {
              const el = document.activeElement;
              if (!el || el === document.body || !el.matches(':focus-visible')) return null;
              const id = el.getAttribute('data-testid') || el.id || '';
              return `${el.tagName.toLowerCase()}${id ? `[${id}]` : ''}: ${(el.innerText || el.getAttribute('aria-label') || '').trim().slice(0, 40)}`;
            }"""
        )
        if described:
            page.screenshot(path=str(path))
            return described
    return None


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
        if c.get('hover_only'):
            found.append(f'{where} ({c["name"]}): visible only on hover')
        if width <= NARROW and c.get('main_act') and min(c['width'], c['height']) < MAIN_ACT_PX:
            found.append(
                f'{where} ({c["name"]}): main act {c["width"]}x{c["height"]} px under '
                f'{MAIN_ACT_PX} at {width} px'
            )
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
    light: bool = False,
) -> int:
    """Open every selected view state at every width, picture it, run `analyse`, write `<name>.json`.

    `analyse(session)` returns a dict with a `failures` list. Returns the exit code:
    1 when any failure, an uncovered route or a state that would not open was recorded. With
    `light`, each state is also pictured once with the browser asking for a light colour scheme
    (the widest width only; a picture, no analysis), and the first state of each view gets one
    picture with a control focused.
    """
    args = parse_args(__doc__ or name, argv)
    views = views if views is not None else states.all_views()
    selected = states.select(views, args.route)
    uncovered = [] if args.route else states.uncovered_routes(views)
    results: list[dict[str, Any]] = []
    with serve_app(args.app_url) as app_url, sync_playwright() as pw:
        browser = pw.chromium.launch(args=['--use-gl=angle', '--use-angle=gl-egl'])
        for view in selected:
            for state in view.states:
                for width in widths:
                    shot = Shot(
                        width, focus=light and width == widths[0] and state is view.states[0]
                    )
                    results.append(
                        _audit_one(
                            browser, app_url, view, state, shot, args.out, analyse, fail_on_log
                        )
                    )
                if light:
                    results.append(
                        _audit_one(
                            browser,
                            app_url,
                            view,
                            state,
                            Shot(widths[0], 'light'),
                            args.out,
                            None,
                            False,
                        )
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


def audit_context(browser: Any, width: int, scheme: str = 'dark') -> Any:
    """A browser context at `width`; the clipboard is allowed so that "Copy" buttons work."""
    return browser.new_context(
        viewport={'width': width, 'height': VIEWPORT_HEIGHT},
        permissions=['clipboard-read', 'clipboard-write'],
        color_scheme=scheme,
    )


@dataclass(frozen=True)
class Shot:
    """How one view state is pictured: at `width`, under a colour `scheme`, and whether the
    focus-ring picture is taken as well."""

    width: int
    scheme: str = 'dark'
    focus: bool = False

    @property
    def suffix(self) -> str:
        return f'{self.width}' + ('' if self.scheme == 'dark' else f'-{self.scheme}')


class Session:
    """One view state open on a page of its own; `reopen` starts it again on a fresh page."""

    def __init__(
        self, browser: Any, app_url: str, view: Any, state: Any, width: int, scheme: str = 'dark'
    ) -> None:
        self.browser, self.app_url, self.view, self.state, self.width = (
            browser,
            app_url,
            view,
            state,
            width,
        )
        self.scheme = scheme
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
        self.context = audit_context(self.browser, self.width, self.scheme)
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
    shot: Shot,
    out: Path,
    analyse: Analyse | None,
    fail_on_log: bool,
) -> dict[str, Any]:
    width = shot.width
    entry: dict[str, Any] = {
        'view': view.id,
        'state': state.name,
        'width': width,
        'scheme': shot.scheme,
        'failures': [],
    }
    session = Session(browser, app_url, view, state, width, shot.scheme)
    try:
        session.reopen()
        folder = out / view.id
        folder.mkdir(parents=True, exist_ok=True)
        picture = folder / f'{state.name}-{shot.suffix}.png'
        capture_whole(session.page, picture)
        entry['picture'] = str(picture.relative_to(out))
        if analyse is not None:
            entry.update(analyse(session))
        if fail_on_log and not state.quiet:
            entry['failures'] += session.log.failures()
        if shot.focus:
            focus_picture = folder / f'{state.name}-{width}-focus.png'
            focused = capture_focus(session.page, focus_picture)
            entry['focus'] = (
                {'picture': str(focus_picture.relative_to(out)), 'control': focused}
                if focused
                else None
            )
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
    return run_audit('controls', analyse_controls, argv, views=views, light=True)


if __name__ == '__main__':
    sys.exit(main())
