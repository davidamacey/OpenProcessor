#!/usr/bin/env python3
"""Docs-site screenshot capture — against a REAL Cropwright instance.

Captures full-page screenshots for the `<Screenshot>` slots in docs-site/docs/cropwright/**, at 1600px and 800px
wide, from a live Cropwright instance pointed at a real OpenProcessor
backend.

**Public sample data only.** This script does not stub anything — it
drives whatever backend the target Cropwright instance is actually
talking to. That backend MUST hold only public sample data (COCO
val2017 via `make sample-coco`, Open Images plates via `make
sample-plates`, both in the OpenProcessor checkout). NEVER point this at
a real deployment: its imagery, class names and counts are not public,
and a screenshot captured from one must never be committed. See
docs-site/docs/cropwright/developer-guide/screenshots.md.

This replaces the old stub-backed version (which rendered synthetic SVG
tiles against a fake `/curation/*` backend) — the docs site now wants
screenshots that show the actual app against actual (public) data, not a
fixture-driven mock.

Usage:
    npm run test:e2e   # once, to provision e2e/.venv with Playwright
    e2e/.venv/bin/python frontend/scripts/capture_docs_screenshots.py \\
        --base-url http://localhost:<port-of-a-public-data-instance>
    # or: OP_CROPWRIGHT_URL=... e2e/.venv/bin/python frontend/scripts/capture_docs_screenshots.py
    # or, from the repo root: make docs-screenshots OP_CROPWRIGHT_URL=...

The capture is read-only: every non-GET/HEAD request is aborted, so a
screenshot pass can never write to the backend it points at.

Against an install that requires sign-in, set OP_LIVE_OWNER_EMAIL and OP_LIVE_OWNER_PASSWORD_FILE
(a path; or OP_LIVE_SESSION_FILE), as for every live tool (frontend/e2e/fixtures/live_auth.py): the
pages open signed in and the script's own calls are signed in. SSL_CERT_FILE names the authority of an
install that serves https with its own.

Besides the routes it captures a set of STATE slots (a dialog opened, a crop
selected, a pack test run) with scripted navigation — see STATES in
docs_screenshots/registry.py. A
state only ever opens and looks: nothing is saved, submitted or confirmed.
STATE_NEEDS there says which data each state reads; `--needs` captures the states
of the needs a backend meets and lists the others as not captured. A page refused
by the public-data guard fails the run.

Read-only guard: GET/HEAD pass; every other request is aborted EXCEPT the
small explicit allow-list in READ_ONLY_CALLS (docs_screenshots/guard.py; calls the UI makes only to
render a report/dialog, each of which writes nothing server-side). Keep
docs-site/docs/cropwright/developer-guide/screenshots.md's list in step with it.

The route list is NOT hardcoded here: it is read from
frontend/scripts/screenshot_routes.json. Add a route there, or a state to
STATES in docs_screenshots/registry.py, when a doc page gains a new <Screenshot> slot. The full guide
(data rule, fixtures, `make docs-screenshots`) is docs-site/docs/developer-guide/screenshots.mdx.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import urllib.error
from pathlib import Path

from docs_screenshots import public_data, seed, signin
from docs_screenshots.ctx import (
    IMPORT_PROJECT,
    MAIN_PROJECT,
    SEEDED_PROJECTS,
    Ctx,
    _settle,
    api_get,
)
from docs_screenshots.guard import (
    BlockedRequestError,
    ErrorPageShownError,
    read_only,
    refuse_error_page,
)
from docs_screenshots.registry import NEEDS, SEEDED_STATES, STATE_HEIGHT, STATE_NEEDS, STATES
from playwright.sync_api import sync_playwright


REPO_ROOT = Path(__file__).resolve().parent.parent
ROUTES_FILE = REPO_ROOT / 'scripts' / 'screenshot_routes.json'
OUT_DIR = REPO_ROOT.parent / 'docs-site' / 'static' / 'img' / 'screenshots' / 'cropwright'

WIDTHS = (1600, 800)
VIEWPORT_HEIGHT = 1000


def load_routes() -> list[dict]:
    if not ROUTES_FILE.exists():
        sys.exit(f'missing route list: {ROUTES_FILE}')
    return json.loads(ROUTES_FILE.read_text())


def scoped_route(route: str, project: str | None) -> str:
    """Bare per-project paths get the `/p/<project>` prefix; `/projects*` is global."""
    if project is None or route.startswith('/projects'):
        return route
    return f'/p/{project}{route}'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--base-url',
        default=os.environ.get('OP_CROPWRIGHT_URL'),
        required='OP_CROPWRIGHT_URL' not in os.environ,
        help='Base URL of a Cropwright instance pointed at a PUBLIC-sample-data '
        'OpenProcessor backend only. Never a real deployment.',
    )
    parser.add_argument(
        '--project',
        default=os.environ.get('OP_CROPWRIGHT_PROJECT'),
        help='Project slug holding the public sample data. Without it bare routes '
        'redirect to the default project.',
    )
    parser.add_argument(
        '--public-projects',
        default=os.environ.get('OP_CROPWRIGHT_PUBLIC_PROJECTS'),
        help='Required. Comma-separated slugs of every project on the backend that is public. '
        '--project must be one of them, and the pages that list all projects are refused '
        'while the backend holds any project outside this list.',
    )
    parser.add_argument(
        '--import-project',
        default=IMPORT_PROJECT,
        help="Project the dataset-import and lock states read (default: the seeded stack's).",
    )
    parser.add_argument(
        '--needs',
        nargs='+',
        choices=sorted(NEEDS),
        help='Capture only the states whose need is named (docs_screenshots/registry.py); every '
        'other state is listed as not captured. Routes are not states: see --skip-routes.',
    )
    parser.add_argument('--out', type=Path, default=OUT_DIR)
    parser.add_argument(
        '--only',
        nargs='*',
        default=None,
        help='Capture only these route/state `name`s, for a quick re-run.',
    )
    parser.add_argument(
        '--seeded',
        action='store_true',
        help='Seed an isolated, empty stack (docker/test/compose.docs-shots.yml) with its own public '
        'projects, then capture exactly the SEEDED_STATES. Needs --container; --project and '
        '--public-projects are set for you.',
    )
    parser.add_argument(
        '--container',
        help="--seeded: name of the stack's API container (the detection worker runs in it)",
    )
    parser.add_argument(
        '--ml-container',
        help='--seeded: name of a container of the stack that runs the ML image (the results '
        'seeder draws its charts there)',
    )
    parser.add_argument(
        '--widths',
        nargs='*',
        type=int,
        default=list(WIDTHS),
        help='Viewport widths for the route captures (states are always 1600).',
    )
    parser.add_argument(
        '--skip-routes', action='store_true', help='Capture only the scripted states.'
    )
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.seeded:
        if not args.container:
            sys.exit("--seeded needs --container <the stack's API container>")
        if not args.ml_container:
            sys.exit('--seeded needs --ml-container <a container of the ML image>')
        if args.skip_routes:
            sys.exit('--seeded captures only states; drop --skip-routes')
        if args.needs:
            sys.exit('--seeded captures the SEEDED_STATES; drop --needs')
        args.project = MAIN_PROJECT
        args.public_projects = ','.join(('default', *SEEDED_PROJECTS))
        args.skip_routes = True
        print('Seeding the isolated stack...')
        try:
            seed.seed(args.base_url, args.container, args.ml_container)
        except seed.SeedError as e:
            sys.exit(str(e))
    base = args.base_url.rstrip('/')
    try:
        cookies = signin.live_auth.session_cookies(base)
    except signin.live_auth.LiveAuthError as e:
        sys.exit(str(e))
    if not cookies and os.environ.get('OP_API_KEY'):
        sys.exit(signin.LOGIN_NEEDED)

    def new_page(browser, width: int, height: int, blocked: list[str]):
        page = browser.new_page(
            viewport={'width': width, 'height': height},
            storage_state={'cookies': cookies, 'origins': []},
        )
        page.route('**/*', lambda route: read_only(route, blocked))
        return page

    try:
        allowed = public_data.parse_allowlist(args.public_projects)
        public_data.require_allowlisted_project(args.project, allowed)
    except ValueError as e:
        sys.exit(str(e))

    routes = [] if args.skip_routes else load_routes()
    states = (
        {k: v for k, v in STATES.items() if k in SEEDED_STATES} if args.seeded else dict(STATES)
    )
    if args.needs:
        for name in [n for n in states if STATE_NEEDS[n] not in args.needs]:
            need = STATE_NEEDS[name]
            print(f'  not captured: {name} needs {need}: {NEEDS[need]}')
            del states[name]
    if args.only:
        routes = [r for r in routes if r['name'] in args.only]
        states = {k: v for k, v in states.items() if k in args.only}
        if not routes and not states:
            sys.exit(f'no matching routes or states for --only {args.only}')

    if any(STATE_NEEDS[name] == 'import' for name in states):
        try:
            public_data.require_allowlisted_project(args.import_project, allowed)
        except ValueError as e:
            sys.exit(f'--import-project: {e}')
    try:
        listing = api_get(args.base_url, '/curation/projects?include_archived=true')
    except urllib.error.HTTPError as e:
        if e.code != 401:
            raise
        sys.exit(signin.LOGIN_NEEDED)
    failed: list[str] = []
    refused = public_data.listing_pages_to_refuse(
        [r['name'] for r in routes if r['route'].startswith('/projects')]
        + [r['name'] for r in routes]
        + list(states),
        listing,
        allowed,
    )
    if refused:
        foreign = public_data.foreign_projects(listing, allowed)
        print(
            f'  refusing pages that list every project ({sorted(set(refused))}): the backend also '
            f'holds {foreign}, outside the public allowlist.'
        )
        failed += sorted(set(refused))
        routes = [
            r for r in routes if r['name'] not in refused and not r['route'].startswith('/projects')
        ]
        states = {k: v for k, v in states.items() if k not in refused}

    args.out.mkdir(parents=True, exist_ok=True)

    print(f'Capturing against {args.base_url} — confirm this is a PUBLIC-sample-data instance.')

    def capture(browser, name: str, width: int, height: int, show) -> None:
        """One picture of what `show(page)` opens (a locator it returns is the crop). A failure is
        reported and the next picture still runs: it is never faked."""
        blocked: list[str] = []
        page = new_page(browser, width, height, blocked)
        try:
            clip = show(page)
            refuse_error_page(page)
            if blocked:
                raise BlockedRequestError(f'the page sent {sorted(set(blocked))}')
            out_path = args.out / f'{name}-{width}.png'
            if clip is not None:
                clip.screenshot(path=str(out_path))
            else:
                page.screenshot(path=str(out_path))
            print(f'  wrote {out_path}')
        except (Exception, SystemExit) as e:  # a fixture write exits
            reason: BaseException = e
            if not isinstance(e, ErrorPageShownError):
                try:  # a wait that timed out on an error page: name the page, not the wait
                    refuse_error_page(page)
                except ErrorPageShownError as shown:
                    reason = shown
            if name not in failed:
                failed.append(name)
            print(f'  FAILED {name} @ {width}px: {type(reason).__name__}: {str(reason)[:300]}')
        page.close()

    def show_route(page, route: dict) -> None:
        url = base + scoped_route(route['route'], args.project)
        page.goto(url, wait_until='domcontentloaded', timeout=30_000)
        page.wait_for_selector(route['wait_for'], timeout=10_000)
        _settle(page)

    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=['--disable-gpu', *signin.ca_trust.chromium_trust_args(os.environ, base)]
        )
        try:
            for route in routes:
                for width in args.widths:
                    capture(
                        browser,
                        route['name'],
                        width,
                        VIEWPORT_HEIGHT,
                        functools.partial(show_route, route=route),
                    )
            ctx = Ctx(args.base_url, args.project or '', args.import_project, frozenset(allowed))
            for name, fn in states.items():
                height = STATE_HEIGHT.get(name, VIEWPORT_HEIGHT)
                capture(browser, name, 1600, height, lambda page, fn=fn: fn(page, ctx))
        finally:
            browser.close()
    if failed:
        print(f'\nFAILED: {failed}')
        return 1

    print(
        '\nDone. Review every PNG for leaked hostnames/paths before committing, '
        'then commit under docs-site/static/img/screenshots/cropwright/.'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
