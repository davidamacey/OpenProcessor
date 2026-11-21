"""The registry of views and their states for the UX audit.

A view is one address of the app; a state is one way it looks: `full` (rows on screen), `empty`,
`loading` (the data requests never answer), `failed` (they answer 500) and `many` (a long list).
Each state carries the stub that shows it, so the three audit scripts can open any of them the
same way. Frontend lanes append their views to `EXTRA_VIEWS` (append-only); a route of the app
with no view here is reported by `uncovered_routes()` and fails the audit.

`full` states are the pages the axe test already renders (`stubbed/test_a11y_axe.PAGES`), so a
page added there is audited here without a second entry.
"""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


E2E_DIR = Path(__file__).resolve().parents[1]
ROUTES_DIR = E2E_DIR.parent / 'src' / 'routes'


def _load(module: str) -> Any:
    """Import a harness, fixture or stubbed-test module by name; they live beside this package."""
    for directory in (E2E_DIR, E2E_DIR / 'stubbed'):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    return importlib.import_module(module)


STATE_NAMES = ('full', 'empty', 'loading', 'failed', 'many')
STEP_TIMEOUT_MS = 15_000
SETTLE_MS = 800

# Requests the app makes on every route before it shows anything; a loading or failed state keeps
# them answering so the page itself mounts.
_BOOTSTRAP = re.compile(
    r'/projects$|/health$|/map(\?|$)|(thumbnail|region_thumbnail|preview|/source)(/|$|\?)'
)
# Routes that only redirect; they show no screen of their own.
_REDIRECT_ONLY = frozenset({'/', '/[...legacy]'})

Serve = Callable[[Any], None]
Reveal = Callable[[Any], None]


@dataclass(frozen=True)
class State:
    name: str
    serve: Serve
    ready: str | None = None  # selector proving the data loaded; None: settle for a moment
    reveal: Reveal | None = None  # opens a panel or dialog the state shows


@dataclass(frozen=True)
class View:
    id: str
    path: str
    states: tuple[State, ...]

    def state(self, name: str) -> State | None:
        return next((s for s in self.states if s.name == name), None)


def _hold_api(stub: Any, *, fail: bool) -> None:
    """Every data request but the bootstrap ones waits forever (`loading`) or answers 500."""

    def handle(route: Any) -> None:
        if _BOOTSTRAP.search(urlparse(route.request.url).path):
            route.fallback()
        elif fail:
            route.fulfill(status=500, content_type='application/json', body='{"detail": "failed"}')

    stub.page.route(f'**{stub.api_prefix}/**', handle)


def _degraded(serve: Serve, *, fail: bool) -> Serve:
    def run(stub: Any) -> None:
        serve(stub)
        _hold_api(stub, fail=fail)

    return run


def _from_axe_pages() -> list[View]:
    PAGES = _load('test_a11y_axe').PAGES

    views = []
    for entry in PAGES:
        view_id, path, serve, ready = entry[:4]
        reveal = entry[4] if len(entry) > 4 else None
        states = [State('full', serve, ready, reveal)]
        if reveal is None:
            states += [
                State('loading', _degraded(serve, fail=False)),
                State('failed', _degraded(serve, fail=True)),
            ]
        views.append(View(view_id, path, tuple(states)))
    return views


def _override_images(stub: Any, body: dict) -> None:
    stub.on('GET', r'/images(\?|$)', (200, body))


def _gallery_states() -> tuple[State, ...]:
    serve = _load('test_gallery_view').serve
    contract = _load('fixtures.contract')

    def empty(stub: Any) -> None:
        serve(stub, [])
        _override_images(stub, contract.image_page())

    def many(stub: Any) -> None:
        serve(stub, [])
        _override_images(
            stub,
            contract.image_page(*(contract.image_card(f'img-{i}') for i in range(60)), total=4000),
        )

    ready = '[data-testid=image-card]'
    return (State('empty', empty), State('many', many, ready))


def _cluster_states() -> tuple[State, ...]:
    serve_clusters = _load('test_a11y_axe').serve_clusters
    cluster_list = _load('fixtures.contract').cluster_list

    def empty(stub: Any) -> None:
        serve_clusters(stub)
        stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
        stub.on('GET', r'/clusters(\?|$)', cluster_list())

    return (State('empty', empty),)


def _library_views() -> list[View]:
    """The library shell and the Photos timeline (lane L-F1a), on `library/stub_data.py`."""
    data = _load('library.stub_data')
    tile = '[data-testid=photo-tile]'

    def full(stub: Any) -> None:
        data.serve_library(stub)

    def empty(stub: Any) -> None:
        data.serve_library(stub, total=0)

    def many(stub: Any) -> None:
        data.serve_library(stub, total=20_000, n_months=40)

    def held(*, fail: bool) -> Serve:
        # Only the timeline's reads wait or fail, so the shell mounts and the screen's own
        # skeleton or failure shows.
        def run(stub: Any) -> None:
            full(stub)

            def handle(route: Any) -> None:
                if fail:
                    route.fulfill(
                        status=500,
                        content_type='application/json',
                        body='{"detail": "The timeline could not be read. Try again in a moment."}',
                    )

            stub.page.route('**/library/timeline/**', handle)

        return run

    def selecting(page: Any) -> None:
        page.get_by_test_id('select-month').first.click()
        page.get_by_test_id('library-bulk-bar').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def not_a_library(stub: Any) -> None:
        stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})

    return [
        View(
            'library-timeline',
            data.LIBRARY_URL,
            (
                State('full', full, tile),
                State('empty', empty, '[data-testid=empty-state]'),
                State('many', many, tile),
                State('loading', held(fail=False), '[data-testid=timeline-loading]'),
                State('failed', held(fail=True), '[data-testid=error-state]'),
            ),
        ),
        View(
            'library-timeline-selecting',
            data.LIBRARY_URL,
            (State('full', full, tile, selecting),),
        ),
        View(
            'library-timeline-filtered',
            f'{data.LIBRARY_URL}?class=widget',
            (
                State('full', full, tile),
                State('empty', empty, '[data-testid=empty-state]'),
            ),
        ),
        View(
            'library-screen-to-come',
            f'{data.LIBRARY_URL}/albums',
            (State('full', full, '[data-testid=empty-state]'),),
        ),
        View(
            'library-on-a-workspace',
            '/p/default/library',
            (State('full', not_a_library, '[data-testid=empty-state]'),),
        ),
    ]


def _metadata_report_views() -> list[View]:
    """The metadata report (lane L-F0), on `library/stub_data.py`."""
    data = _load('library.stub_data')
    ready = '[data-testid=report-stats]'

    def full(stub: Any) -> None:
        data.serve_report(stub)

    def empty(stub: Any) -> None:
        data.serve_report(
            stub,
            data.metadata_report(cameras=0, undated=0, unreadable=0, with_location=0, tracks=0),
        )

    def many(stub: Any) -> None:
        cameras = [data.camera_row(i, serial_suffix=f'{i:04d}') for i in range(60)]
        data.serve_report(stub, data.metadata_report(cameras=0) | {'cameras': cameras})

    def held(*, fail: bool) -> Serve:
        def run(stub: Any) -> None:
            full(stub)

            def handle(route: Any) -> None:
                if fail:
                    route.fulfill(
                        status=500,
                        content_type='application/json',
                        body='{"detail": "The metadata report could not be read. Try again."}',
                    )

            stub.page.route('**/library/metadata/report', handle)

        return run

    return [
        View(
            'library-metadata',
            f'{data.LIBRARY_URL}/metadata',
            (
                State('full', full, ready),
                State('empty', empty, '[data-testid=empty-state]'),
                State('many', many, ready),
                State('loading', held(fail=False), '[data-testid=report-loading]'),
                State('failed', held(fail=True), '[data-testid=error-state]'),
            ),
        ),
    ]


def _project_link_views() -> list[View]:
    """The create dialog, the switcher and the workspace details link (lane L-F5)."""
    links = _load('test_library_project_links')

    by_id = {v[0]: v for v in links.VIEWS}
    create = by_id['create-dialog']
    details = by_id['workspace-details-held']
    return [
        View(
            'create-dialog',
            create[1],
            (
                State('full', create[2], create[3], create[4]),
                State('failed', create[2], create[3], links.refuse_create),
            ),
        ),
        View('switcher', by_id['switcher'][1], (State('full', *by_id['switcher'][2:]),)),
        View(
            'workspace-details-links',
            details[1],
            (
                State('full', details[2], details[3], details[4]),
                State('empty', links.serve_not_held, details[3], links.open_details),
            ),
        ),
    ]


def _people_views() -> list[View]:
    """The people screens (lane L-PF), on `library/people_stub.py`: the People grid, a person's
    page with its photos and faces, the "same person?" review, and their dialogs."""
    data = _load('library.people_stub')
    base = '/p/holiday/library/people'
    ana = f'{base}/person-000'

    def serve(**kw: Any) -> Serve:
        return lambda stub: data.serve_people(stub, **kw)

    def degraded(pattern: str, *, fail: bool, **kw: Any) -> Serve:
        """Only the reads matching `pattern` wait forever or answer 500, so the shell mounts and
        the screen's own skeleton or failure shows."""

        def run(stub: Any) -> None:
            data.serve_people(stub, **kw)

            def handle(route: Any) -> None:
                if not re.search(pattern, urlparse(route.request.url).path):
                    route.fallback()
                elif fail:
                    route.fulfill(
                        status=500,
                        content_type='application/json',
                        body='{"detail": "The people could not be read. Try again in a moment."}',
                    )

            stub.page.route(f'**{stub.api_prefix}/**', handle)

        return run

    def open_menu(page: Any, item: str | None = None) -> None:
        page.get_by_test_id('person-menu').click()
        if item:
            page.get_by_test_id(f'person-menu-{item}').click()
        else:
            page.get_by_role('menu').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def choose_two(page: Any) -> None:
        page.get_by_test_id('people-select').click()
        for name in ('Ana', 'Bruno'):
            page.get_by_role('button', name=f'Select {name}').first.click()
        page.get_by_test_id('people-bulk').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def merge_dialog(page: Any) -> None:
        choose_two(page)
        page.get_by_test_id('people-bulk-merge').click()
        page.get_by_role('dialog').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def rename(page: Any) -> None:
        open_menu(page, 'rename')
        page.get_by_role('dialog').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def forget(page: Any) -> None:
        open_menu(page, 'forget')
        page.get_by_test_id('forget-counts').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def review_all(page: Any) -> None:
        page.get_by_role('radio', name='All at once').click()
        page.get_by_test_id('faces-grid').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def choose_faces(page: Any) -> None:
        for i in range(2):
            page.get_by_test_id('face-tile').nth(i).get_by_role('button').first.click()
        page.get_by_test_id('faces-bar').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    tile, photo, face = 'person-tile', 'photo-tile', 'face-tile'

    def ready(testid: str) -> str:
        return f'[data-testid={testid}]'

    failed = '[data-testid=error-state]'
    empty = '[data-testid=empty-state]'
    return [
        View(
            'library-people',
            base,
            (
                State('full', serve(), ready(tile)),
                State('empty', serve(n_people=0), empty),
                State('many', serve(n_people=400), ready(tile)),
                State(
                    'loading',
                    degraded(r'/library/people$', fail=False),
                    ready('people-loading'),
                ),
                State('failed', degraded(r'/library/people$', fail=True), failed),
            ),
        ),
        View(
            'library-people-choosing',
            base,
            (State('full', serve(), ready(tile), choose_two),),
        ),
        View(
            'library-people-merge',
            base,
            (State('full', serve(), ready(tile), merge_dialog),),
        ),
        View(
            'library-person',
            ana,
            (
                State('full', serve(), ready(photo)),
                State('empty', _no_photos(data), empty),
                State('loading', degraded(r'/people/person-000$', fail=False)),
                State('failed', degraded(r'/people/person-000$', fail=True), failed),
            ),
        ),
        View('library-person-menu', ana, (State('full', serve(), ready(photo), open_menu),)),
        View('library-person-rename', ana, (State('full', serve(), ready(photo), rename),)),
        View(
            'library-person-forget',
            ana,
            (State('full', serve(kept_photos=5), ready(photo), forget),),
        ),
        View(
            'library-person-faces',
            f'{ana}?tab=faces',
            (
                State('full', serve(), ready(face)),
                State('empty', serve(faces_per=0), empty),
                State('many', serve(faces_per=200), ready(face)),
                State(
                    'loading',
                    degraded(r'/people/person-000/faces$', fail=False),
                    ready('faces-loading'),
                ),
                State('failed', degraded(r'/people/person-000/faces$', fail=True), failed),
            ),
        ),
        View(
            'library-person-faces-choosing',
            f'{ana}?tab=faces',
            (State('full', serve(), ready(face), choose_faces),),
        ),
        View(
            'library-person-review',
            f'{ana}/review',
            (
                State('full', serve(), ready('review-yes')),
                State('empty', serve(suggested=0), empty),
                State(
                    'loading',
                    degraded(r'/people/person-000/suggestions$', fail=False),
                    ready('review-loading'),
                ),
                State(
                    'failed',
                    degraded(r'/people/person-000/suggestions$', fail=True),
                    failed,
                ),
            ),
        ),
        View(
            'library-person-review-all',
            f'{ana}/review',
            (State('full', serve(), ready('review-yes'), review_all),),
        ),
    ]


def _no_photos(data: Any) -> Serve:
    def run(stub: Any) -> None:
        data.serve_people(stub).person('Ana').photo_count = 0

    return run


# Frontend lanes append here: View(id, path, (State('full', serve, ready), ...)).
EXTRA_VIEWS: list[View] = [
    *_library_views(),
    *_metadata_report_views(),
    *_project_link_views(),
    *_people_views(),
]


def all_views() -> list[View]:
    """Every registered view, with the generic and hand-written states merged into one entry."""
    views = _from_axe_pages()
    extra_states = {
        'workspace-gallery': _gallery_states(),
        'workspace-clusters': _cluster_states(),
    }
    merged = [View(v.id, v.path, v.states + extra_states.get(v.id, ())) for v in views]
    return merged + EXTRA_VIEWS


def select(views: list[View], route_filter: str | None) -> list[View]:
    """The views whose id or path contains the filter text; all of them for no filter."""
    if not route_filter:
        return views
    return [v for v in views if route_filter in v.id or route_filter in v.path]


def _route_regex(route: str) -> re.Pattern[str]:
    parts = [
        '[^/]+' if p.startswith('[') else re.escape(p) for p in route.strip('/').split('/') if p
    ]
    return re.compile('^/' + '/'.join(parts) + '$')


def app_routes(routes_dir: Path = ROUTES_DIR) -> list[str]:
    """Every route of the app as `/p/[project]/classes`, read from the `+page.svelte` files."""
    found = [
        '/' + page.parent.relative_to(routes_dir).as_posix().removesuffix('.')
        for page in sorted(routes_dir.rglob('+page.svelte'))
    ]
    return [r.removesuffix('/') or '/' for r in found]


def uncovered_routes(views: list[View], routes_dir: Path = ROUTES_DIR) -> list[str]:
    """Routes of the app that no registered view opens (redirect-only routes excluded)."""
    paths = [urlparse(v.path).path for v in views]
    return [
        route
        for route in app_routes(routes_dir)
        if route not in _REDIRECT_ONLY and not any(_route_regex(route).match(p) for p in paths)
    ]


def open_state(page: Any, app_url: str, view: View, state: State) -> Any:
    """Show `state` of `view` on a fresh page and return the stub that serves it."""
    _load('harness.assets').serve_app_through_harness(page, app_url)
    stub = _load('harness.stub').Stub(page)
    state.serve(stub)
    page.goto(f'{app_url}{view.path}', timeout=STEP_TIMEOUT_MS)
    if state.ready:
        page.locator(state.ready).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)
    else:
        page.wait_for_timeout(SETTLE_MS)
    if state.reveal is not None:
        state.reveal(page)
    if state.name != 'loading':
        page.wait_for_load_state('networkidle', timeout=STEP_TIMEOUT_MS)
    return stub
