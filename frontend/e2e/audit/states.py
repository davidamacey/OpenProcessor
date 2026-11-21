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


def _viewer_views() -> list[View]:
    """The photo viewer (lane L-F1b), on `library/viewer_stub.py`."""
    data = _load('library.stub_data')
    viewer = _load('library.viewer_stub')
    photo = f'{data.LIBRARY_URL}/photo/{data.photo_id("2024-12", 3)}'
    image = '[data-testid=viewer-image]'

    def full(stub: Any) -> None:
        viewer.serve_viewer(stub)

    def faces(stub: Any) -> None:
        v = viewer.serve_viewer(stub)
        v.faces[data.photo_id('2024-12', 3)] = [
            {'face_id': 'f1', 'box': [0.1, 0.2, 0.3, 0.5], 'person_id': 'per-1', 'name': 'Ana'},
            {'face_id': 'f2', 'box': [0.6, 0.2, 0.8, 0.5], 'person_id': None, 'name': None},
        ]

    def held(*, fail: bool) -> Serve:
        # Only the photo's own read waits or fails, so the viewer's frame shows its skeleton or
        # its failure.
        def run(stub: Any) -> None:
            full(stub)

            def handle(route: Any) -> None:
                if fail:
                    route.fulfill(
                        status=500,
                        content_type='application/json',
                        body='{"detail": "This photo could not be read. Try again in a moment."}',
                    )

            stub.page.route(re.compile(r'/library/photos/[^/?]+(\?.*)?$'), handle)

        return run

    def show_faces(page: Any) -> None:
        page.get_by_test_id('viewer-faces').click()
        page.get_by_test_id('face-box').first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def info_open(page: Any) -> None:
        # The panel is a column beside the picture at desktop width and closed at 430 px.
        if page.viewport_size['width'] < 768:
            page.get_by_test_id('viewer-info-toggle').click()
        page.get_by_test_id('info-panel').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def dialog(button: str, wait: str, then: Reveal | None = None) -> Reveal:
        """Opens the edit dialog behind `button` of the info panel and waits for `wait`."""

        def run(page: Any) -> None:
            if page.viewport_size['width'] < 768:
                page.get_by_test_id('viewer-info-toggle').click()
            page.get_by_test_id(button).click()
            page.get_by_test_id('edit-dialog').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)
            if then is not None:
                then(page)
            page.locator(wait).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

        return run

    def refuse(route_re: str, sentence: str) -> Serve:
        def run(stub: Any) -> None:
            full(stub)
            stub.on('POST', route_re, (422, {'detail': sentence}))

        return run

    def refuse_read(route_re: str, sentence: str) -> Serve:
        def run(stub: Any) -> None:
            full(stub)
            stub.on('GET', route_re, (500, {'detail': sentence}))

        return run

    def hold(route_re: str) -> Serve:
        def run(stub: Any) -> None:
            full(stub)
            stub.page.route(re.compile(route_re), lambda _route: None)

        return run

    def no_change(page: Any) -> None:
        page.get_by_label('Hours').fill('0')

    def bad_position(page: Any) -> None:
        page.get_by_test_id('location-input').fill('95, 10')

    def add_keyword(page: Any) -> None:
        field = page.get_by_test_id('keyword-input')
        field.fill('Family/Birthdays')
        field.press('Enter')

    time_dialog = dialog('edit-time', '[data-testid=edit-sample]')
    place_dialog = dialog('edit-place', '[data-testid=edit-sample]')
    keyword_dialog = dialog('edit-keywords', '[data-testid=keywords-current]')

    def uploaded(page: Any) -> None:
        page.get_by_test_id('gpx-track').first.check()

    def gpx_empty(stub: Any) -> None:
        full(stub)
        stub.on(
            'GET',
            r'/library/tracks(\?|$)',
            {
                'next_cursor': None,
                'total': 0,
                'total_capped': False,
                'total_unknown': False,
                'tracks': [],
            },
        )

    def text_form(page: Any) -> None:
        if page.viewport_size['width'] < 768:
            page.get_by_test_id('viewer-info-toggle').click()
        page.get_by_test_id('text-edit').click()
        page.get_by_test_id('text-form').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def send_open(page: Any) -> None:
        page.get_by_test_id('select-month').first.click()
        page.get_by_test_id('library-bulk-bar').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)
        page.get_by_test_id('bulk-more').click()
        page.get_by_test_id('bulk-send').click()
        page.get_by_test_id('send-dialog').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def send_ready(page: Any) -> None:
        send_open(page)
        page.get_by_test_id('send-counts').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def send_sent(page: Any) -> None:
        send_ready(page)
        page.get_by_test_id('send-apply').click()
        page.get_by_test_id('send-done').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def send_new(page: Any) -> None:
        send_open(page)
        page.get_by_role('radio', name='A new project').click()
        page.get_by_test_id('send-new-name').fill('Street signs')
        page.get_by_test_id('send-counts').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def sends(stub: Any) -> None:
        viewer.serve_sends(stub)

    def sends_none(stub: Any) -> None:
        viewer.serve_sends(stub)
        # A deployment with only the library: nothing to send to yet.
        stub.on(
            'GET',
            rf'^{data.API_PREFIX}/projects$',
            _load('fixtures.wire').projects_response(
                data.API_PREFIX, [data.library_project()], default_slug=data.LIBRARY_SLUG
            ),
        )

    def sends_refused(stub: Any) -> None:
        viewer.serve_sends(stub)
        stub.on(
            'POST', r'/library/send_to_project$', (409, {'detail': 'That project is archived.'})
        )

    def sends_held(stub: Any) -> None:
        viewer.serve_sends(stub)
        stub.page.route(re.compile(r'/library/send_to_project$'), lambda _route: None)

    def sends_left_out(stub: Any) -> None:
        viewer.serve_sends(stub).left_out = 5

    return [
        View(
            'library-photo',
            photo,
            (
                State('full', full, image),
                State('loading', held(fail=False), '[data-testid=viewer-loading]'),
                State('failed', held(fail=True), '[data-testid=error-state]'),
            ),
        ),
        View('library-photo-faces', photo, (State('full', faces, image, show_faces),)),
        View('library-photo-info', photo, (State('full', full, image, info_open),)),
        View(
            'library-photo-capture-time',
            photo,
            (
                State('full', full, image, time_dialog),
                State(
                    'empty',
                    full,
                    image,
                    dialog('edit-time', '[data-testid=edit-preview-idle]', no_change),
                ),
                State(
                    'loading',
                    hold(r'/library/media/capture_time$'),
                    image,
                    dialog('edit-time', '[data-testid=edit-preview-loading]'),
                ),
                State(
                    'failed',
                    refuse(
                        r'/library/media/capture_time$', 'Some of these photos are in the Trash.'
                    ),
                    image,
                    dialog('edit-time', '[data-testid=edit-error]'),
                ),
            ),
        ),
        View(
            'library-photo-location',
            photo,
            (
                State('full', full, image, place_dialog),
                State(
                    'empty',
                    full,
                    image,
                    dialog('edit-place', '[data-testid=location-help]', bad_position),
                ),
                State(
                    'failed',
                    refuse(r'/library/media/location$', 'This library does not keep positions.'),
                    image,
                    dialog('edit-place', '[data-testid=edit-error]'),
                ),
            ),
        ),
        View(
            'library-photo-keywords',
            photo,
            (
                State(
                    'full',
                    full,
                    image,
                    dialog('edit-keywords', '[data-testid=edit-sample]', add_keyword),
                ),
                State('empty', full, image, keyword_dialog),
            ),
        ),
        View(
            'library-photo-gpx',
            photo,
            (
                State(
                    'full', full, image, dialog('edit-gpx', '[data-testid=edit-sample]', uploaded)
                ),
                State('empty', gpx_empty, image, dialog('edit-gpx', '[data-testid=gpx-empty]')),
                State(
                    'loading',
                    hold(r'/library/tracks(\?|$)'),
                    image,
                    dialog('edit-gpx', '[data-testid=gpx-loading]'),
                ),
                State(
                    'failed',
                    refuse_read(r'/library/tracks(\?|$)', 'The tracks could not be read.'),
                    image,
                    dialog('edit-gpx', '[data-testid=error-state]'),
                ),
            ),
        ),
        View('library-photo-text', photo, (State('full', full, image, text_form),)),
        View(
            'library-send-to-project',
            data.LIBRARY_URL,
            (
                State('full', sends, '[data-testid=photo-tile]', send_ready),
                State('empty', sends_none, '[data-testid=photo-tile]', send_open),
                State(
                    'loading',
                    sends_held,
                    '[data-testid=photo-tile]',
                    send_open,
                ),
                State('failed', sends_refused, '[data-testid=photo-tile]', send_open),
            ),
        ),
        View(
            'library-send-to-project-new',
            data.LIBRARY_URL,
            (State('full', sends, '[data-testid=photo-tile]', send_new),),
        ),
        View(
            'library-send-to-project-sent',
            data.LIBRARY_URL,
            (State('full', sends, '[data-testid=photo-tile]', send_sent),),
        ),
        View(
            'library-send-to-project-left-out',
            data.LIBRARY_URL,
            (State('full', sends_left_out, '[data-testid=photo-tile]', send_ready),),
        ),
    ]


# Frontend lanes append here: View(id, path, (State('full', serve, ready), ...)).
EXTRA_VIEWS: list[View] = [*_library_views()]
EXTRA_VIEWS.extend(_viewer_views())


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
