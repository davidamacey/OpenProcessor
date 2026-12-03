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
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import baseline
import calendar_views
import confirm_views
import exclusions_views
import export_views
import identity_text_views
import memories_views
import people_settings_views
import project_views
import stacks_views
import things_views
import today_views
import trash_views
import video_views


E2E_DIR = Path(__file__).resolve().parents[1]
ROUTES_DIR = E2E_DIR.parent / 'src' / 'routes'


def load(module: str) -> Any:
    """Import a harness, fixture or stubbed-test module by name; they live beside this package."""
    for directory in (E2E_DIR, E2E_DIR / 'stubbed'):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    return importlib.import_module(module)


STATE_NAMES = ('full', 'empty', 'loading', 'failed', 'many')
# The viewer's info panel sits beside the photo from this width (PhotoViewer's `infoBeside`).
VIEWER_INFO_BESIDE_PX = 1024
# States whose failed requests are the point of the picture.
QUIET_STATES = frozenset({'loading', 'failed'})
# `full` pages of the axe list that show a failure on purpose (a source file that is missing).
_SHOWS_FAILURE = frozenset({'cluster-detail-source-missing', 'review-source-missing'})
STEP_TIMEOUT_MS = 15_000
SETTLE_MS = 800

# Requests the app makes on every route before it shows anything; a loading or failed state keeps
# them answering so the page itself mounts.
_BOOTSTRAP = re.compile(
    r'/projects$|/health$|/map(\?|$)|(thumbnail|region_thumbnail|preview|/source)(/|$|\?)'
)
# Routes that only redirect; they show no screen of their own.
_REDIRECT_ONLY = frozenset({'/', '/[...legacy]', '/p/[project]'})

Serve = Callable[[Any], None]
Reveal = Callable[[Any], None]


@dataclass(frozen=True)
class State:
    name: str
    serve: Serve
    ready: str | None = None  # selector proving the data loaded; None: settle for a moment
    reveal: Reveal | None = None  # opens a panel or dialog the state shows
    expects_failures: bool = False  # the view shows a failed read or file on purpose
    # The statuses the stub answers on purpose for a refusal the screen words (a 409 the person is
    # told about); any other failed request still fails the state.
    refusals: tuple[int, ...] = ()

    @property
    def quiet(self) -> bool:
        """Failed requests and console errors are expected here and are not failures."""
        return self.name in QUIET_STATES or self.expects_failures


@dataclass(frozen=True)
class View:
    id: str
    path: str
    states: tuple[State, ...]

    def state(self, name: str) -> State | None:
        return next((s for s in self.states if s.name == name), None)


# What a failed list read says when a state names no sentence of its own: a cause and a next step,
# as the backend's served errors do.
LIST_FAILED = 'The list could not be read. Try again in a moment.'


def _hold_api(stub: Any, *, fail: bool, only: str | None = None, detail: str = LIST_FAILED) -> None:
    """Every data request but the bootstrap ones waits forever (`loading`) or answers 500 with
    `detail`. With `only`, just the reads whose path matches it do, the bootstrap ones too: the
    screen whose own bootstrap read is the data (the project list) is held on it."""
    body = json.dumps({'detail': detail})
    pattern = re.compile(only) if only else None

    def handle(route: Any) -> None:
        path = urlparse(route.request.url).path
        if (pattern.search(path) is None) if pattern else _BOOTSTRAP.search(path):
            route.fallback()
        elif fail:
            route.fulfill(status=500, content_type='application/json', body=body)

    stub.page.route(f'**{stub.api_prefix}/**', handle)


def degraded(
    serve: Serve, *, fail: bool, only: str | None = None, detail: str = LIST_FAILED
) -> Serve:
    def run(stub: Any) -> None:
        serve(stub)
        _hold_api(stub, fail=fail, only=only, detail=detail)

    return run


# Screens whose own data is a bootstrap read: `loading` and `failed` hold that read (view id: path).
_HELD_READS = {'projects': r'/projects$'}


def _from_axe_pages() -> list[View]:
    PAGES = load('test_a11y_axe').PAGES

    views = []
    for entry in PAGES:
        view_id, path, serve, ready = entry[:4]
        reveal = entry[4] if len(entry) > 4 else None
        states = [State('full', serve, ready, reveal, view_id in _SHOWS_FAILURE)]
        if reveal is None:
            only = _HELD_READS.get(view_id)
            states += [
                State('loading', degraded(serve, fail=False, only=only)),
                State('failed', degraded(serve, fail=True, only=only)),
            ]
        views.append(View(view_id, path, tuple(states)))
    return views


def _override_images(stub: Any, body: dict) -> None:
    stub.on('GET', r'/images(\?|$)', (200, body))


def _gallery_states() -> tuple[State, ...]:
    serve = load('test_gallery_view').serve
    contract = load('fixtures.contract')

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
    serve_clusters = load('test_a11y_axe').serve_clusters
    cluster_list = load('fixtures.contract').cluster_list

    def empty(stub: Any) -> None:
        serve_clusters(stub)
        stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
        stub.on('GET', r'/clusters(\?|$)', cluster_list())

    return (State('empty', empty),)


def _library_views() -> list[View]:
    """The library shell and the Photos timeline (lane L-F1a), on `library/stub_data.py`."""
    data = load('library.stub_data')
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
            'library-no-such-page',
            f'{data.LIBRARY_URL}/no-such-page',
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
    data = load('library.stub_data')
    viewer = load('library.viewer_stub')
    photo = f'{data.LIBRARY_URL}/photo/{data.photo_id("2024-12", 3)}'
    first_photo = f'{data.LIBRARY_URL}/photo/{data.photo_id("2024-12", 0)}'
    image = '[data-testid=viewer-image]'

    def full(stub: Any) -> None:
        viewer.serve_viewer(stub)

    def faces_of(*, grouped: bool) -> Serve:
        # Faces the library has grouped carry a `person_id`; those found but not yet grouped do not.
        def run(stub: Any) -> None:
            v = viewer.serve_viewer(stub)
            v.faces[data.photo_id('2024-12', 3)] = [
                {
                    'face_id': 'f1',
                    'box': [0.1, 0.2, 0.3, 0.5],
                    'person_id': 'person-000',
                    'name': 'Ana',
                },
                {
                    'face_id': 'f2',
                    'box': [0.6, 0.2, 0.8, 0.5],
                    'person_id': 'person-001' if grouped else None,
                    'name': None,
                },
            ]

        return run

    faces = faces_of(grouped=True)
    ungrouped_face = faces_of(grouped=False)

    def more_menu(page: Any) -> None:
        # The zoom steps live in this menu below md, where the toolbar hides them.
        page.get_by_test_id('viewer-more').click()
        page.get_by_role('menu').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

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
        # The panel is a column beside the picture from 1024 px and a closed drawer below it.
        if page.viewport_size['width'] < VIEWER_INFO_BESIDE_PX:
            page.get_by_test_id('viewer-info-toggle').click()
        page.get_by_test_id('info-panel').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def dialog(button: str, wait: str, then: Reveal | None = None) -> Reveal:
        """Opens the edit dialog behind `button` of the info panel and waits for `wait`."""

        def run(page: Any) -> None:
            if page.viewport_size['width'] < VIEWER_INFO_BESIDE_PX:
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
        if page.viewport_size['width'] < VIEWER_INFO_BESIDE_PX:
            page.get_by_test_id('viewer-info-toggle').click()
        page.get_by_test_id('text-edit').click()
        page.get_by_test_id('text-form').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def send_open(page: Any) -> None:
        page.get_by_test_id('select-month').first.click()
        page.get_by_test_id('library-bulk-bar').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)
        page.get_by_test_id('bulk-more').click()
        page.get_by_test_id('bulk-send').click()
        page.get_by_test_id('send-dialog').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def send_refused_open(page: Any) -> None:
        # The refusal is the picture: wait for the served sentence, not for the count skeleton.
        send_open(page)
        page.get_by_test_id('send-error').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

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
            load('fixtures.wire').projects_response(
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
        # The first photo has no Previous: the arrow is off, and the viewer must still draw whole.
        View(
            'library-photo-first',
            first_photo,
            (State('full', full, '[data-testid=viewer-previous][aria-disabled=true]'),),
        ),
        View('library-photo-faces', photo, (State('full', faces, image, show_faces),)),
        View(
            'library-photo-ungrouped-face',
            photo,
            (State('full', ungrouped_face, image, show_faces),),
        ),
        View('library-photo-more', photo, (State('full', full, image, more_menu),)),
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
                    refusals=(422,),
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
                    refusals=(422,),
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
                State('failed', sends_refused, '[data-testid=photo-tile]', send_refused_open),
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


def _metadata_report_views() -> list[View]:
    """The metadata report (lane L-F0), on `library/stub_data.py`."""
    data = load('library.stub_data')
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
    links = load('test_library_project_links')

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
    data = load('library.people_stub')
    base = '/p/holiday/library/people'
    ana = f'{base}/person-000'

    def served(stub: Any, **kw: Any) -> Any:
        # A photo on a person's page opens the viewer, so its reads are served too; the people
        # screens' own reads go on top, since both serve the same library.
        load('library.viewer_stub').serve_viewer(stub)
        return data.serve_people(stub, **kw)

    def serve(**kw: Any) -> Serve:
        return lambda stub: served(stub, **kw)

    def degraded(pattern: str, *, fail: bool, subject: str, **kw: Any) -> Serve:
        """Only the reads matching `pattern` wait forever or answer 500, so the shell mounts and
        the screen's own skeleton or failure shows."""

        def run(stub: Any) -> None:
            served(stub, **kw)

            def handle(route: Any) -> None:
                if not re.search(pattern, urlparse(route.request.url).path):
                    route.fallback()
                elif fail:
                    route.fulfill(
                        status=500,
                        content_type='application/json',
                        body=json.dumps(
                            {'detail': f'{subject} could not be read. Try again in a moment.'}
                        ),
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
                    degraded(r'/library/people$', fail=False, subject='The people'),
                    ready('people-loading'),
                ),
                State(
                    'failed', degraded(r'/library/people$', fail=True, subject='The people'), failed
                ),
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
                State(
                    'loading', degraded(r'/people/person-000$', fail=False, subject='This person')
                ),
                State(
                    'failed',
                    degraded(r'/people/person-000$', fail=True, subject='This person'),
                    failed,
                ),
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
                    degraded(r'/people/person-000/faces$', fail=False, subject='The faces'),
                    ready('faces-loading'),
                ),
                State(
                    'failed',
                    degraded(r'/people/person-000/faces$', fail=True, subject='The faces'),
                    failed,
                ),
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
                    degraded(
                        r'/people/person-000/suggestions$', fail=False, subject='The suggestions'
                    ),
                    ready('review-loading'),
                ),
                State(
                    'failed',
                    degraded(
                        r'/people/person-000/suggestions$', fail=True, subject='The suggestions'
                    ),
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
        load('library.viewer_stub').serve_viewer(stub)
        data.serve_people(stub).person('Ana').photo_count = 0

    return run


def _collection_views() -> list[View]:
    """Albums, smart albums and the rule builder, keywords, Recently added, Duplicates, Hidden,
    Archived and Trash (lane L-F2), on `library/collections_stub.py`."""
    library_dir = str(E2E_DIR / 'stubbed' / 'library')
    if library_dir not in sys.path:
        sys.path.insert(0, library_dir)
    stub_mod = load('collections_stub')
    url = load('library.stub_data').LIBRARY_URL
    tile = '[data-testid=photo-tile]'

    def serve(**kw: Any) -> Serve:
        return lambda stub: stub_mod.serve_collections(stub, **kw)

    def held(reads: str, *, fail: bool, subject: str, serve_with: Serve | None = None) -> Serve:
        # Only the reads matching `reads` wait or fail, so the shell mounts and the screen's
        # own skeleton or failure shows.
        def run(stub: Any) -> None:
            (serve_with or serve())(stub)

            def handle(route: Any) -> None:
                if fail:
                    route.fulfill(
                        status=500,
                        content_type='application/json',
                        body=json.dumps(
                            {'detail': f'{subject} could not be read. Try again in a moment.'}
                        ),
                    )

            stub.page.route(re.compile(reads), handle)

        return run

    def emptied(attr: str | None = None, **kw: Any) -> Serve:
        def run(stub: Any) -> None:
            c = stub_mod.serve_collections(stub, **kw)
            if attr:
                getattr(c, attr).clear()

        return run

    def many(attr: str, make: Callable[[int], dict[str, Any]], n: int) -> Serve:
        def run(stub: Any) -> None:
            c = stub_mod.serve_collections(stub)
            setattr(c, attr, [make(i) for i in range(n)])

        return run

    def states(
        ready: str,
        empty_ready: str,
        loading_ready: str,
        reads: str,
        *,
        subject: str,
        empty: Serve,
        full: Serve | None = None,
        many_state: State | None = None,
    ) -> tuple[State, ...]:
        base = full or serve()
        return (
            State('full', base, ready),
            State('empty', empty, empty_ready),
            State(
                'loading', held(reads, fail=False, subject=subject, serve_with=base), loading_ready
            ),
            State(
                'failed',
                held(reads, fail=True, subject=subject, serve_with=base),
                '[data-testid=error-state]',
            ),
            *([many_state] if many_state else []),
        )

    # Only the API's reads: the page's own address must still load.
    API_READS = r'/curation/projects/[^/]+'
    timeline = API_READS + r'/library/timeline/'
    empty_state = '[data-testid=empty-state]'
    photo_list = {'loading_ready': '[data-testid=timeline-loading]', 'reads': timeline}

    def photo_states(**kw: Any) -> tuple[State, ...]:
        return states(
            tile,
            empty_state,
            subject='The photos',
            empty=emptied(total=0),
            many_state=State('many', serve(total=20_000, n_months=40, capped=True), tile),
            **photo_list,
            **kw,
        )

    def key(i: int) -> dict[str, Any]:
        return stub_mod.keyword(f'k-{i}', f'Keyword {i}', None, f'Keyword {i}', i * 7)

    def album(i: int) -> dict[str, Any]:
        return stub_mod.album(f'a-{i}', f'Album number {i}', i * 3)

    def smart_new_failed(stub: Any) -> None:
        stub_mod.serve_collections(stub)
        stub.on('GET', r'/library/rules/schema$', (500, {'detail': 'The rules could not be read.'}))

    def nested_rule(page: Any) -> None:
        page.get_by_test_id('add-group').first.click()
        page.get_by_test_id('add-test').first.click()

    def pinned_on(page: Any) -> None:
        pin = page.get_by_test_id('smart-album-pinned')
        pin.click()
        page.locator('[data-testid=smart-album-pinned][aria-pressed=true]').wait_for(
            state='visible', timeout=STEP_TIMEOUT_MS
        )

    def selecting_trash(page: Any) -> None:
        page.get_by_test_id('trash-photo').first.click()
        page.get_by_test_id('restore').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    grid = '[data-testid=collections-grid]'
    grid_loading = '[data-testid=collections-loading]'

    def trash_capped(stub: Any) -> None:
        c = stub_mod.serve_collections(stub, capped=True)
        c.trash[:] = [stub_mod.trash_tile(i, 30 - i % 30) for i in range(300)]

    trash_many = State(
        'many',
        trash_capped,
        '[data-testid=trash-grid]',
    )
    dup = stub_mod.serve_duplicates

    return [
        View(
            'library-albums',
            f'{url}/albums',
            states(
                grid,
                empty_state,
                grid_loading,
                API_READS + r'/library/albums(\?|$)',
                subject='The albums',
                empty=emptied('albums'),
                many_state=State('many', many('albums', album, 80), grid),
            ),
        ),
        View(
            'library-album',
            f'{url}/albums/a-portugal',
            photo_states(),
        ),
        View('library-favourites', f'{url}/albums/favourites', photo_states()),
        View(
            'library-smart-albums',
            f'{url}/smart-albums',
            states(
                grid,
                empty_state,
                grid_loading,
                API_READS + r'/library/smart_albums(\?|$)',
                subject='The smart albums',
                empty=emptied('smart_albums'),
            ),
        ),
        View('library-smart-album', f'{url}/smart-albums/s-summer', photo_states()),
        View(
            'library-smart-album-new',
            f'{url}/smart-albums/new',
            (
                State('full', serve(), '[data-testid=rule-condition]'),
                State(
                    'loading',
                    held(API_READS + r'/library/rules/schema', fail=False, subject='The rules'),
                    '[data-testid=rule-loading]',
                ),
                State('failed', smart_new_failed, '[data-testid=error-state]'),
            ),
        ),
        View(
            'library-smart-album-pin',
            f'{url}/smart-albums/new',
            (
                State('full', serve(), '[data-testid=smart-album-pinned][aria-pressed=false]'),
                State(
                    'on',
                    serve(),
                    '[data-testid=smart-album-pinned]',
                    pinned_on,
                ),
            ),
        ),
        View(
            'library-smart-album-nested',
            f'{url}/smart-albums/new',
            (State('full', serve(), '[data-testid=rule-condition]', nested_rule),),
        ),
        View(
            'library-smart-album-edit',
            f'{url}/smart-albums/s-summer?edit',
            (State('full', serve(), '[data-testid=preview-count]'),),
        ),
        View(
            'library-keywords',
            f'{url}/keywords',
            states(
                '[data-testid=keyword-tree]',
                empty_state,
                '[data-testid=keywords-loading]',
                API_READS + r'/library/keywords(\?|$)',
                subject='The keywords',
                empty=emptied('keywords'),
                many_state=State('many', many('keywords', key, 120), '[data-testid=keyword-tree]'),
            ),
        ),
        View(
            'library-keyword-photos',
            f'{url}/keywords?keyword=Travel%2FPortugal',
            photo_states(),
        ),
        View('library-recent', f'{url}/recent', photo_states()),
        View('library-hidden', f'{url}/hidden', photo_states()),
        View('library-archived', f'{url}/archived', photo_states()),
        View(
            'library-trash',
            f'{url}/trash',
            states(
                '[data-testid=trash-grid]',
                empty_state,
                '[data-testid=trash-loading]',
                API_READS + r'/library/trash(\?|$)',
                subject='The trash',
                empty=emptied('trash'),
                many_state=trash_many,
            ),
        ),
        View(
            'library-trash-selecting',
            f'{url}/trash',
            (State('full', serve(), '[data-testid=trash-grid]', selecting_trash),),
        ),
        View(
            'library-duplicates',
            f'{url}/duplicates',
            (
                State('full', dup, '[data-testid=duplicate-groups]'),
                State('empty', lambda stub: dup(stub, groups=[]), empty_state),
                State(
                    'loading',
                    degraded(dup, fail=False),
                    '[data-testid=duplicates-loading]',
                ),
                State(
                    'failed',
                    degraded(
                        dup,
                        fail=True,
                        detail='The duplicate groups could not be read. Try again in a moment.',
                    ),
                    '[data-testid=error-state]',
                ),
            ),
        ),
    ]


def _places_search_views() -> list[View]:
    """Places, the map, the tracks, one track and Search (lane L-F3), on
    `library/stub_places_search.py`."""
    data = load('library.stub_data')
    stubs = load('library.stub_places_search')
    places = f'{data.LIBRARY_URL}/places'
    search = f'{data.LIBRARY_URL}/search'

    def serving(*serves: Serve) -> Serve:
        def run(stub: Any) -> None:
            data.serve_library(stub)
            for serve in serves:
                serve(stub)

        return run

    def held(base: Serve, pattern: str, *, fail: bool) -> Serve:
        # Only the screen's own reads wait or fail, so the shell mounts and the screen's own
        # skeleton or failure shows.
        def run(stub: Any) -> None:
            base(stub)
            stubs.hold(stub, pattern, fail=fail)

        return run

    def empty_page(key: str, **rest: Any) -> Serve:
        body = {'next_cursor': None, 'total': 0, 'total_capped': False, 'total_unknown': False}
        return lambda stub: stub.on('GET', rf'/library/{key}$', {**body, **rest})

    def typing(page: Any) -> None:
        page.get_by_test_id('search-input').fill('por')
        suggestions = page.get_by_role('listbox', name='Suggestions')
        suggestions.get_by_role('option').first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def filters_drawer(page: Any) -> None:
        # The Filters button exists only at 430 px; at desktop width the facets sit beside the results.
        button = page.get_by_test_id('open-facets')
        if button.is_visible():
            button.click()
            page.get_by_test_id('drawer').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    # Every screen of the family answers in every state, so a press that moves to another one
    # (the Places view switch, a card, the sidebar) finds its reads served.
    family = (stubs.serve_places, stubs.serve_map, stubs.serve_tracks, stubs.serve_search)
    everything = serving(*family)
    places_list = '[data-testid=place-card]'
    canvas = '[data-testid=places-map] canvas'

    def many_places(stub: Any) -> None:
        serving(*family, lambda s: stubs.serve_places(s, countries=40))(stub)

    def many_results(stub: Any) -> None:
        serving(*family, lambda s: stubs.serve_search(s, capped=True))(stub)

    def unlocated_map(stub: Any) -> None:
        serving(*family, lambda s: stubs.serve_map(s, located=0))(stub)

    def bare_track(stub: Any) -> None:
        serving(*family, lambda s: stubs.serve_tracks(s, photos=False, points=False))(stub)

    no_places = serving(*family, empty_page('places', level='country', places=[]))
    no_tracks = serving(*family, empty_page('tracks', tracks=[]))

    return [
        View(
            'library-places',
            places,
            (
                State('full', everything, places_list),
                State(
                    'empty',
                    no_places,
                    '[data-testid=empty-state]',
                ),
                State('many', many_places, places_list),
                State(
                    'loading',
                    held(everything, r'/library/places$', fail=False),
                    '[data-testid=places-loading]',
                ),
                State(
                    'failed',
                    held(everything, r'/library/places$', fail=True),
                    '[data-testid=error-state]',
                ),
            ),
        ),
        View(
            'library-places-inside',
            f'{places}?in=country%3APT~Portugal',
            (State('full', everything, places_list),),
        ),
        View(
            'library-places-map',
            f'{places}?view=map',
            (
                State('full', everything, canvas),
                State('empty', unlocated_map, '[data-testid=empty-state]'),
                State(
                    'loading',
                    held(everything, r'/map$', fail=False),
                    '[data-testid=places-map-loading]',
                ),
                State('failed', held(everything, r'/map$', fail=True), '[data-testid=error-state]'),
            ),
        ),
        View(
            'library-places-tracks',
            f'{places}?view=tracks',
            (
                State('full', everything, '[data-testid=track-card]'),
                State('empty', no_tracks, '[data-testid=empty-state]'),
                State(
                    'loading',
                    held(everything, r'/library/tracks$', fail=False),
                    '[data-testid=tracks-loading]',
                ),
                State(
                    'failed',
                    held(everything, r'/library/tracks$', fail=True),
                    '[data-testid=error-state]',
                ),
            ),
        ),
        View(
            'library-track',
            f'{data.LIBRARY_URL}/tracks/{stubs.TRACK_ID}',
            (
                State('full', everything, '[data-testid=track-pin]'),
                State('empty', bare_track, '[data-testid=empty-state]'),
                State(
                    'loading',
                    held(everything, r'/library/tracks/[^/]+$', fail=False),
                    '[data-testid=track-loading]',
                ),
                State(
                    'failed',
                    held(everything, r'/library/tracks/[^/]+$', fail=True),
                    '[data-testid=error-state]',
                ),
            ),
        ),
        View(
            'library-search',
            search,
            (State('empty', everything, '[data-testid=empty-state]'),),
        ),
        View(
            'library-search-results',
            f'{search}?q=beach',
            (
                State('full', everything, '[data-testid=photo-tile]'),
                State('many', many_results, '[data-testid=photo-tile]'),
                State(
                    'loading',
                    held(everything, r'/library/search$', fail=False),
                    '[data-testid=search-loading]',
                ),
                State(
                    'failed',
                    held(everything, r'/library/search$', fail=True),
                    '[data-testid=error-state]',
                ),
            ),
        ),
        View(
            'library-search-filtered',
            f'{search}?q=beach&camera=Canon+EOS+R5&class=car',
            (State('full', everything, '[data-testid=photo-tile]'),),
        ),
        View(
            'library-search-no-match',
            f'{search}?q=nomatch',
            (State('empty', everything, '[data-testid=empty-state]'),),
        ),
        View(
            'library-search-suggesting',
            search,
            (State('full', everything, '[data-testid=empty-state]', typing),),
        ),
        View(
            'library-search-filters',
            f'{search}?q=beach',
            (State('full', everything, '[data-testid=photo-tile]', filters_drawer),),
        ),
    ]


def _bundle_views() -> list[View]:
    """Photos that are several files (lane L-F4), on `library/bundles_stub.py`."""
    data = load('library.stub_data')
    bundles = load('library.bundles_stub')
    image = '[data-testid=viewer-image]'

    def at(i: int) -> str:
        return f'{data.LIBRARY_URL}/photo/{data.photo_id("2024-12", i)}'

    def served(stub: Any) -> None:
        bundles.serve_bundles(stub)

    def playing(page: Any) -> None:
        page.get_by_test_id('motion-player').hover()
        page.get_by_test_id('motion-video').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)
        page.locator('[data-testid=motion-toggle][aria-pressed=true]').wait_for(
            state='visible', timeout=STEP_TIMEOUT_MS
        )

    def unplayable(page: Any) -> None:
        page.get_by_test_id('motion-player').hover()
        page.get_by_test_id('motion-failed').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def original(page: Any) -> None:
        page.get_by_test_id('version-toggle').click()
        page.get_by_text('Show edited').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def info(page: Any) -> None:
        if page.viewport_size['width'] < VIEWER_INFO_BESIDE_PX:
            page.get_by_test_id('viewer-info-toggle').click()
        page.get_by_test_id('member-files').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def files_section(page: Any) -> None:
        # The File section is the last of a long panel, below the first screen.
        info(page)
        page.get_by_test_id('member-files').scroll_into_view_if_needed(timeout=STEP_TIMEOUT_MS)

    return [
        View(
            'library-bundles-timeline',
            data.LIBRARY_URL,
            (State('full', served, '[data-badge=live]'),),
        ),
        View(
            'library-photo-live',
            at(bundles.LIVE),
            (
                State('full', served, image),
                State('playing', served, image, playing),
            ),
        ),
        View(
            'library-photo-live-unplayable',
            at(bundles.BROKEN),
            (State('failed', served, image, unplayable),),
        ),
        View(
            'library-photo-edited',
            at(bundles.EDITED),
            (State('full', served, image), State('original', served, image, original)),
        ),
        View(
            'library-photo-raw',
            at(bundles.RAW),
            (State('full', served, image), State('files', served, image, files_section)),
        ),
        View(
            'library-photo-bundle-files',
            at(bundles.ALL),
            (State('full', served, image, info), State('files', served, image, files_section)),
        ),
        View(
            'library-photo-orphan-file',
            at(bundles.ORPHAN),
            (State('full', served, image, info), State('files', served, image, files_section)),
        ),
    ]


# Frontend lanes append here: View(id, path, (State('full', serve, ready), ...)).
EXTRA_VIEWS: list[View] = [
    *_library_views(),
    *_viewer_views(),
    *_metadata_report_views(),
    *_project_link_views(),
    *_people_views(),
    *_collection_views(),
    *_places_search_views(),
    *_bundle_views(),
]


def all_views() -> list[View]:
    """Every registered view, with the generic and hand-written states merged into one entry."""
    views = _from_axe_pages()
    extra_states = {
        'workspace-gallery': _gallery_states(),
        'workspace-clusters': _cluster_states(),
    }
    merged = [View(v.id, v.path, v.states + extra_states.get(v.id, ())) for v in views]
    return (
        merged
        + EXTRA_VIEWS
        + confirm_views.build()
        + project_views.build()
        + export_views.build()
        + video_views.build()
        + trash_views.build()
        + identity_text_views.build()
        + exclusions_views.build()
        + things_views.build()
        + calendar_views.build()
        + memories_views.build()
        + today_views.build()
        + people_settings_views.build()
        + stacks_views.build()
    )


def select(views: list[View], route_filters: list[str] | None) -> list[View]:
    """The views whose id or path contains any of the filter texts; all of them for no filter."""
    if not route_filters:
        return views
    return [v for v in views if any(f in v.id or f in v.path for f in route_filters)]


def _route_regex(route: str) -> re.Pattern[str]:
    parts = [
        '[^/]+' if p.startswith('[') else re.escape(p) for p in route.strip('/').split('/') if p
    ]
    return re.compile('^/' + '/'.join(parts) + '$')


def app_routes(routes_dir: Path = ROUTES_DIR) -> list[str]:
    """Every route of the app as `/p/[project]/classes`, read from the `+page.svelte` files."""
    return load('fixtures.live_routes').app_routes(routes_dir)  # type: ignore[no-any-return]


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
    load('harness.assets').serve_app_through_harness(page, app_url)
    stub = load('harness.stub').Stub(page)
    baseline.serve_baseline(stub)
    if urlparse(view.path).path.startswith(f'/p/{load("library.stub_data").LIBRARY_SLUG}/'):
        baseline.serve_library_family(stub)
    state.serve(stub)
    page.goto(f'{app_url}{view.path}', timeout=STEP_TIMEOUT_MS)
    if state.ready:
        page.locator(state.ready).first.wait_for(state='visible', timeout=STEP_TIMEOUT_MS)
    else:
        page.wait_for_timeout(SETTLE_MS)
    if state.reveal is not None:
        state.reveal(page)
    if not state.name.endswith('loading'):  # a held read never goes idle
        page.wait_for_load_state('networkidle', timeout=STEP_TIMEOUT_MS)
    return stub
