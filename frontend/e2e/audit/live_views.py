"""Live mode of the UX audit scripts: the same three scripts against a running deployment.

`collect_controls.py`, `press_controls.py` and `collect_words.py` take `--live --app-url URL`. No stub
answers anything: the app is the deployment's own Cropwright, the owner signs in as
`fixtures/live_auth.py` says (`OP_LIVE_OWNER_EMAIL` with `OP_LIVE_OWNER_PASSWORD_FILE`, or a ready session
in `OP_LIVE_SESSION_FILE`), and the views are the app's routes with ids read from the deployment's own API
(`fixtures/live_routes.py`: library routes on a library project, the rest on a workspace project; see
there for `OP_CROPWRIGHT_LIVE_LIBRARY_PROJECT` and `OP_CROPWRIGHT_LIVE_PROJECT`).

Nothing is written to the deployment. Every request under the API prefix that is not a GET or HEAD
(or a POST the generated contract marks `x-op-read-only`, a preview or a preflight) is answered
with a served 403 refusal in the browser before it leaves, and listed in the page's `blocked_writes`. So a destructive
control is pressed only as far as its dialog: the press opens it, Escape cancels it, and a button that
would act at once has its write refused and is recorded as `writes_blocked`, not as a failure.
"""

from __future__ import annotations

import base64
import contextlib
import functools
import importlib
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit

from playwright.sync_api import Error as PlaywrightError


if TYPE_CHECKING:
    import re


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
live_auth = importlib.import_module('fixtures.live_auth')
live_page = importlib.import_module('fixtures.live_page')
live_routes = importlib.import_module('fixtures.live_routes')
read_only_posts = importlib.import_module('fixtures.read_only_posts')
states = importlib.import_module('states')

API_PREFIX = live_routes.API_PREFIX
# What reading the deployment can raise besides a network or parse error: a half-set login, a
# project the sweep needs and the deployment does not serve.
RESOLVE_ERRORS = (live_auth.LiveAuthError, live_routes.LiveRoutesError)


def no_stub(_stub: Any) -> None:
    """The `serve` of a live state: there is nothing to serve, the deployment answers."""


def views_of(routes: list[Any]) -> list[Any]:
    """One view of one state for each route that has an address and shows a screen of its own (a
    redirect has none; the sweep checks where it lands)."""
    return [
        states.View(r.slug, r.path, (states.State('full', no_stub),))
        for r in routes
        if r.resolved and not r.redirects_to
    ]


PHOTO_ROUTE = '/p/[project]/library/photo/[photoId]'
MIDDLE_PHOTO_ROUTE = f'{PHOTO_ROUTE} middle'
MIDDLE_PHOTO_READ = 25  # photos of the newest month read to find one with a photo each side


def middle_photo_route(routes: list[Any], api: Callable[[str], Any]) -> Any | None:
    """The viewer opened on a photo in the middle of the newest month, so Previous and Next are
    both on: the first photo (the route table's) has no Previous. None when the photo route has no
    address; an unresolved, non-required route (a note) when the month holds under three photos."""
    first = next((r for r in routes if r.pattern == PHOTO_ROUTE and r.resolved), None)
    if first is None:
        return None
    prefix = next(
        p['prefix']
        for p in api(f'{API_PREFIX}/projects?limit=200')['projects']
        if p['slug'] == first.project
    )
    buckets = api(f'{prefix}/library/timeline/buckets?granularity=month').get('buckets') or []
    month = next((b['key'] for b in buckets if b.get('count', 0) > 0), None)
    photos = []
    if month is not None:
        sub = f'/library/timeline/photos?bucket={quote(str(month), safe="")}&limit={MIDDLE_PHOTO_READ}'
        photos = api(f'{prefix}{sub}').get('photos') or []
    if len(photos) < 3:
        reason = 'the newest month holds fewer than three photos, so none has both neighbors'
        return live_routes.LiveRoute(MIDDLE_PHOTO_ROUTE, None, False, reason, '', first.project)
    image_id = quote(str(photos[len(photos) // 2]['image_id']), safe='')
    path = f'/p/{first.project}/library/photo/{image_id}'
    return live_routes.LiveRoute(MIDDLE_PHOTO_ROUTE, path, project=first.project)


def resolve(app_url: str) -> list[Any]:
    """Every route of the app against the deployment at `app_url`, and the viewer's middle photo."""
    routes: list[Any] = live_routes.resolve_live(app_url)
    middle = middle_photo_route(
        routes, lambda path: live_routes.http_get_json(app_url, path, dict(os.environ))
    )
    return routes if middle is None else [*routes, middle]


def failures_of(routes: list[Any]) -> list[str]:
    """Routes that must be audited and have no address."""
    return live_routes.unresolved_failures(routes)  # type: ignore[no-any-return]


@functools.cache
def guard_patterns() -> tuple[re.Pattern[str], ...]:
    """The read-only POSTs of the contract and its visitor handshakes, read once: parsing the 3 MB
    spec for every page of a press run cost tens of milliseconds a time."""
    return tuple(
        read_only_posts.load_read_only_post_patterns()
        + read_only_posts.load_visitor_session_post_patterns()
    )


@functools.cache
def telemetry_patterns() -> tuple[re.Pattern[str], ...]:
    """The contract's beacons (`x-op-telemetry`): answered 204 here, never sent to the backend."""
    return tuple(read_only_posts.load_telemetry_post_patterns())


def guard_live_page(page: Any, app_url: str, log: Any) -> None:
    """Refuse every write under the API prefix before it leaves the browser (each is listed in
    `log.blocked_writes`) and carry the owner's session cookie. The rule is the live tier's
    `guarded_page` (one list of read-only POSTs, from the contract).

    This is the browser's own Fetch domain (Chrome DevTools Protocol), not `page.route`: Playwright
    turns the HTTP cache off for a page with a route (its docs for
    `page.route`: "Enabling routing disables http cache"), so every press that left the screen
    opened it again with the whole bundle and every thumbnail fetched, parsed and decoded from
    scratch. A request waits for the answer below, so a write that is not judged does not leave:
    the guard fails closed. The session cookie is bound to the app's own address."""
    patterns = guard_patterns()
    beacons = telemetry_patterns()
    token = live_auth.session_cookie(app_url)
    if token is not None:
        page.context.add_cookies(
            [
                {
                    'name': live_auth.SESSION_COOKIE,
                    'value': token,
                    'domain': urlsplit(app_url).hostname or 'localhost',
                    'path': '/',
                    'secure': True,
                    'httpOnly': True,
                    'sameSite': 'Lax',
                }
            ]
        )
    cdp = page.context.new_cdp_session(page)

    def judge(event: dict[str, Any]) -> None:
        request = event['request']
        path = urlsplit(request['url']).path
        beacon = f'{API_PREFIX}/' in path and read_only_posts.is_telemetry_request(
            request['method'], path, beacons
        )
        writes = (
            f'{API_PREFIX}/' in path
            and not beacon
            and not read_only_posts.is_allowed_request(request['method'], path, patterns)
        )
        with contextlib.suppress(PlaywrightError):  # the page closed while the request waited
            if beacon:
                cdp.send(
                    'Fetch.fulfillRequest',
                    {'requestId': event['requestId'], 'responseCode': 204},
                )
            elif writes:
                log.blocked_writes.append(f'{request["method"]} {request["url"]}')
                cdp.send(
                    'Fetch.fulfillRequest',
                    {
                        'requestId': event['requestId'],
                        'responseCode': read_only_posts.REFUSED_STATUS,
                        'responseHeaders': [
                            {'name': 'content-type', 'value': 'application/json'},
                            {'name': read_only_posts.REFUSED_HEADER, 'value': '1'},
                        ],
                        'body': base64.b64encode(
                            read_only_posts.refused_write_body().encode()
                        ).decode(),
                    },
                )
            else:
                cdp.send('Fetch.continueRequest', {'requestId': event['requestId']})

    cdp.on('Fetch.requestPaused', judge)
    cdp.send(
        'Fetch.enable',
        {
            'patterns': [{'urlPattern': '*', 'requestStage': 'Request'}],
        },
    )


def open_live(page: Any, app_url: str, view: Any, log: Any) -> None:
    """Open `view` on the deployment: guard writes, navigate, wait for the screen to show its
    content and, as far as it will, to finish loading. A screen that never mounts raises, which the
    audit records as a view that would not open."""
    guard_live_page(page, app_url, log)
    started = time.monotonic()
    page.goto(f'{app_url}{view.path}', wait_until='domcontentloaded')
    log.open_ms['goto'] = round((time.monotonic() - started) * 1000)
    live_page.wait_for_screen(page, log.open_ms)


def is_refused_write(response: Any) -> bool:
    """Whether a response is the guard's own refusal of a write rather than the server's answer."""
    return read_only_posts.REFUSED_HEADER in response.headers
