"""Rows ``compare``, ``restore`` and ``connect`` of the chapter 16 gate (lane EK16).

``compare``: what the server holds against the asset list the simulator's backup script exported.
``restore``: a chapter 11 restore resets every phone once (the chapter's section 5 row "A
restore resets the phones"). ``connect``: the scripted phone makes its own key through the device connect of
``INTERFACE.md`` section 9a, with a PKCE verifier (RFC 7636, S256), and the refusals it must get.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import os
import secrets
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import parse_qs, urlsplit

import httpx

from scripts.bench._phone_api import (
    PhoneHttp,
    albums_view,
    compare_store,
    error_code,
    sync_once,
    timeline_view,
)
from scripts.bench._phone_kit import (
    Kit,
    SetupError,
    new_phone,
    not_measured,
    recorded,
    score,
    timed,
)
from scripts.bench._phone_rows_upload import (
    BATCH_VERIFY,
    KEPT,
    asked,
    file_facts,
    timeline_total,
    upload_base,
)
from scripts.bench._phone_upload import creation_refused


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from scripts.bench._eval_api import Bar

MEMBER_ROLES = ('motion', 'edited', 'recipe')
CHANGED_PHOTOS = 10
ACCOUNT = '/curation/account'
AUTH = '/curation/auth'
CODE_LIFETIME_SECONDS = 300
EXPIRY_MARGIN_SECONDS = 10
DEVICE_NAME = 'EK16 scripted phone'
SESSION_COOKIE = '__Host-op_session'
LOGIN_ENV_DEFAULT = 'OP_EK16_PASSWORD'
STATE_BYTES = 16
VERIFIER_BYTES = 48  # 64 characters of base64url: inside RFC 7636's 43 to 128


# ------------------------------------------------------------------ compare


def assets_of(path: Path) -> list[dict[str, Any]]:
    """The asset list the simulator's backup script exports: ``{"assets": [{ref, role, of, file | image_id, sha256,
    favourite, albums}]}`` (one entry per exported resource; ``role`` is ``original`` or a member role)."""
    return list(json.loads(path.read_text())['assets'])


def sha256_of_response(http: PhoneHttp, path: str) -> str | None:
    """SHA-256 of a library file route's bytes, streamed; ``None`` when the route does not answer 200."""
    digest = hashlib.sha256()
    with http.client.stream('GET', http.library + path) as answer:
        if answer.status_code != httpx.codes.OK:
            return None
        for block in answer.iter_bytes():
            digest.update(block)
    return digest.hexdigest()


def row_compare(kit: Kit, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """Every exported original is kept once, members are the bytes of their role, favourites and albums equal."""
    http = kit.http
    assets_file, device = kit.option('assets'), kit.option('device')
    if not assets_file or not device:
        return [
            not_measured(
                bars,
                'compare_originals_not_kept',
                "needs --assets (the list the simulator's backup script exports) and --device",
            )
        ]
    assets = assets_of(Path(assets_file))
    originals = [a for a in assets if a['role'] == 'original']
    for a in originals:
        a['image_id'] = a.get('image_id') or file_facts(Path(a['file']))['image_id']
    by_ref = {a['ref']: a for a in originals}
    items = [{'ref': a['ref'], 'image_id': a['image_id'], 'sha256': a['sha256']} for a in originals]
    kept, seconds = timed(lambda: asked(http, '/phone/backup/verify', device, items, BATCH_VERIFY))
    unkept = sum(1 for a in originals if kept.get(a['ref']) != KEPT)
    extra = max(timeline_total(http) - int(kit.option('baseline_photos') or 0) - len(originals), 0)
    wrong_members = member_differences(http, assets, by_ref)
    served = timeline_view(http)
    favourites = sum(
        1
        for a in originals
        if bool(served.get(a['image_id'], {}).get('favourite')) != bool(a.get('favourite'))
    )
    out = [
        score(bars, 'compare_originals_not_kept', unkept, len(originals)),
        score(bars, 'compare_extra_photos_held', extra, len(originals)),
        score(bars, 'compare_members_wrong', wrong_members[0], wrong_members[1]),
        score(bars, 'compare_favourites_differ', favourites, len(originals)),
        score(bars, 'compare_album_memberships_differ', *album_differences(http, originals)),
    ]
    if kit.timing:
        out.append(recorded('compare_timing', verify_seconds=seconds, items=len(items)))
    return out


def member_differences(
    http: PhoneHttp, assets: Sequence[Mapping[str, Any]], originals: Mapping[str, Mapping[str, Any]]
) -> tuple[int, int]:
    """Members whose bytes (by role, under their original) are not the exported file's: (wrong, checked)."""
    members = [a for a in assets if a['role'] in MEMBER_ROLES]
    wrong = 0
    for m in members:
        owner = originals[m['of']]
        wrong += (
            sha256_of_response(http, f'/photos/{owner["image_id"]}/files/{m["role"]}')
            != m['sha256']
        )
    return wrong, len(members)


def album_differences(http: PhoneHttp, originals: Sequence[Mapping[str, Any]]) -> tuple[int, int]:
    """Albums by name: the photo ids the server lists against the ids the assets name (symmetric difference)."""
    albums, members = albums_view(http)
    served = {a['title']: set(members[i]) for i, a in albums.items()}
    expected: dict[str, set[str]] = {}
    for a in originals:
        for name in a.get('albums', []):
            expected.setdefault(name, set()).add(a['image_id'])
    names = served.keys() | expected.keys()
    wrong = sum(len(served.get(n, set()) ^ expected.get(n, set())) for n in names)
    return wrong, max(sum(map(len, expected.values())), 1)


# ------------------------------------------------------------------ restore


class RestoreDriver(Protocol):
    """What the ``restore`` row needs of chapter 11's kit: a restore point and the two kinds of restore."""

    def back_up(self) -> Any: ...

    def restore_same_cluster(self, point: Any) -> None: ...

    def restore_fresh_cluster(self) -> None: ...


class Ch11Driver:
    """Chapter 11's evaluation kit (its module ``backup_eval``) behind :class:`RestoreDriver`.

    The names are read from that kit: ``make_ctx`` and ``Stack`` (``backup_eval``), ``back_up``, ``target_id``,
    ``newest_point`` (``backup_eval_rows.context``), ``restore_and_wait``, ``wait_maintenance_off``
    (``backup_eval_rows.rows_restore``). It exists only once chapter 11 is merged; until then the row refuses.
    """

    def __init__(self, options: Mapping[str, Any]) -> None:
        try:
            backup_eval = importlib.import_module('scripts.bench.backup_eval')
            cx = importlib.import_module('scripts.bench.backup_eval_rows.context')
            rows_restore = importlib.import_module('scripts.bench.backup_eval_rows.rows_restore')
            Stack = importlib.import_module('scripts.bench.backup_eval_rows.stack').Stack
        except ImportError as exc:
            raise SetupError(
                "chapter 11's evaluation kit (module backup_eval) is not in this tree"
            ) from exc
        argv = [
            '--compose-project', str(options['compose_project']), '--work', str(options['work']),
            '--op-project', str(options['project']), '--api', str(options['api']), '--row', 'roundtrip',
        ]  # fmt: skip
        for name in options['restore_targets']:
            argv += ['--target', name]
        if options.get('targets_file'):
            argv += ['--targets-file', str(options['targets_file'])]
        if options.get('claim'):
            argv.append('--claim')
        args = backup_eval.build_parser().parse_args(argv)
        stack = Stack(args.compose_project, args.install_dir, args.work)
        stack.ensure_owned(args.claim)
        self.ctx = backup_eval.make_ctx(args, stack)
        self.cx, self.rows = cx, rows_restore
        self.name = args.target[0]

    def back_up(self) -> Any:
        self.cx.back_up(self.ctx, self.name)
        tid = self.cx.target_id(self.ctx, self.name)
        return tid, self.cx.newest_point(self.ctx, tid)

    def restore_same_cluster(self, point: Any) -> None:
        tid, found = point
        self.rows.restore_and_wait(self.ctx, tid, found)

    def restore_fresh_cluster(self) -> None:
        self.ctx.stack.down_with_volumes()
        self.ctx.stack.up()
        self.ctx.stack.cli(
            'backup', 'restore', 'latest', '--offline', '--fresh', '--target', self.name, '--yes',
            timeout=self.ctx.options.restore_seconds,
        )  # fmt: skip
        self.rows.wait_maintenance_off(self.ctx)


MODES = ('same_cluster', 'fresh_cluster')


def restore_cycle(
    kit: Kit, bars: Mapping[str, Bar], driver: RestoreDriver, mode: str
) -> list[dict[str, Any]]:
    """Sync, take a restore point, change the library and sync again, restore the point, then read the feed."""
    http = kit.http
    store, device = new_phone(http)
    sync_once(http, store, device)
    point = driver.back_up()
    victims = list(store.photos())[:CHANGED_PHOTOS]
    http.send(
        'POST', '/photos/trash', json={'selection': {'image_ids': victims}}
    ).raise_for_status()
    sync_once(http, store, device)
    _, restore_seconds = timed(
        lambda: (
            driver.restore_same_cluster(point)
            if mode == 'same_cluster'
            else driver.restore_fresh_cluster()
        )
    )
    first, resync_seconds = timed(lambda: sync_once(http, store, device))
    comparison = compare_store(http, store)
    after = sync_once(http, store, device)
    ok_reset = first.first_type == 'sync.reset.v1' and first.resets == 1 and first.complete
    out = [
        score(bars, 'restore_reset_once', int(ok_reset), 1, mode=mode),
        score(
            bars,
            'restore_resync_differences',
            comparison.differences,
            comparison.compared,
            mode=mode,
        ),
        score(
            bars,
            'restore_next_stream_not_reset',
            int(after.first_type != 'sync.reset.v1' and after.resets == 0),
            1,
            mode=mode,
        ),
    ]
    if kit.timing:
        out.append(
            recorded(
                'restore_timing',
                mode=mode,
                restore_seconds=restore_seconds,
                resync_seconds=resync_seconds,
            )
        )
    return out


def row_restore(
    kit: Kit, bars: Mapping[str, Bar], driver: RestoreDriver | None = None
) -> list[dict[str, Any]]:
    """Both restores of the chapter's row, with chapter 11's kit (``driver`` is a test's stand-in)."""
    out: list[dict[str, Any]] = []
    try:
        use = driver or Ch11Driver({**kit.options, 'work': kit.work.root, 'project': kit.project})
    except (SetupError, KeyError) as exc:
        return [
            not_measured(
                bars, 'restore_reset_once', f"needs chapter 11's kit and --compose-project: {exc}"
            )
        ]
    for mode in MODES:
        out += restore_cycle(kit, bars, use, mode)
    return out


# ------------------------------------------------------------------ connect


def pkce_pair() -> tuple[str, str]:
    """``(code_verifier, code_challenge)``: a random verifier and ``base64url(SHA-256(verifier))`` without padding
    (RFC 7636 section 4.1 and 4.2, method S256)."""
    verifier = secrets.token_urlsafe(VERIFIER_BYTES)
    digest = hashlib.sha256(verifier.encode('ascii')).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b'=').decode('ascii')


def code_from_redirect(redirect: str, state: str) -> str:
    """The one-time ``code`` of ``io.github.davidamacey.cropwright://connect?code=&state=``; the state must match."""
    query = parse_qs(urlsplit(redirect).query)
    if query.get('state') != [state]:
        raise SetupError('the redirect did not return the state it was given')
    return query['code'][0]


class Browser:
    """The person at the web page: a signed-in session with step-up, sending the allowed ``Origin`` (chapter 13's
    CSRF rule), so the kit can ask for a device code the way the Cropwright connect page does."""

    def __init__(
        self,
        base_url: str,
        origin: str,
        email: str,
        password: str,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.client = httpx.Client(
            base_url=base_url, transport=transport, timeout=60.0, headers={'Origin': origin}
        )
        signed = self.client.post(f'{AUTH}/login', json={'email': email, 'password': password})
        signed.raise_for_status()
        self.cookie = {
            SESSION_COOKIE: self.client.cookies.get(SESSION_COOKIE) or _set_cookie(signed)
        }
        self.client.cookies.clear()  # the kit sends the cookie itself: a Secure cookie is not resent over plain http
        self.step_up(password)

    def step_up(self, password: str) -> None:
        """Confirm the password again. Step-up issues a new session token and the old one is dead, so the new one
        is the cookie from here on (a call made with the old one answers 401)."""
        stepped = self.client.post(
            f'{AUTH}/reauth', json={'password': password}, headers=self._cookie()
        )
        stepped.raise_for_status()
        self.cookie[SESSION_COOKIE] = _set_cookie(stepped)

    def _cookie(self) -> dict[str, str]:
        return {'Cookie': '; '.join(f'{k}={v}' for k, v in self.cookie.items())}

    def device_code(self, project: str, challenge: str, state: str) -> str:
        answer = self.client.post(
            f'{ACCOUNT}/devices/connect',
            json={
                'device_name': DEVICE_NAME,
                'platform': 'ios',
                'challenge': challenge,
                'state': state,
                'project': project,
            },
            headers=self._cookie(),
        )
        answer.raise_for_status()
        return code_from_redirect(answer.json()['redirect'], state)

    def keys_named(self, name: str) -> int:
        answer = self.client.get(f'{ACCOUNT}/api_keys', headers=self._cookie())
        answer.raise_for_status()
        body = answer.json()
        rows = body.get('keys') or body.get('items') or []
        return sum(1 for k in rows if k.get('name') == name)

    def revoke(self, key_id: str) -> int:
        return self.client.delete(
            f'{ACCOUNT}/api_keys/{key_id}', headers=self._cookie()
        ).status_code


def _set_cookie(response: httpx.Response) -> str:
    for header in response.headers.get_list('set-cookie'):
        if header.startswith(f'{SESSION_COOKIE}='):
            return header.split(';', 1)[0].split('=', 1)[1]
    raise SetupError(f'the sign-in answer set no {SESSION_COOKIE} cookie')


def exchange(client: httpx.Client, code: str, verifier: str) -> httpx.Response:
    return client.post(f'{AUTH}/device/token', json={'code': code, 'code_verifier': verifier})


def row_connect(
    kit: Kit,
    bars: Mapping[str, Bar],
    browser: Browser | None = None,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    """Make a device key through the browser flow; the refusals are one 401; a revoked key is refused everywhere."""
    email, origin = kit.option('email'), kit.option('origin')
    password = os.environ.get(kit.option('password_env') or LOGIN_ENV_DEFAULT, '')
    if browser is None and not (email and origin and password):
        return [
            not_measured(
                bars,
                'connect_key_made_once',
                'needs --email, --origin and the password in the env var named by --password-env',
            )
        ]
    base = str(kit.option('api'))
    browser = browser or Browser(base, origin, email, password, transport)
    name = f'Cropwright on {DEVICE_NAME}'
    with httpx.Client(
        base_url=base, timeout=60.0, headers={'Origin': origin or ''}, transport=transport
    ) as plain:
        verifier, challenge = pkce_pair()
        state = secrets.token_urlsafe(STATE_BYTES)
        started = time.monotonic()
        code = browser.device_code(kit.project, challenge, state)
        made = exchange(plain, code, verifier)
        made_seconds = time.monotonic() - started
        key, key_id = _key_of(made)
        once = int(made.is_success and browser.keys_named(name) == 1)
        refusals: list[httpx.Response | None] = [
            refused(plain, browser, kit),
            exchange(plain, code, verifier),
        ]
        refusals.append(expired_code(kit, plain, browser))
        out = [score(bars, 'connect_key_made_once', once, 1)]
        out.append(refusal_score(bars, refusals))
        phone = PhoneHttp(base, kit.project, key, transport=transport)
        works = phone.send('GET', '/phone/config').status_code == httpx.codes.OK
        out.append(score(bars, 'connect_key_works', int(works), 1))
        probe = next(iter(timeline_view(phone)), None)
        revoked = browser.revoke(key_id) if key_id else 0
        out.append(
            score(
                bars, 'connect_revoked_key_accepted', *revoked_accepted(kit, phone, probe, revoked)
            )
        )
        phone.close()
    if kit.timing:
        out.append(recorded('connect_timing', seconds_to_key=made_seconds))
    return out


def _key_of(answer: httpx.Response) -> tuple[str | None, str | None]:
    """The one-time secret and the id of the key ``ApiKeyCreated`` answers (``secret`` and ``key.key_id``)."""
    if not answer.is_success:
        return None, None
    body = answer.json()
    view = body.get('key') if isinstance(body.get('key'), dict) else {}
    return body.get('secret'), view.get('key_id')


def refused(plain: httpx.Client, browser: Browser, kit: Kit) -> httpx.Response:
    """A fresh code exchanged with a verifier that is not the one the challenge was made from."""
    _, challenge = pkce_pair()
    state = secrets.token_urlsafe(STATE_BYTES)
    code = browser.device_code(kit.project, challenge, state)
    return exchange(plain, code, pkce_pair()[0])


def expired_code(kit: Kit, plain: httpx.Client, browser: Browser) -> httpx.Response | None:
    """A code left unused past its five minutes; ``None`` when ``--skip-expiry`` leaves the wait out."""
    if kit.option('skip_expiry'):
        return None
    verifier, challenge = pkce_pair()
    code = browser.device_code(kit.project, challenge, secrets.token_urlsafe(STATE_BYTES))
    time.sleep(
        CODE_LIFETIME_SECONDS + EXPIRY_MARGIN_SECONDS
    )  # a bounded wait: the code's own lifetime
    return exchange(plain, code, verifier)


def refusal_score(
    bars: Mapping[str, Bar], answers: Sequence[httpx.Response | None]
) -> dict[str, Any]:
    """Every refusal is the same 401 ``device_code_invalid`` with the same body (one body for every cause)."""
    given = [a for a in answers if a is not None]
    bodies = {a.text for a in given}
    bad = sum(
        1
        for a in given
        if a.status_code != httpx.codes.UNAUTHORIZED or error_code(a) != 'device_code_invalid'
    )
    bad += int(len(bodies) > 1)
    skipped = len(answers) - len(given)
    return score(bars, 'connect_refusals_not_one_401', bad, len(given), skipped=skipped)


def revoked_accepted(
    kit: Kit, phone: PhoneHttp, probe: str | None, revoked: int
) -> tuple[int, int]:
    """After the key is revoked: the feed, a media route and the upload hook must refuse it (accepted, asked)."""
    if revoked != httpx.codes.NO_CONTENT:
        return 3, 3  # the revoke itself failed: nothing was proved, and the bar says so
    accepted = 0
    feed = phone.send(
        'POST',
        '/phone/sync/stream',
        json={
            'device_id': '00000000-0000-0000-0000-000000000000',
            'kinds': ['photo.v2'],
            'reset': False,
        },
    )
    accepted += int(feed.is_success)
    media = phone.send('GET', f'/phone/photos/{probe or "none"}/thumbnail')
    accepted += int(media.is_success)
    try:
        hook = creation_refused(
            phone.client,
            upload_base(kit),
            {'Authorization': phone.client.headers['Authorization']},
            1,
        )
        accepted += int(hook.is_success)
    except (SetupError, httpx.HTTPError):
        accepted += 0
    return accepted, 3


__all__ = ['recorded', 'row_compare', 'row_connect', 'row_restore']
