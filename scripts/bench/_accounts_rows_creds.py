"""Rows about credentials: sessions, passwords, timing, keys, limits (lane EK13). Judged in ``_accounts_judge_creds``."""

from __future__ import annotations

import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from scripts.bench import (
    _accounts_contract as contract,
    _accounts_judge_creds as judge,
    _accounts_wire as wire,
)
from scripts.bench._accounts_ctx import new_password
from scripts.bench._accounts_direct import direct
from scripts.bench._accounts_http import Client
from scripts.bench._accounts_rows_access import (
    add_person,
    library_wire_id,
    make_key_with_id,
    reauth,
)
from src.utils.http_download import parse_retry_after


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from scripts.bench._accounts_ctx import Ctx

LOCALHOST_URL = 'http://localhost:4603'  # default: the front on loopback, plain HTTP, a secure context (``--localhost-url``)
SIGN_INS = 100
CONCURRENT_SIGN_INS = 20
TIMELINE_READS = 60
TOO_MANY_REQUESTS = 429
RETRY_AFTER_BOUND_S = 120.0  # the longest the kit waits out a 429 before the next row
LIMIT_TRIES = 6
PIN_TRIES = 5
PIN_WINDOWS = (
    3  # 5 wrong tries per 15 minutes, 15 in all: the third window ends at the cumulative cap
)
POLL_SECONDS = 3.0


def cookie_header(reply_cookies: Sequence[str]) -> str | None:
    return next((c for c in reply_cookies if c.startswith(wire.COOKIE)), None)


def token_of(client: Client) -> str | None:
    return client.cookie(wire.COOKIE)


def creds(ctx: Ctx, name: str) -> dict[str, str]:
    p = ctx.people[name]
    return {'email': p.email, 'password': p.password}


def session_ids(client: Client) -> set[str]:
    items = (client.send('GET', wire.ACCOUNT_SESSIONS, params={'limit': 200}).json() or {}).get(
        'sessions', []
    )
    return {str(i['session_id']) for i in items}


def new_session(ctx: Ctx, name: str, other: Client) -> tuple[Client, str]:
    """A fresh sign-in and its session id (the one id ``other`` sees after that was not there before)."""
    before = session_ids(other)
    client = ctx.fresh_session(name)
    (new,) = session_ids(other) - before
    return client, new


def dies(ctx: Ctx, token: str | None) -> bool:
    """Is a request carrying the old token refused as ``session_expired``?"""
    ghost = ctx.new_client()
    reply = ghost.send('GET', wire.SESSION, headers={'Cookie': f'{wire.COOKIE}={token}'})
    return reply.status == 401 and reply.error == wire.SESSION_EXPIRED


def _cookie_problems(client: Client, ctx: Ctx) -> list[str]:
    reply = client.send('POST', wire.LOGIN, json=creds(ctx, 'a'))
    return judge.cookie_problems(cookie_header(reply.set_cookies))


def revoke_latency(ctx: Ctx) -> float | None:
    """Revoke a session on API process 1; seconds until process 2 refuses it (polled inside process 2)."""
    o = ctx.options
    y = ctx.fresh_session('a')
    reauth(y, ctx.people['a'])
    x, x_id = new_session(ctx, 'a', y)
    token = token_of(x)
    ghost = {'Cookie': f'{wire.COOKIE}={token}', 'X-Forwarded-Proto': 'https'}
    first, _ = direct(ctx.stack, o.py_service, 2, o.py_port, 'GET', wire.SESSION, ghost)
    if first.status != 200:
        return None
    poll: dict[str, Any] = {}

    def watch() -> None:
        poll['reply'], poll['t'] = direct(
            ctx.stack, o.py_service, 2, o.py_port, 'GET', wire.SESSION, ghost,
            poll_until=401, poll_seconds=POLL_SECONDS,
        )  # fmt: skip

    thread = threading.Thread(target=watch)
    thread.start()
    time.sleep(0.5)  # the poller is running in process 2 before the revoke
    done = {
        'Cookie': f'{wire.COOKIE}={token_of(y)}',
        'Origin': o.origin,
        'X-Forwarded-Proto': 'https',
    }
    revoke, t_revoked = direct(
        ctx.stack, o.py_service, 1, o.py_port, 'DELETE', f'{wire.ACCOUNT_SESSIONS}/{x_id}', done
    )
    thread.join(POLL_SECONDS + 30)
    if revoke.status not in (200, 204) or poll['reply'].status != 401:
        return None
    return float(max(0.0, poll['t'] - t_revoked))


def localhost_url(ctx: Ctx) -> str:
    """The plain-http loopback address of the app (``--localhost-url``), else the installed front's."""
    return str(ctx.options.extra.get('localhost_url') or LOCALHOST_URL)


def row_sessions(ctx: Ctx) -> dict[str, Any]:
    a = ctx.session('a')
    local_url = localhost_url(ctx)
    local = Client(local_url, origin=local_url)
    o: dict[str, Any] = {
        'cookie_https': _cookie_problems(ctx.new_client(), ctx),
        'cookie_localhost': _cookie_problems(local, ctx),
    }
    fresh = ctx.fresh_session('a')
    old = token_of(fresh)
    again = fresh.send('POST', wire.LOGIN, json=creds(ctx, 'a'))
    o['new_token_after_sign_in'] = again.status == 200 and token_of(fresh) != old and dies(ctx, old)
    stepped, before = token_of(fresh), None
    reauth(fresh, ctx.people['a'])
    before = stepped
    o['new_token_after_step_up'] = token_of(fresh) != before and dies(ctx, before)
    o['revoke_latency_s'] = revoke_latency(ctx)
    z, z_id = new_session(ctx, 'a', a)
    z.send('POST', wire.LOGOUT)
    rows = ctx.stack.query('select revoked_reason from user_sessions where id = {sid}', sid=z_id)
    o['sign_out_in_database'] = rows == [['sign_out']]
    victim = add_person(ctx, 'd1')
    vs = ctx.session('d1')
    owner = ctx.session('a')
    reauth(owner, ctx.people['a'])
    owner.send('PATCH', f'{wire.ADMIN_USERS}/{victim.user_id}', json={'state': 'disabled'})
    o['disabled_ended'] = vs.send('GET', wire.SESSION).status == 401
    return judge.judge_sessions(o)


def expected_argon(ctx: Ctx) -> dict[str, Any]:
    """The parameters RN13 records; without ``--argon-params`` the library's default profile (RFC 9106 low memory)."""
    given = ctx.options.extra.get('argon_params')
    if given:
        m, t, p = (int(x.split('=')[1]) for x in given.split(','))
        return {'variant': 'argon2id', 'm': m, 't': t, 'p': p}
    from argon2 import profiles

    prof = profiles.RFC_9106_LOW_MEMORY
    return {
        'variant': 'argon2id',
        'm': prof.memory_cost,
        't': prof.time_cost,
        'p': prof.parallelism,
    }


def common_password(ctx: Ctx) -> str | None:
    """A listed password long enough to pass the length rule; ``None`` when the install has no list."""
    path = ctx.options.install_dir / 'src' / 'domain' / 'common_passwords.txt'
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        if 15 <= len(line) <= 256:
            return line
    raise RuntimeError(f'{path} holds no listed password of 15 or more characters')


def _stored_params(ctx: Ctx, email: str) -> dict[str, Any] | None:
    rows = ctx.stack.query('select password_hash from users where email = {email}', email=email)
    return judge.argon_params(rows[0][0]) if rows else None


def row_passwords(ctx: Ctx) -> dict[str, Any]:
    person = add_person(ctx, 'p1')
    client = ctx.session('p1')
    reauth(client, person)
    answers: dict[str, tuple[int, str | None] | None] = {'common': None}
    candidates = {'short': 'x' * 7, 'common': common_password(ctx)}
    for key, new in candidates.items():
        if new is None:
            continue
        r = client.send(
            'POST',
            wire.ACCOUNT_PASSWORD,
            json={'current_password': person.password, 'new_password': new},
        )
        answers[key] = (r.status, r.error)
    stored = _stored_params(ctx, person.email)
    from argon2 import PasswordHasher

    weak = PasswordHasher(time_cost=1, memory_cost=1024, parallelism=1).hash(person.password)
    ctx.stack.query(
        'update users set password_hash = {hash} where email = {email}',
        hash=weak,
        email=person.email,
    )
    ctx.fresh_session('p1')
    after = _stored_params(ctx, person.email)
    return judge.judge_passwords(
        {**answers, 'stored': stored, 'after_rehash': after}, expected_argon(ctx)
    )


def _timed(fn: Any) -> tuple[float, Any]:
    start = time.perf_counter()
    out = fn()
    return (time.perf_counter() - start) * 1000, out


def retry_after_s(reply: Any) -> float:
    """The ``Retry-After`` of a 429 in seconds (a number of seconds, RFC 9110 section 10.2.3); one second when
    the header is missing or is a date."""
    wait = parse_retry_after(str(reply.headers.get('retry-after', '')), http_date=False)
    return wait if wait else 1.0


def wait_out_limit(
    send: Callable[[], Any],
    *,
    bound_s: float = RETRY_AFTER_BOUND_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> float:
    """Call ``send`` until its answer is no longer a 429, waiting each answer's ``Retry-After``, so the next
    row does not meet the limiter this one filled. Gives up at ``bound_s``; returns the seconds waited."""
    start = clock()
    while True:
        reply = send()
        if reply.status != TOO_MANY_REQUESTS:
            break
        wait = retry_after_s(reply)
        if clock() - start + wait > bound_s:
            break
        sleep(wait)
    return clock() - start


def row_timing(ctx: Ctx) -> dict[str, Any]:
    person = add_person(ctx, 't1')
    sign_in = [
        _timed(lambda: ctx.new_client().send('POST', wire.LOGIN, json=creds(ctx, 't1')))
        for _ in range(SIGN_INS)
    ]
    refused = sum(r.status != 200 for _, r in sign_in)
    a = ctx.session('a')
    path = wire.TIMELINE.format(project=ctx.slugs['a_lib'])

    def read() -> float:
        return _timed(lambda: a.send('GET', path, params={'limit': 50, **wire.TIMELINE_BUCKET}))[0]

    base = [read() for _ in range(TIMELINE_READS)]
    stop = threading.Event()
    busy: list[int] = []

    def hammer() -> None:
        while not stop.is_set():
            busy.append(
                ctx.new_client()
                .send('POST', wire.LOGIN, json={'email': person.email, 'password': person.password})
                .status
            )

    with ThreadPoolExecutor(CONCURRENT_SIGN_INS) as pool:
        for _ in range(CONCURRENT_SIGN_INS):
            pool.submit(hammer)
        loaded = [read() for _ in range(TIMELINE_READS)]
        stop.set()
    wait_out_limit(lambda: ctx.new_client().send('POST', wire.LOGIN, json=creds(ctx, 't1')))
    return judge.judge_timing(
        [ms for ms, _ in sign_in],
        base,
        loaded,
        refused=sum(s != 200 for s in busy),
        sign_in_refused=refused,
    )


def row_keys(ctx: Ctx) -> dict[str, Any]:
    a, slug = ctx.session('a'), ctx.slugs['a_lib']
    reauth(a, ctx.people['a'])
    read_key, _ = make_key_with_id(ctx, 'a', ['library.read'])
    pid = library_wire_id(a, slug)
    one_key, _ = make_key_with_id(ctx, 'a', ['library.read'], project_id=pid)
    gone_key, gone_id = make_key_with_id(ctx, 'a', ['library.read'])
    old_key, _ = make_key_with_id(ctx, 'a', ['library.read'])
    reauth(a, ctx.people['a'])
    a.send('DELETE', f'{wire.ACCOUNT_KEYS}/{gone_id}')
    ctx.stack.query(
        "update api_keys set expires_at = now() - interval '1 minute' where prefix = {prefix}",
        prefix=old_key.split('_')[1],
    )
    anon = ctx.new_client().anonymous()
    timeline = wire.TIMELINE.format(project=slug)
    lib = wire.LIBRARY.format(project=slug)
    writes = [
        (r.status, r.error)
        for r in (
            anon.send('PATCH', f'{wire.PROJECTS}/{slug}', json={}, key=read_key, origin=None),
            anon.send('POST', f'{lib}/search/save', json={}, key=read_key, origin=None),
        )
    ]
    full = ctx.people['a'].key
    account_ops = [op for op in ctx.ops if op[1].startswith(wire.ACCOUNT)]
    account = [
        anon.send(
            m,
            re.sub(r'\{[^}]+\}', str(uuid.uuid4()), t),
            json={} if m in contract.UNSAFE else None,
            key=full,
            origin=None,
        ).status
        for m, t in account_ops
    ]
    secrets = [
        s
        for p in ctx.people.values()
        for s in (p.password, p.key, read_key, one_key, gone_key, old_key)
        if s
    ]
    o: dict[str, Any] = {
        'read': anon.send('GET', timeline, key=read_key, params=wire.TIMELINE_BUCKET).status,
        'writes': writes,
        'other_library': anon.send(
            'GET',
            wire.TIMELINE.format(project=ctx.slugs['b_lib']),
            key=one_key,
            params=wire.TIMELINE_BUCKET,
        ).status,
        'revoked': anon.send('GET', timeline, key=gone_key, params=wire.TIMELINE_BUCKET).status,
        'expired': anon.send('GET', timeline, key=old_key, params=wire.TIMELINE_BUCKET).status,
        'account': account,
        'dump_hits': ctx.stack.dump_hits(secrets),
    }
    return judge.judge_keys(o)


def _reset_pin_window(client: Client, ctx: Ctx, name: str, pin: str) -> None:
    """Set the PIN of ``name`` (one step-up, then the route)."""
    reauth(client, ctx.people[name])
    client.send('PUT', wire.ACCOUNT_PIN, json={'pin': pin})


def pin_cumulative(ctx: Ctx, client: Client, name: str, pin: str) -> dict[str, Any]:
    """Fifteen wrong PINs over three windows, then the right one: refused until the person steps up again.

    The product's clock is the limiter's moving window and the session's ``reauth_at``; both are read from stores
    the kit can reach (Valkey and the database), so the 15-minute windows pass by deleting the window's key and the
    step-up grows stale by moving ``reauth_at`` back an hour. No route of the product knows a test clock."""
    person = ctx.people[name]
    user_key = int(
        ctx.stack.query('select user_key from users where email = {e}', e=person.email)[0][0]
    )
    window = f'*LIMITER/{user_key}/5/15/minute'
    _reset_pin_window(client, ctx, name, pin)
    ctx.stack.query(
        "update user_sessions set reauth_at = now() - interval '1 hour' where user_key = {k} and revoked_at is null returning 1",
        k=user_key,
    )
    wrong: list[int] = []
    for i in range(PIN_WINDOWS):
        if i:
            ctx.stack.valkey_forget(window)
        wrong.extend(
            client.send('POST', wire.ACCOUNT_UNLOCK, json={'pin': '000000'}).status
            for _ in range(PIN_TRIES)
        )
    ctx.stack.valkey_forget(window)
    capped = client.send('POST', wire.ACCOUNT_UNLOCK, json={'pin': pin})
    reauth(client, person)
    reopened = client.send('POST', wire.ACCOUNT_UNLOCK, json={'pin': pin})
    return {
        'wrong': wrong,
        'right_refused': [capped.status, capped.error],
        'right_after_step_up': reopened.status,
    }


def row_limits(ctx: Ctx) -> dict[str, Any]:
    """Failed sign-ins, the PIN, then Valkey stopped; the service is started and healthy again before this returns."""
    person = add_person(ctx, 'l1')
    attempts: dict[str, list[tuple[int, str | None, str | None]]] = {'known': [], 'unknown': []}
    for who, email in (('known', person.email), ('unknown', 'nobody-here@example.test')):
        client = ctx.new_client().anonymous()
        for _ in range(LIMIT_TRIES):
            r = client.send('POST', wire.LOGIN, json={'email': email, 'password': new_password()})
            attempts[who].append((r.status, r.error, r.headers.get('retry-after')))
    client = ctx.session('l1')
    pin = '482913'
    wrong: list[int] = []
    _reset_pin_window(client, ctx, 'l1', pin)
    wrong.extend(
        client.send('POST', wire.ACCOUNT_UNLOCK, json={'pin': '000000'}).status
        for _ in range(PIN_TRIES)
    )
    refused = client.send('POST', wire.ACCOUNT_UNLOCK, json={'pin': pin}).status
    pin_locked = PIN_TRIES if refused != 200 and all(s != 200 for s in wrong) else None
    o: dict[str, Any] = {
        **attempts,
        'pin_locked_after': pin_locked,
        'api_containers': len(ctx.stack.compose('ps', '-q', ctx.options.py_service).stdout.split()),
    }
    o['pin_cumulative'] = pin_cumulative(ctx, client, 'l1', pin)
    ctx.stack.compose('stop', 'valkey')
    try:
        r = ctx.new_client().anonymous().send('POST', wire.LOGIN, json=creds(ctx, 'a'))
        o['valkey_down'] = {
            'status': r.status,
            'error': r.error,
            'cookie': bool(cookie_header(r.set_cookies)),
        }
    finally:
        ctx.stack.start_and_wait('valkey')
    o['valkey_back'] = True
    return judge.judge_limits(o)
