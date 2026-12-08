"""Rows ``authz``, ``enumeration``, ``ratelimit``, ``password``, ``headers`` and ``exposure`` (lane EK15).

Each row sends real requests through the front and hands what came back to the pure verdicts of ``_share_judge``.
"""

from __future__ import annotations

import importlib
import json
import secrets
import time
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import _share_judge as judge, _share_wire as w, _share_world as sw
from scripts.bench._eval_api import judge as bar_judge
from scripts.bench._share_http import spoofed
from scripts.bench._share_judge import RowResult


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from scripts.bench._share_http import Answer, Caller
    from scripts.bench._share_run import Run

LOCK_WAIT_MAX_S: Final = 960.0  # the 15-minute window of ten wrong passwords, and a little over
WINDOW_WAIT_S: Final = 62.0  # a per-minute window of the limiter, waited out between steps
PACE_PER_MINUTE: Final = 25  # under the open route's 30 a minute
BURST_ADDRESS: Final = '198.51.100.{n}'
HTTP_OK_RANGE: Final = range(200, 300)
EXPORT_PLACEHOLDER: Final = 'export-unknown'


def fill(path: str, ids: dict[str, str]) -> str:
    for k, v in ids.items():
        path = path.replace('{' + k + '}', v)
    return path


def sleeper() -> Callable[[float], None]:
    """``time.sleep`` behind a name a test replaces (every wait of the kit is bounded and named)."""
    return time.sleep


def pace(
    n: int, per_minute: int = PACE_PER_MINUTE, sleep: Callable[[float], None] | None = None
) -> None:
    """Wait the share of a minute one request may take; ``n`` is the number of requests already sent."""
    if n:
        (sleep or sleeper())(60.0 / per_minute)


# ------------------------------------------------------------------ authz


def plain_image(run: Run) -> str:
    return next(i.image_id for i in run.manifest.of_kind('plain') if i.image_id)


def link_image(run: Run, option_set: str) -> str:
    """A photo the link of ``option_set`` serves: the ``photos`` link serves only its selection of shared photos,
    the album links serve the album (which holds the plain ones)."""
    if option_set != 'photos':
        return plain_image(run)
    by = run.manifest.by_file()
    return next(
        str(by[f].image_id) for f in run.manifest.link_photos if by[f].shared and by[f].image_id
    )


def standing_ids(run: Run) -> dict[str, str]:
    world = run.world
    ids = world.ids
    plain = plain_image(run)
    return {
        'project': world.projects['main'], 'album_id': ids['main_album_id'], 'share_id': ids['main_share_id'],
        'grant_id': ids['grants']['viewer'], 'partner_id': ids['partner_id'], 'group_id': ids['group_id'],
        'link_id': world.links['keep']['link_id'], 'image_id': plain, 'person_id': ids.get('person_id', 'person-none'),
        'activity_id': 'activity-none', 'export_id': EXPORT_PLACEHOLDER, 'token': secrets.token_urlsafe(16),
        'stranger_id': world.accounts['stranger']['user_id'],
    }  # fmt: skip


def bodies(ids: dict[str, str]) -> dict[str, dict[str, Any]]:
    """The body of each write route: one a guarded route accepts or refuses on validation."""
    tag = secrets.token_hex(3)
    stranger = ids['stranger_id']
    return {
        f'PUT {w.L}/albums/{{album_id}}/share': {'details': 'keep', 'allow_download': True, 'comments_enabled': True},
        f'POST {w.L}/albums/{{album_id}}/share/grants': {'user_id': stranger, 'role': 'viewer'},
        f'PATCH {w.L}/albums/{{album_id}}/share/grants/{{grant_id}}': {'role': 'viewer'},
        f'POST {w.L}/shares/links': {'target': 'album', 'album_id': ids['album_id'], 'expires_in_days': 1},
        f'PATCH {w.L}/shares/links/{{link_id}}': {'title': 'ek15'},
        f'POST {w.L}/partners': {'user_id': stranger, 'details': 'keep', 'allow_download': True},
        f'PATCH {w.L}/partners/{{partner_id}}': {'details': 'keep'},
        f'POST {w.U}/groups': {'name': f'ek15 matrix {tag}'},
        f'PATCH {w.U}/groups/{{group_id}}': {'name': f'ek15 renamed {tag}'},
        f'PUT {w.U}/groups/{{group_id}}/members': {'user_ids': []},
        f'PUT {w.U}/notifications': {},
        f'POST {w.V}/open': {'key': secrets.token_urlsafe(32)},
        f'POST {w.V}/{{link_id}}/password': {'password': secrets.token_urlsafe(12)},
        f'PUT {w.V}/{{link_id}}/me': {'name': 'ek15 guest'},
        f'POST {w.R}/albums/{{share_id}}/activity': {'body': 'ek15 comment'},
    }  # fmt: skip


def caller_table(run: Run) -> dict[str, tuple[Caller | None, dict[str, Any], dict[str, str]]]:
    """``kind -> (caller, link options, path ids)`` for every caller of INTERFACE section 12 (a link visitor once per set)."""
    world = run.world
    out: dict[str, tuple[Caller | None, dict[str, Any], dict[str, str]]] = {}
    base = standing_ids(run)
    out['anonymous'] = (run.anonymous(), {}, base)
    for option_set in w.LINK_OPTION_SETS:
        link = world.links[option_set]
        opts = {
            'allow_download': link.get('allow_download', True),
            'allow_upload': bool(link.get('allow_upload')),
        }
        out[f'link:{option_set}'] = (
            run.visitor(option_set),
            opts,
            {**base, 'link_id': link['link_id'], 'image_id': link_image(run, option_set)},
        )
    other = run.anonymous()
    other.cookies.update(run.visitor('strip').cookies)
    out['other_link_cookie'] = (other, {}, base)
    out['gate_session'] = (
        run.open_gate(world.links['password']),
        {},
        {**base, 'link_id': world.links['password']['link_id']},
    )
    out['expired_session'] = (
        run.dead_link_visitor(),
        {},
        {**base, 'link_id': run.world.ids['dead_link_id']},
    )
    out['session_on_link_route'] = (run.person('viewer'), {}, base)
    out['link_cookie_on_shared_route'] = (run.visitor('keep'), {}, base)
    for kind, account in (
        ('viewer', 'viewer'), ('contributor', 'contributor'), ('editor', 'editor'), ('group_member', 'member'),
        ('partner', 'partner'), ('no_share', 'stranger'), ('owner', 'owner'), ('admin_not_owner', 'admin2'),
        ('other_library', 'other'), ('disabled_with_grant', 'disabled'), ('owner_deleting', 'doomed'),
    ):  # fmt: skip
        out[kind] = (run.person(account), {}, base)
    for kind in ('key_read', 'key_limited', 'key_job', 'key_service'):
        out[kind] = (run.keyed(kind), {}, base)
    return out


DAMAGEABLE_FIXTURES: Final = frozenset({'album', 'link', 'group', 'partner'})


def in_matrix_order(routes: Iterable[w.Route]) -> list[w.Route]:
    """The matrix's routes with the destructive ones last (stable): a delete or rotate that a faulty server lets
    through damages a fixture only after every other cell has used it."""
    return sorted(routes, key=lambda r: r.destructive)


def authz(run: Run) -> RowResult:
    res = RowResult('authz')
    callers = caller_table(run)
    cells: list[dict[str, Any]] = []
    skipped = sorted(k for k, (c, _, _) in callers.items() if c is None)
    left: list[str] = []  # fixtures a delete route did not remove: reported, never hidden
    for route in in_matrix_order((*w.ROUTES, *w.FRONT_ROUTES)):
        spares: list[dict[str, str]] = []
        spare: dict[str, str] | None = None
        try:
            for kind, (caller, opts, ids) in callers.items():
                if caller is None:
                    continue
                base_kind = 'link' if kind.startswith('link:') else kind
                expect = judge.expectation(route, base_kind, opts)
                writes = route.method != 'GET' and route.cls in ('member', 'shared', 'user')
                fresh = writes and expect.statuses & judge.ALLOWED_STATUSES
                damageable = writes and route.fixture in DAMAGEABLE_FIXTURES
                made: dict[str, str] | None = None
                if fresh:
                    made = cell_ids = run.fresh_fixture(route, ids)
                elif damageable:
                    # A caller the tables refuse may still be let through by a faulty server: it then writes to a spare,
                    # never to the world's own group, partner share or link that later cells and rows use.
                    if spare is None:
                        spare = run.fresh_fixture(route, ids)
                        spares.append(spare)
                    cell_ids = spare
                else:
                    cell_ids = ids
                try:
                    a = send_cell(caller, route, cell_ids)
                finally:
                    if made is not None:
                        left += run.drop_fresh(route, ids, made)
                left += run.drop_created(route, a)
                if damageable and not fresh and a.status in HTTP_OK_RANGE:
                    spare = None
                cells.append(
                    {
                        'route': route.key,
                        'caller': kind,
                        'status': a.status,
                        'code': a.code,
                        'expect': expect,
                    }
                )
        finally:
            for kept in spares:
                left += run.drop_fresh(route, standing_ids(run), kept)
    called = {
        'link' if k.startswith('link:') else k for k, (c, _, _) in callers.items() if c is not None
    }
    res.add('every_caller_kind_called', 'every caller kind of INTERFACE section 12 is called', sorted(set(w.CALLER_KINDS) - called), called <= set(w.CALLER_KINDS) and not (set(w.CALLER_KINDS) - called - {'key_job', 'key_service'}))  # fmt: skip
    res.add(
        'fixtures_removed', 'every fixture a cell made is deleted again', left[:10] or 0, not left
    )
    res.detail['fixtures_left'] = left
    diffs = judge.matrix_differences(cells)
    res.add(
        'cells_answered_as_the_tables_say',
        '0 answers different from the tables',
        len(diffs),
        not diffs,
    )
    res.detail.update(cells=len(cells), differences=diffs[:50], callers_not_run=skipped)
    forbidden = [c for c in cells if is_leaking_403(c)]
    res.add(
        'no_403_on_a_share_route',
        f'a person outside a share answers the one 404; a 403 is only {w.ROLE_MISSING_CODE} for a person who has a grant',
        [(c['route'], c['caller'], c['code']) for c in forbidden[:10]] or 0,
        not forbidden,
    )
    cover, waiting = table_check()
    if cover:
        res.add(
            'routes_in_neither_table', '0 routes in neither table', cover, not any(cover.values())
        )
    else:
        res.detail['tables'] = 'chapter 13/15 tables not importable here: the kit catalogue only'
    if waiting:
        res.detail['not_built'] = {lane: sorted(routes) for lane, routes in waiting.items()}
    return res


def send_cell(caller: Caller, route: w.Route, ids: dict[str, str]) -> Answer:
    if route.fixture == 'person':
        ids = {**ids, 'link_id': 'personlink-none'}  # a person link, never the id of a share link
    return caller.send(route.method, fill(route.path, ids), json=bodies(ids).get(route.key))


def is_leaking_403(cell: dict[str, Any]) -> bool:
    """A 403 on a recipient or visitor route that could tell an outsider the share exists. Allowed: the role
    refusal for a caller who has a grant, ``scope_missing`` for an API key, ``user_not_active`` for an ended
    account (neither says anything about the share) and ``share_password_wrong`` on the password route (the
    visitor already holds the link's id, and the contract answers a wrong password with it)."""
    if cell['status'] != w.HTTP_FORBIDDEN or not cell['route'].split(' ', 1)[1].startswith(
        (w.R + '/', w.V + '/')
    ):
        return False
    caller, code = cell['caller'], cell['code']
    if code == w.ROLE_MISSING_CODE:
        return judge.role_on_album(caller) is None
    if code == 'scope_missing':
        return not caller.startswith('key_')
    if code == w.PASSWORD_WRONG_CODE:  # the contract's answer to a wrong link password
        return not cell['route'].endswith('/password')
    return not (code == 'user_not_active' and caller in ('disabled_with_grant', 'owner_deleting'))


def mounted_shapes() -> set[tuple[str, str]] | None:
    """The ``(method, path shape)`` of every route the curation app mounts, or ``None`` when it cannot be built
    here (the kit then checks its whole catalogue)."""
    try:
        from fastapi import FastAPI
        from fastapi.routing import APIRoute, iter_route_contexts

        mount = importlib.import_module('src.routers.curation._mounting').mount_all_curation_routers
    except (ImportError, AttributeError):
        return None
    app = FastAPI()
    mount(app)
    return {
        w.route_shape(method, r.path if r.path is not None else r.original_route.path)
        for r in iter_route_contexts(app.routes)
        if isinstance(r.original_route, APIRoute)
        for method in r.methods or ()
    }


def table_check() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The kit's catalogue against chapter 13's ``ROUTE_ACCESS`` and this chapter's ``ROUTE_ROLES`` when they import,
    and ``lane -> routes`` of the routes whose lane has not built them yet (left out of the comparison)."""
    try:
        access = importlib.import_module('src.routers._access').ROUTE_ACCESS
        roles = importlib.import_module('src.domain.share_roles').ROUTE_ROLES
    except (ImportError, AttributeError):
        return {}, {}
    built, waiting = judge.split_unbuilt(w.ROUTES, mounted_shapes())
    return judge.table_coverage(built, access, roles), waiting


# ------------------------------------------------------------------ enumeration, rate limits, passwords


def signature(a: Answer) -> tuple[int, Any, bytes]:
    return a.status, dict(a.headers), a.body


def enumeration(run: Run) -> RowResult:
    res = RowResult('enumeration')
    anon = run.anonymous()
    revoked = run.revoked_key()
    unknown_ms: list[float] = []
    revoked_ms: list[float] = []
    sigs: dict[str, list[tuple[int, Any, bytes]]] = {'unknown': [], 'revoked': []}
    hits = 0
    for n in range(w.ENUMERATION_PACED):
        pace(n)
        kind = 'revoked' if n % 2 else 'unknown'
        key = revoked if kind == 'revoked' else secrets.token_urlsafe(32)
        a = anon.send('POST', f'{w.V}/open', json={'key': key})
        hits += a.status in HTTP_OK_RANGE
        sigs[kind].append(signature(a))
        (revoked_ms if kind == 'revoked' else unknown_ms).append(a.elapsed_ms)
    codes = {
        a
        for kind in sigs.values()
        for _, _, body in kind
        for a in [json.loads(body)['detail']['error']]
        if body
    }
    res.add('one_code', f'every unknown or revoked key answers {w.NOT_FOUND_CODE}', sorted(codes), codes == {w.NOT_FOUND_CODE})  # fmt: skip
    same, why = judge.same_answers(sigs['unknown'] + sigs['revoked'])
    res.add(
        'identical_404', 'byte-identical bodies and equal header sets', why or 'identical', same
    )
    res.add('median_time_gap', f'median answer times differ by less than {w.ENUMERATION_MEDIAN_MS} ms',
            round(judge.median_gap_ms(unknown_ms, revoked_ms), 2), judge.median_gap_ms(unknown_ms, revoked_ms) < w.ENUMERATION_MEDIAN_MS)  # fmt: skip
    spoof = [
        anon.send(
            'POST',
            f'{w.V}/open',
            json={'key': secrets.token_urlsafe(32)},
            headers=spoofed(BURST_ADDRESS.format(n=n)),
        )
        for n in range(w.ENUMERATION_SPOOFED)
    ]
    through = sum(1 for a in spoof if a.status != w.HTTP_TOO_MANY)
    hits += sum(a.status in HTTP_OK_RANGE for a in spoof)
    res.add('spoofed_still_limited', f'forged X-Forwarded-For: at most {w.OPEN_LIMIT_PER_MINUTE + 5} of {w.ENUMERATION_SPOOFED} pass the limiter',
            through, through <= w.OPEN_LIMIT_PER_MINUTE + 5)  # fmt: skip
    verdict = bar_judge(w.ENUMERATION_HITS, hits, w.ENUMERATION_PACED + w.ENUMERATION_SPOOFED, 0)
    res.add('hits', 'no unknown or revoked key opens', verdict, verdict['verdict'] == 'pass')
    res.detail['expired_and_revoked'] = run.world.ids.get(
        'expired_revoked_note',
        'a link cannot be made to expire sooner than a day through the routes: the revoked group stands for it',
    )
    sleeper()(
        WINDOW_WAIT_S
    )  # the burst spent this address's opens: leave it free for the rows that follow
    return res


def ratelimit(run: Run) -> RowResult:
    res = RowResult('ratelimit')
    anon = run.anonymous()
    sleeper()(WINDOW_WAIT_S)  # a fresh minute: earlier rows spent some of this address's opens
    answers = [
        anon.send(
            'POST',
            f'{w.V}/open',
            json={'key': secrets.token_urlsafe(32)},
            headers=spoofed(BURST_ADDRESS.format(n=n % 250)),
        )
        for n in range(w.OPEN_LIMIT_PER_MINUTE + 10)
    ]
    ok, why = judge.limit_verdict(
        [a.status for a in answers],
        w.OPEN_LIMIT_PER_MINUTE,
        [a.headers.get('retry-after') for a in answers],
    )
    res.add(
        'open_limited_per_address',
        '429 with Retry-After past the limit, a forged X-Forwarded-For changes nothing',
        why or 'limited',
        ok,
    )
    if run.options.get('from_trusted_proxy'):
        res.checks += proxy_checks(run)
    else:
        res.detail['not_run'] = [
            'trusted proxy: run from an address in OP_TRUSTED_PROXIES with --from-trusted-proxy'
        ]
    if run.stack is not None and run.options.get('stop_valkey'):
        res.checks += valkey_down_checks(run)
    else:
        res.detail.setdefault('not_run', []).append(
            'valkey stopped: pass --stop-valkey and --compose-project'
        )
    sleeper()(WINDOW_WAIT_S)  # leave the address free for the rows that follow
    return res


def proxy_checks(run: Run) -> list[judge.Check]:
    """Two real addresses behind a trusted proxy are limited apart: exhaust one, the other still answers."""
    a, b = run.anonymous(), run.anonymous()
    sleeper()(WINDOW_WAIT_S)
    first = [
        a.send(
            'POST',
            f'{w.V}/open',
            json={'key': secrets.token_urlsafe(32)},
            headers=spoofed('203.0.113.10'),
        ).status
        for _ in range(w.OPEN_LIMIT_PER_MINUTE + 5)
    ]
    other = b.send(
        'POST',
        f'{w.V}/open',
        json={'key': secrets.token_urlsafe(32)},
        headers=spoofed('203.0.113.11'),
    ).status
    return [
        judge.Check('proxy_address_limited', 'the real address behind a trusted proxy is limited', first.count(w.HTTP_TOO_MANY), w.HTTP_TOO_MANY in first),
        judge.Check('other_address_unaffected', 'another address is not limited', other, other != w.HTTP_TOO_MANY),
    ]  # fmt: skip


def valkey_down_checks(run: Run) -> list[judge.Check]:
    assert run.stack is not None
    run.stack.host('stop', 'valkey')
    try:
        status = (
            run.anonymous()
            .send('POST', f'{w.V}/open', json={'key': secrets.token_urlsafe(32)})
            .status
        )
    finally:
        run.stack.host('up', '-d', '--wait', 'valkey')
    return [
        judge.Check(
            'limiter_down_503',
            'with Valkey stopped the open route answers 503, never passes',
            status,
            status == w.HTTP_UNAVAILABLE,
        )
    ]


def wait_out_lock(run: Run, link: dict[str, Any]) -> bool:
    """Wait, bounded, while an earlier run's ten wrong passwords still lock the link for this address: a row that
    starts locked writes no audit row for its first failures (the lock answers before the check) and would read
    that as a missing row. The right password is the probe; it also clears the address's count. ``True`` when a lock
    was waited out."""
    path = f'{w.V}/{link["link_id"]}/password'
    answer = run.open_gate(link).send('POST', path, json={'password': link['password']})
    if answer.status != w.HTTP_TOO_MANY:
        return False
    sleeper()(min(lock_wait_s(answer), LOCK_WAIT_MAX_S))
    return True


def password(run: Run) -> RowResult:
    res = RowResult('password')
    link = run.world.links['password']
    if wait_out_lock(run, link):
        res.detail['waited_out_an_earlier_lock'] = True
    c = run.anonymous()
    gate = sw.need(c.send('POST', f'{w.V}/open', json={'key': link['key']}), 'open password link')
    path = f'{w.V}/{gate.pick("link_id")}/password'
    sleeper()(WINDOW_WAIT_S)
    before = audit_count(run, 'share_link_password_failed')
    wrong = [
        c.send('POST', path, json={'password': 'ek15-wrong-' + str(n)})
        for n in range(w.PASSWORD_WRONG_PER_ADDRESS + 1)
    ]
    res.add('eleventh_wrong_is_locked', f'{w.PASSWORD_WRONG_PER_ADDRESS} wrong passwords lock the link for that address: 429 {w.LOCKED_CODE}',
            [a.status for a in wrong][-2:], wrong[-1].status == w.HTTP_TOO_MANY and wrong[-1].code == w.LOCKED_CODE and wrong[-1].headers.get('retry-after', '').isdigit())  # fmt: skip
    right = c.send('POST', path, json={'password': link['password']})
    res.add(
        'right_refused_during_lock',
        'the right password is refused during the lock',
        right.status,
        right.status == w.HTTP_TOO_MANY,
    )
    after = audit_count(run, 'share_link_password_failed')
    res.add('each_failure_is_an_audit_row', f'{w.PASSWORD_WRONG_PER_ADDRESS} audit rows for {w.PASSWORD_WRONG_PER_ADDRESS} failures', (before, after), after - before >= w.PASSWORD_WRONG_PER_ADDRESS)  # fmt: skip
    if run.options.get('from_trusted_proxy'):
        res.checks += link_lock_checks(run, link, path)
    else:
        res.detail['not_run'] = [
            'another address opens it, and 100 an hour lock it for all: need --from-trusted-proxy'
        ]
    sleeper()(
        min(lock_wait_s(wrong[-1]), LOCK_WAIT_MAX_S)
    )  # the same address opens the link again once the lock ends
    res.checks += password_change_checks(run, link)
    run.world.save(run.work)  # the link's password changed on the server
    return res


def lock_wait_s(locked: Any) -> float:
    """Seconds until a locked answer's ``Retry-After`` ends (a little over, a moving window rounds up)."""
    after = locked.headers.get('retry-after', '')
    return float(after) + 2.0 if after.isdigit() else LOCK_WAIT_MAX_S


def link_lock_checks(run: Run, link: dict[str, Any], path: str) -> list[judge.Check]:
    """From a trusted proxy: another address still opens a link one address has locked; 100 wrong an hour lock it for all."""
    c = run.anonymous()
    other = c.send(
        'POST', path, json={'password': link['password']}, headers=spoofed('203.0.113.50')
    )
    per_address = w.PASSWORD_WRONG_PER_ADDRESS
    for a in range(w.PASSWORD_WRONG_PER_LINK // per_address):
        for n in range(per_address):
            c.send(
                'POST',
                path,
                json={'password': f'ek15-wrong-{n}'},
                headers=spoofed(f'203.0.113.{100 + a}'),
            )
    last = c.send(
        'POST', path, json={'password': link['password']}, headers=spoofed('203.0.113.250')
    )
    return [
        judge.Check('other_address_opens', 'another address can still open a link one address locked', other.status, other.status == w.HTTP_OK),
        judge.Check('per_link_lock', f'{w.PASSWORD_WRONG_PER_LINK} wrong an hour lock the link for everyone', (last.status, last.code), last.status == w.HTTP_TOO_MANY and last.code == w.LOCKED_CODE),
    ]  # fmt: skip


def audit_count(run: Run, kind: str) -> int:
    a = run.person('owner').send('GET', f'{sw.ADMIN}/audit?kind={kind}&limit=200')
    rows = (a.json() or {}).get('events', []) if a.status == w.HTTP_OK else []
    return sum(1 for r in rows if r.get('kind') == kind)


def password_change_checks(run: Run, link: dict[str, Any]) -> list[judge.Check]:
    """A password change ends every visitor session of the link (the old cookie answers the one 404)."""
    owner = run.person('owner')
    visitor = run.open_link(link)
    new = sw.new_password()
    owner.send('PATCH', f'{run.world.lib()}/shares/links/{link["link_id"]}', json={'password': new})
    link['password'] = new
    gone = visitor.send('GET', f'{w.V}/{link["link_id"]}')
    return [
        judge.Check(
            'password_change_ends_sessions',
            'a password change ends every session of the link',
            gone.status,
            gone.status == w.HTTP_NOT_FOUND,
        )
    ]


# ------------------------------------------------------------------ headers and exposure


def headers(run: Run) -> RowResult:
    res = RowResult('headers')
    ids = standing_ids(run)
    visitor = run.visitor('keep')
    link_id = run.world.links['keep']['link_id']
    image = ids['image_id']
    samples: list[tuple[str, str, Answer]] = [
        (name, 'json', visitor.send('GET', path))
        for name, path in (
            ('link', f'{w.V}/{link_id}'),
            ('photos', f'{w.V}/{link_id}/photos'),
            ('detail', f'{w.V}/{link_id}/photos/{image}'),
        )
    ]
    samples += [
        (pic, 'picture', visitor.send('GET', f'{w.V}/{link_id}/photos/{image}/{pic}'))
        for pic in ('thumbnail', 'preview', 'full', 'download')
    ]
    samples.append(('not_found', 'json', run.anonymous().send('GET', f'{w.V}/{link_id}')))
    samples.append(
        (
            'open_404',
            'json',
            run.anonymous().send('POST', f'{w.V}/open', json={'key': secrets.token_urlsafe(32)}),
        )
    )
    samples.append(('recipient', 'json', run.person('viewer').send('GET', w.R)))
    for name, path in (
        ('page_key', '/s/'),
        ('page_link', w.LINK_ADDRESS_PAGE.format(link_id=link_id)),
    ):
        samples.append((name, 'page', run.anonymous().send('GET', path)))
    problems = {name: judge.header_problems(a.headers, kind) for name, kind, a in samples}
    bad = {k: v for k, v in problems.items() if v}
    res.add('d9_headers', 'every share answer and page carries the headers of D9', bad, not bad)
    robots = run.anonymous().send('GET', '/robots.txt')
    rp = (
        judge.robots_problems(robots.text)
        if robots.status == w.HTTP_OK
        else ['robots.txt not served']
    )
    res.add('robots', 'robots.txt disallows /s/', rp, not rp)
    res.detail['not_run'] = [
        '0 requests to another host (browser log): frontend/e2e/stubbed/test_share_page_requests.py'
    ]
    return res


def exposure(run: Run) -> RowResult:
    res = RowResult('exposure')
    owner = run.person('owner')
    remote = owner.send('GET', f'{w.API}/server/remote_access')
    checks = (remote.json() or {}).get('checks', []) if remote.status == w.HTTP_OK else []
    served = [c for c in checks if c.get('sentence') and c.get('state')]
    res.add('remote_access_page', 'the page reports its checks, each with a state and a sentence', (remote.status, len(checks)), remote.status == w.HTTP_OK and len(served) == len(checks) >= 5)  # fmt: skip
    choices = sw.need(owner.send('GET', f'{run.world.lib()}/shares/choices'), 'share choices')
    state = choices.pick('public_url')
    scheme_ok = isinstance(state, dict) and str(
        state.get('url', state.get('value', ''))
    ).startswith('https://')
    attempt = owner.send(
        'POST',
        f'{run.world.lib()}/shares/links',
        json={'target': 'album', 'album_id': run.world.ids['main_album_id'], 'expires_in_days': 1},
    )
    if attempt.status in (200, 201) and attempt.pick('link_id'):
        owner.send('DELETE', f'{run.world.lib()}/shares/links/{attempt.pick("link_id")}')
    refused = attempt.status == 409 and attempt.code in (
        'share_needs_https',
        'share_public_url_missing',
    )
    res.add('link_refused_without_https', 'a link is made only while OP_PUBLIC_URL is https (a loopback http address with its warning)',
            (scheme_ok, attempt.status), scheme_ok == (attempt.status in (200, 201)) or refused)  # fmt: skip
    res.detail['not_run'] = [
        'installer refusals and the consent sentence: tests/installer and tests/sharing/test_remote_access.py',
        "the outer-proxy example: RN15's spike",
    ]
    return res
