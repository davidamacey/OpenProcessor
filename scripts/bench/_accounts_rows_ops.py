"""Rows about running the accounts: upgrade, audit, restore, headers, zap, bind_cost, gateway, proxy_address (lane EK13)."""

from __future__ import annotations

import json
import re
import secrets
import shlex
import shutil
import subprocess  # nosec B404  fixed argv lists, no shell
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx

from scripts.bench import (
    _accounts_judge_ops as judge,
    _accounts_sources as sources,
    _accounts_wire as wire,
)
from scripts.bench._accounts_ctx import TREE
from scripts.bench._accounts_rows_access import (
    add_person,
    make_key_with_id,
    reauth,
    run_walk,
    setup_owner,
)
from scripts.bench._accounts_rows_creds import creds, token_of


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from scripts.bench._accounts_ctx import Ctx

COUNTS_SQL = (
    "select table_name, (xpath('/row/c/text()', query_to_xml(format('select count(*) as c from %I.%I', "
    "table_schema, table_name), false, true, '')))[1]::text::bigint from information_schema.tables "
    "where table_schema = 'public' and table_type = 'BASE TABLE'"
)
ZAP_IMAGE = 'ghcr.io/zaproxy/zaproxy@sha256:d0fa70b1d435b883ed66ab97f8b50a5406dc75e9fbaeef80a8884293c8f9437c'  # :stable
ZAP_TIMEOUT = 3600.0
ZAP_SKIP_URLS = ('logout', 'revoke', 'lock')  # a scan must not sign itself out or lock anything
ZAP_EXCLUDED_HOSTS = (
    'dex:5556',
)  # the third-party OIDC test provider the sign-in redirect reaches: not ours to scan
SUB_PATHS = ('/grafana/', '/prometheus/', '/mlflow/')
GATEWAY_UPSTREAMS = {  # sub-path: (the compose service nginx proxies it to, the profile of docker-compose.yml that has it)
    '/grafana/': ('grafana', 'monitoring'),
    '/prometheus/': ('prometheus', 'monitoring'),
    '/mlflow/': ('curation-mlflow', 'training'),
}
BIND_ITERATIONS = 400
DEFAULT_PAGES = ('/', '/login', '/account')
KEEP_NAMES = ('new_rows_per_s', 'old_rows_per_s')
CSP_SCRIPT = """
import json, sys
from playwright.sync_api import sync_playwright
base, pages = sys.argv[1], json.loads(sys.argv[2])
out = {}
with sync_playwright() as p:
    browser = p.chromium.launch()
    context = browser.new_context(ignore_https_errors=True)
    for path in pages:
        page = context.new_page()
        seen = []
        page.on('console', lambda m, seen=seen: seen.append(m.text) if 'Content Security Policy' in m.text else None)
        page.goto(base + path, wait_until='networkidle')
        out[path] = seen
        page.close()
    browser.close()
print(json.dumps(out))
"""


def counts(ctx: Ctx) -> dict[str, int]:
    return {name: int(n) for name, n in ctx.stack.psql(COUNTS_SQL)}


def _command(ctx: Ctx, text: str) -> None:
    """An operator's command (the chapter's backup and restore tools) run under this compose project."""
    out = ctx.stack.run(
        ['env', f'COMPOSE_PROJECT_NAME={ctx.stack.project}', *shlex.split(text)], 3600.0
    )
    if out.returncode != 0:
        raise RuntimeError(f'{shlex.split(text)[0]} exited {out.returncode}')


def row_upgrade(ctx: Ctx) -> dict[str, Any]:
    """The database restored from the previous chapter's dump, migrated, set up and walked (the stack runs on this branch)."""
    before = counts(ctx)
    anonymous = ctx.new_client().anonymous().send('GET', wire.PROJECTS)
    owner = setup_owner(ctx)
    after = counts(ctx)
    o: dict[str, Any] = {
        'before_setup': (anonymous.status, anonymous.error),
        'setup_link': bool(owner.user_id),
        'count_differences': judge.row_count_differences(before, after),
        'tables_before': len(before),
        'projects_without_owner': int(
            ctx.stack.query(
                'select count(*) from projects p where not exists '
                "(select 1 from project_members m where m.project_id = p.id and m.role = 'owner')"
            )[0][0]
        ),
        'walk_ok': run_walk(ctx),
    }
    return judge.judge_upgrade(o)


def _scenario_counts(ctx: Ctx, kinds: Sequence[str]) -> dict[str, int | None]:
    """Run each kind's scenario against a disposable person and count the rows it left; ``None``: another row owns it."""
    owner = ctx.session('a')
    victim = add_person(ctx, 'au1')
    client = ctx.session('au1')

    def rows(kind: str) -> int:
        return int(
            ctx.stack.query(
                'select count(*) from audit_events where kind = {k} and subject_user_key = (select user_key from users where email = {e})',
                k=kind,
                e=victim.email,
            )[0][0]
        )

    def step(kind: str, run: Any) -> int:
        before = rows(kind)
        run()
        return rows(kind) - before

    uid = victim.user_id
    reauth(client, victim)
    reauth(owner, ctx.people['a'])
    actions: dict[str, Any] = {
        'sign_in': lambda: ctx.fresh_session('au1'),
        'sign_in_failed': lambda: ctx.new_client().send(
            'POST', wire.LOGIN, json={'email': victim.email, 'password': 'x' * 20}
        ),
        'reauth': lambda: reauth(client, victim),
        'pin_set': lambda: client.send('PUT', wire.ACCOUNT_PIN, json={'pin': '135790'}),
        'pin_failed': lambda: client.send('POST', wire.ACCOUNT_UNLOCK, json={'pin': '000000'}),
        'api_key_created': lambda: client.send(
            'POST', wire.ACCOUNT_KEYS, json={'name': 'audit', 'scopes': ['library.read']}
        ),
        'user_changed': lambda: owner.send(
            'PATCH', f'{wire.ADMIN_USERS}/{uid}', json={'display_name': 'renamed'}
        ),
        'user_disabled': lambda: owner.send(
            'PATCH', f'{wire.ADMIN_USERS}/{uid}', json={'state': 'disabled'}
        ),
        'user_enabled': lambda: owner.send(
            'PATCH', f'{wire.ADMIN_USERS}/{uid}', json={'state': 'active'}
        ),
        'setup_link_issued': lambda: owner.send('POST', f'{wire.ADMIN_USERS}/{uid}/setup_link'),
        'user_delete_scheduled': lambda: owner.send('DELETE', f'{wire.ADMIN_USERS}/{uid}'),
        'user_delete_cancelled': lambda: owner.send('POST', f'{wire.ADMIN_USERS}/{uid}/restore'),
    }
    found: dict[str, int | None] = {k: step(k, run) for k, run in actions.items() if k in kinds}
    found.update(
        {k: None for k in kinds if k not in found}
    )  # session, passkey, locked, oidc, owner, rate and tick kinds
    return found


def row_audit(ctx: Ctx) -> dict[str, Any]:
    refused = ctx.stack.psql_raw(
        "set role op_app; select op_bind_scope('deployment', null, 'system', null); "
        'update audit_events set detail = detail where event_key = (select min(event_key) from audit_events); '
        'delete from audit_events where event_key = (select min(event_key) from audit_events)'
    )
    rows = '\n'.join(r[0] for r in ctx.stack.psql('select to_jsonb(e)::text from audit_events e'))
    secrets = [s for s in ctx.secrets_issued() if s] + [p.email for p in ctx.people.values()]
    logs = '\n'.join(
        ctx.stack.logs(svc)
        for svc in ctx.options.extra.get('log_services', ('api', 'front', 'cropwright'))
    )
    o: dict[str, Any] = {
        'counts': _scenario_counts(ctx, wire.AUDIT_KINDS),
        'mutation_refused': refused.returncode != 0,
        'secret_hits': sum(rows.count(s) for s in secrets),
        'log_hits': sum(logs.count(s) for s in ctx.secrets_issued()),
    }
    return judge.judge_audit(o, wire.AUDIT_KINDS)


def _audit_rows(ctx: Ctx, email: str) -> int:
    return int(
        ctx.stack.query(
            'select count(*) from audit_events where subject_user_key = (select user_key from users where email = {e})',
            e=email,
        )[0][0]
    )


def _add_passkey_row(ctx: Ctx, email: str) -> None:
    """A credential row made through SQL: a real ceremony needs a browser (the passkeys row makes those). What a
    restore must keep is the row, so the row is what is counted."""
    ctx.stack.query(
        'insert into passkeys (user_key, credential_id, public_key, sign_count, backup_eligible, backed_up, name) '
        "values ((select user_key from users where email = {e}), decode({cid}, 'hex'), decode({pk}, 'hex'), 0, "
        "false, false, 'restore kit') returning 1",
        e=email,
        cid=secrets.token_hex(16),
        pk=secrets.token_hex(32),
    )


def _passkey_rows(ctx: Ctx, email: str) -> int:
    return int(
        ctx.stack.query(
            "select count(*) from passkeys where name = 'restore kit' and user_key = (select user_key from users where email = {e})",
            e=email,
        )[0][0]
    )


def row_restore(ctx: Ctx) -> dict[str, Any]:
    """Back up; then (all after the backup point) revoke a key, add a passkey row and change the password; restore the
    backup point: the accounts must stay as they are now, not as they were at the backup. Then a restore onto a fresh install."""
    extra = ctx.options.extra
    if not all(extra.get(k) for k in ('backup_cmd', 'restore_cmd', 'fresh_restore_cmd')):
        raise RuntimeError(
            "--backup-cmd, --restore-cmd and --fresh-restore-cmd (the backup chapter's tools) are required"
        )
    person = add_person(ctx, 'rs1')
    old_password = person.password
    key, key_id = make_key_with_id(ctx, 'rs1', ['library.read'])
    _command(ctx, extra['backup_cmd'])
    client = ctx.session('rs1')
    reauth(client, person)
    client.send('DELETE', f'{wire.ACCOUNT_KEYS}/{key_id}')
    _add_passkey_row(ctx, person.email)
    new_password = old_password[::-1] + 'Z9'
    client.send(
        'POST',
        wire.ACCOUNT_PASSWORD,
        json={'current_password': old_password, 'new_password': new_password},
    )
    person.password = new_password
    audit_before = _audit_rows(ctx, person.email)
    _command(ctx, extra['restore_cmd'])
    anonymous = ctx.new_client().anonymous()
    o: dict[str, Any] = {
        'new_password_works': ctx.new_client()
        .send('POST', wire.LOGIN, json=creds(ctx, 'rs1'))
        .status
        == 200,
        'old_password_refused': ctx.new_client()
        .send('POST', wire.LOGIN, json={'email': person.email, 'password': old_password})
        .status
        == 401,
        'sessions_ended': client.send('GET', wire.SESSION).status == 401,
        'revoked_key_stays_revoked': anonymous.send(
            'GET', wire.PROJECTS, key=key, origin=None
        ).status
        == 401,
        'passkey_stays': _passkey_rows(ctx, person.email) == 1,
        'audit_kept': _audit_rows(ctx, person.email) >= audit_before,
    }
    _command(ctx, extra['fresh_restore_cmd'])
    o['fresh_owner_signs_in'] = (
        ctx.new_client().send('POST', wire.LOGIN, json=creds(ctx, 'a')).status == 200
    )
    return judge.judge_restore(o)


def row_headers(ctx: Ctx) -> dict[str, Any]:
    pages = list(ctx.options.extra.get('pages') or DEFAULT_PAGES)
    url = urlparse(ctx.options.app_url)
    plain = httpx.get(f'http://{url.hostname}:{url.port}/', follow_redirects=False, timeout=30)
    client = ctx.new_client().anonymous()
    expect_hsts = bool(ctx.options.extra.get('expect_hsts', True))
    findings = {
        p: judge.header_problems(dict(client.send('GET', p).headers), hsts=expect_hsts)
        for p in pages
    }
    frontend = TREE / 'frontend'
    shot = subprocess.run(  # nosec B603  fixed argv; the page list is the kit's own
        [str(frontend / 'e2e/.venv/bin/python'), '-c', CSP_SCRIPT, ctx.options.app_url, json.dumps(pages)],
        cwd=frontend, capture_output=True, text=True, timeout=1800, check=False,
    )  # fmt: skip
    violations = (
        json.loads(shot.stdout.strip().splitlines()[-1])
        if shot.returncode == 0
        else {'browser': ['did not run']}
    )
    o = {
        'redirect': (plain.status_code, plain.headers.get('location', '')),
        'pages': findings,
        'csp_violations': violations,
    }
    return judge.judge_headers(o)


def zap_exclusion_options() -> list[str]:
    """ZAP's global exclude list (https://www.zaproxy.org/docs/desktop/addons/network/options/ ``globalexcludeurl``): the
    URLs a scan must not request, and the hosts that are not part of the app."""
    patterns = [f'.*/{u}.*' for u in ZAP_SKIP_URLS] + [
        f'https?://{re.escape(h)}/.*' for h in ZAP_EXCLUDED_HOSTS
    ]
    return [f'-config globalexcludeurl.url_list.url({i}).regex={p}' for i, p in enumerate(patterns)]


def _zap(ctx: Ctx, script: str, *args: str) -> None:
    folder = ctx.work / 'zap'
    skip = zap_exclusion_options()
    cookie = (
        '-config replacer.full_list(0).description=session -config replacer.full_list(0).enabled=true '
        '-config replacer.full_list(0).matchtype=REQ_HEADER -config replacer.full_list(0).matchstr=Cookie '
        f'-config replacer.full_list(0).replacement={wire.COOKIE}={token_of(ctx.session("zap1"))}'
    )
    options = ' '.join(['-config connection.sslAcceptAll=true', cookie, *skip])
    network = ctx.options.extra.get('zap_network') or f'{ctx.stack.project}_verify_net'
    argv = [
        'docker',
        'run',
        '--rm',
        '--network',
        network,
        '-v',
        f'{folder}:/zap/wrk:rw',
        ZAP_IMAGE,
        script,
        *args,
        '-z',
        options,
    ]
    out = ctx.stack.run(argv, ZAP_TIMEOUT)
    if out.returncode not in (
        0,
        1,
        2,
    ):  # 1 and 2 are WARN and FAIL counts: the verdict reads the report
        raise RuntimeError(f'{script} exited {out.returncode}')


def row_zap(ctx: Ctx) -> dict[str, Any]:
    """The baseline scan of the app (modern spider for the SPA) and the passive API scan, as a disposable person."""
    folder = ctx.work / 'zap'
    folder.mkdir(parents=True, exist_ok=True)
    add_person(ctx, 'zap1')
    exceptions = (
        json.loads(ctx.options.extra['zap_exceptions'].read_text())
        if ctx.options.extra.get('zap_exceptions')
        else {}
    )
    origin = str(ctx.options.extra.get('zap_target') or ctx.options.origin)
    _zap(ctx, 'zap-baseline.py', '-t', origin, '-j', '-J', 'app.json')
    alerts = judge.zap_alerts(json.loads((folder / 'app.json').read_text()))
    scans = 1
    for name in ('curation', 'core'):
        shutil.copy(
            TREE / 'contracts' / 'openapi' / f'{name}.json',
            folder / f'{name}.json',
        )
        _zap(
            ctx,
            'zap-api-scan.py',
            '-t',
            f'/zap/wrk/{name}.json',
            '-f',
            'openapi',
            '-S',
            '-O',
            origin,
            '-J',
            f'api_{name}.json',
        )
        alerts += judge.zap_alerts(json.loads((folder / f'api_{name}.json').read_text()))
        scans += 1
    return judge.judge_zap(alerts, exceptions, scans)


def _timings(ctx: Ctx, bind: str, read: str) -> list[float]:
    """Milliseconds of ``BIND_ITERATIONS`` runs of (bind, read) as the application role, timed inside the database."""
    block = (
        "set role op_app; do $$ declare t0 timestamptz; ds float8[] := '{}'; begin "
        f'for i in 1..{BIND_ITERATIONS} loop t0 := clock_timestamp(); {bind}; {read}; '
        'ds := ds || (extract(epoch from clock_timestamp() - t0) * 1000)::float8; end loop; '
        "raise notice 'MS %', ds; end $$"
    )
    out = ctx.stack.psql_raw(block)
    found = re.search(r'MS \{([^}]*)\}', out.stderr + out.stdout)
    if not found:
        raise RuntimeError(f'the timing block printed no samples: {out.stderr.strip()[:200]}')
    return [float(x) for x in found.group(1).split(',')]


def row_bind_cost(ctx: Ctx) -> dict[str, Any]:
    """The binding of this branch against the previous one (a direct ``set_config``), on the replica, as ``op_app``."""
    pid = ctx.stack.query('select id from projects order by created_at limit 1')[0][0]
    ukey = int(ctx.stack.query('select user_key from users where is_owner')[0][0])
    new = f"perform op_bind_scope('project', {judge_literal(pid)}::uuid, 'user', {ukey})"
    old = f"perform set_config('op.scope', 'project', true), set_config('op.project_id', {judge_literal(pid)}, true)"
    reads = {}
    for name, path in (ctx.options.extra.get('bind_reads') or {'representative': None}).items():
        sql = (
            path.read_text().strip().rstrip(';')
            if path
            else 'select count(*) from (select 1 from photos limit 50) s'
        )
        read = f'perform ({sql})' if path is None else f'execute {judge_literal(sql)}'
        reads[name] = (_timings(ctx, new, read), _timings(ctx, old, read))
    keep_file = ctx.options.extra.get('bulk_keep_json')
    keep = json.loads(keep_file.read_text()) if keep_file else {}
    return judge.judge_bind_cost(reads, {k: float(v) for k, v in keep.items() if k in KEEP_NAMES})


def judge_literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def missing_upstreams(ctx: Ctx) -> dict[str, str]:
    """Per sub-path, why no upstream stands behind it: the service nginx proxies to is not running in the stack
    (its compose profile is off and ``compose.gateway-upstreams.yml`` is not added)."""
    running = set(ctx.stack.compose('ps', '--format', '{{.Service}}').stdout.split())
    return {
        path: f'no running service "{service}" (profile "{profile}", or docker/test/compose.gateway-upstreams.yml)'
        for path, (service, profile) in GATEWAY_UPSTREAMS.items()
        if service not in running
    }


def row_gateway(ctx: Ctx) -> dict[str, Any]:
    add_person(ctx, 'gw1')
    answers: dict[str, dict[str, int]] = {}
    clients = {
        'anonymous': ctx.new_client().anonymous(),
        'person': ctx.session('gw1'),
        'owner': ctx.session('a'),
    }
    for path in SUB_PATHS:
        answers[path] = {who: c.send('GET', path).status for who, c in clients.items()}
    return judge.judge_gateway(answers, missing_upstreams(ctx))


def _senders(
    ctx: Ctx, body: dict[str, str]
) -> list[Callable[[Mapping[str, str]], tuple[str, int]]]:
    """One sender per caller: a container on each Docker network the edge serves (``--client-service``), else a
    host client per ``--client-address``."""
    extra = ctx.options.extra
    services = extra.get('client_services') or []
    if services:
        url = extra.get('client_url') or sources.edge_url(ctx)
        return [
            sources.container_sender(ctx.stack, s, url, wire.LOGIN, body, ctx.options.origin)
            for s in services
        ]
    addresses = extra.get('client_addresses') or ('127.0.0.2', '127.0.0.3')
    return [sources.host_sender(ctx, a, wire.LOGIN, body) for a in addresses]


def row_proxy_address(ctx: Ctx) -> dict[str, Any]:
    forged = '203.0.113.9'
    person = add_person(ctx, 'px1')
    senders = _senders(ctx, creds(ctx, 'px1'))
    sent = [send({}) for send in senders]
    forged_from = senders[0]({'X-Forwarded-For': forged})
    addresses = [source for source, _ in sent]
    rows = ctx.stack.query(
        "select host(ip) from audit_events where kind = 'sign_in' and subject_user_key = "
        '(select user_key from users where email = {e}) order by event_key desc limit {n}',
        e=person.email,
        n=len(senders) + 1,
    )
    seen = [r[0] for r in rows]
    listed = ctx.session('px1').send('GET', wire.ACCOUNT_SESSIONS, params={'limit': 50}).text
    shown = [a for a in addresses if a in listed]
    return judge.judge_proxy(
        seen[1:],
        addresses[::-1],
        forged,
        seen[0] if seen else None,
        shown,
        statuses=[status for _, status in [*sent, forged_from]],
    )
