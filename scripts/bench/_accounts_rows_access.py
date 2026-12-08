"""Rows about who may call what: bootstrap, anonymous, isolation, csrf (lane EK13)."""

from __future__ import annotations

import json
import re
import secrets
import shlex
import subprocess  # nosec B404  fixed argv lists, no shell
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.bench import (
    _accounts_contract as contract,
    _accounts_judge as judge,
    _accounts_wire as wire,
)
from scripts.bench._accounts_ctx import KEY_PATTERN, Person, environment_with, sign_in
from scripts.bench._accounts_direct import direct
from scripts.bench._accounts_judge import verdict
from scripts.bench._test_password import generic_password


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from scripts.bench._accounts_ctx import Ctx
    from scripts.bench._accounts_http import Client

_SETUP_TOKEN = re.compile(r'/setup/([A-Za-z0-9_-]+)')
FOREIGN_ORIGIN = 'https://evil.example'
LAN_PREFLIGHT_ORIGIN = 'http://192.168.1.50:5184'


def find_setup_token(text: str) -> str | None:
    """The token of the first setup link in ``text`` (a printed line or a JSON answer), or ``None``."""
    found = _SETUP_TOKEN.search(text)
    return found.group(1) if found else None


def mask(text: str) -> str:
    """``text`` with every setup token replaced: a token is a secret and never reaches a log or a report."""
    return _SETUP_TOKEN.sub('/setup/<token>', text)


def _observation(method: str, path: str, reply: Any) -> dict[str, Any]:
    return {
        'method': method,
        'path': path,
        'status': reply.status,
        'error': reply.error,
        'code': reply.code,
    }


def collect_anonymous(
    client: Client, ops: Sequence[contract.Op], values: Mapping[str, str]
) -> tuple[list[dict[str, Any]], int]:
    """Every operation, no cookie and no key, with real path values; the count of values that were made up."""
    rows: list[dict[str, Any]] = []
    made_up = 0
    for method, template in ops:
        path, placeholders = contract.fill_path(template, values, lambda: str(uuid.uuid4()))
        made_up += len(placeholders)
        body: dict[str, Any] | None = {} if method in contract.UNSAFE else None
        reply = client.send(method, path, json=body)
        rows.append(_observation(method, template, reply))
    return rows, made_up


def csrf_case(
    client: Client,
    *,
    name: str,
    expect: str,
    method: str,
    path: str,
    headers: Mapping[str, str] | None = None,
    counter: Callable[[], Any],
    body: Any = None,
    origin: Any = None,
    send_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One request with a state counter read before and after; ``changed`` is the counter moving."""
    before = counter()
    kwargs: dict[str, Any] = dict(send_kwargs or {})
    if origin is not None:
        kwargs['origin'] = origin
    reply = client.send(method, path, json=body, headers=headers, **kwargs)
    after = counter()
    return {
        'name': name,
        'expect': expect,
        'status': reply.status,
        'error': reply.error,
        'set_cookie': any(c.startswith(wire.COOKIE) for c in reply.set_cookies),
        'acao': reply.headers.get('access-control-allow-origin'),
        'changed': before != after,
    }


# --- the live rows -------------------------------------------------------------------------------------------

JSON_UPLOAD = (
    b'\xff\xd8\xff\xd9'  # the smallest JPEG marker pair: refused before a byte of it is read
)
STREAM_SECONDS = 6.0
UPLOAD_BATCH = 50
BUILD_WAIT_TRIES = 30  # at 2 s each: a new project is ready well inside a minute
SEARCH_QUERIES = ('car', 'person', 'a dog on the beach', 'plate')


def _first_key(text: str) -> str:
    found = KEY_PATTERN.search(text)
    if not found:
        raise RuntimeError('the answer to key creation holds no key')
    return found.group(0)


ID_FIELDS = ('user_id', 'key_id', 'id')


def _first_id(body: Any) -> str:
    """The public id of an answer (``user_id`` or ``key_id``), at its top or one level down."""
    if isinstance(body, dict):
        for scope in (body, *(v for v in body.values() if isinstance(v, dict))):
            for name in ID_FIELDS:
                if isinstance(scope.get(name), str):
                    return str(scope[name])
    raise RuntimeError('the answer holds no id')


def session_user_id(client: Client) -> str:
    """The ``user_id`` of the person a client is signed in as."""
    me = client.send('GET', wire.SESSION).json() or {}
    return str((me.get('user') or {}).get('user_id', ''))


def library_wire_id(client: Client, slug: str) -> str:
    """The wire id of a library (the key's ``project_id``): the project list has none, the key page lists it."""
    projects = (client.send('GET', wire.PROJECTS).json() or {}).get('projects', [])
    names = {slug} | {p['display_name'] for p in projects if p.get('slug') == slug}
    options = (client.send('GET', wire.ACCOUNT_KEYS).json() or {}).get('library_options', [])
    found = next((o['value'] for o in options if o.get('label') in names), None)
    if found is None:
        raise RuntimeError(f'the key page lists no library for {slug}')
    return str(found)


def reauth(client: Client, person: Person) -> None:
    reply = client.send('POST', wire.REAUTH, json={'password': person.password})
    if reply.status not in (200, 204):
        raise RuntimeError(f'step-up of {person.name} answered {reply.status} {reply.error}')


def _redeem(ctx: Ctx, token: str, person: Person) -> Client:
    client = ctx.new_client()
    path = wire.SETUP_PASSWORD.format(token=token)
    reply = client.send('POST', path, json={'password': person.password})
    if reply.status != 200:
        raise RuntimeError(f'the setup link of {person.name} answered {reply.status} {reply.error}')
    return client


def _create_person(ctx: Ctx, admin: Client, person: Person, quota: int | None = None) -> None:
    body = {
        'email': person.email,
        'display_name': person.name,
        'role': 'user',
        'quota_bytes': quota,
    }
    reply = admin.send('POST', wire.ADMIN_USERS, json=body)
    token = find_setup_token(reply.text)
    if reply.status not in (200, 201) or token is None:
        raise RuntimeError(f'creating {person.name} answered {reply.status} {reply.error}')
    ctx.remember(token)
    ctx.set_session(person.name, _redeem(ctx, token, person))
    person.user_id = session_user_id(ctx.session(person.name))


def make_key_with_id(
    ctx: Ctx, name: str, scopes: Sequence[str] = wire.PERSON_SCOPES, **extra: Any
) -> tuple[str, str]:
    """A key for person ``name`` (one step-up, then the create route): its secret and its public id."""
    client = ctx.session(name)
    reauth(client, ctx.people[name])
    reply = client.send(
        'POST', wire.ACCOUNT_KEYS, json={'name': f'kit {name}', 'scopes': list(scopes), **extra}
    )
    if reply.status not in (200, 201):
        raise RuntimeError(f'key creation of {name} answered {reply.status} {reply.error}')
    found = _first_id(reply.json())
    secret = _first_key(reply.text)
    ctx.remember(secret)
    return secret, found


def make_key(ctx: Ctx, name: str, scopes: Sequence[str] = wire.PERSON_SCOPES, **extra: Any) -> str:
    return make_key_with_id(ctx, name, scopes, **extra)[0]


def add_person(ctx: Ctx, name: str, quota: int | None = None) -> Person:
    """A disposable person made through the admin route (the owner steps up first)."""
    owner = ctx.session('a')
    reauth(owner, ctx.people['a'])
    person = Person(name, f'{name}-{secrets.token_hex(3)}@example.test', generic_password())
    ctx.people[name] = person
    _create_person(ctx, owner, person, quota)
    ctx.save()
    return person


def setup_token(ctx: Ctx) -> str:
    """The owner's setup token, from ``--setup-link`` or from the CLI's own ``user setup-link``."""
    text = ctx.options.setup_link or ctx.stack.cli('user', 'setup-link').stdout
    token = find_setup_token(text)
    if token is None:
        raise RuntimeError(
            'no setup link: pass --setup-link or let ./openprocessor user setup-link print one'
        )
    ctx.remember(token)
    return token


def setup_owner(ctx: Ctx) -> Person:
    """Person ``a`` is the owner. A pending owner sets a password from the setup link; an owner who is already
    set up signs in with ``--owner-email`` and ``--owner-password-file``. The session stays in the kit's jar."""
    status = ctx.new_client().send('GET', wire.STATUS).json() or {}
    if status.get('setup_required') is True:
        owner = Person('a', 'a@example.test', generic_password())
        ctx.set_session('a', _redeem(ctx, setup_token(ctx), owner))
    else:
        options = ctx.options
        if not (options.owner_email and options.owner_password_file):
            raise RuntimeError(
                'the owner is already set up: pass --owner-email and --owner-password-file'
            )
        owner = Person('a', options.owner_email, options.owner_password_file.read_text().strip())
        ctx.set_session('a', sign_in(ctx.new_client(), owner))
    ctx.people['a'] = owner
    owner.user_id = session_user_id(ctx.session('a'))
    ctx.save()
    return owner


def run_walk(ctx: Ctx) -> bool:
    """The label-and-train walk (``--walk-cmd``) signed in as A through ``OP_API_KEY``; did it exit 0?"""
    walk = ctx.options.extra.get('walk_cmd')
    if not walk:
        raise RuntimeError('--walk-cmd (the label-and-train walk) is required')
    env = environment_with(OP_API_KEY=ctx.people['a'].key, OP_API=ctx.options.app_url)
    done = subprocess.run(  # nosec B603  the operator's own walk command; the key rides the environment
        shlex.split(str(walk)), env=env, capture_output=True, text=True, timeout=14400, check=False
    )
    return done.returncode == 0


def _library_tool(ctx: Ctx, key: str, *args: str) -> None:
    """``scripts/validation/ch4_load_library.py`` with the person's key in ``OP_API_KEY`` (never in the argv)."""
    script = Path(__file__).resolve().parents[1] / 'validation' / 'ch4_load_library.py'
    env = environment_with(OP_API_KEY=key)
    if isinstance(ctx.options.verify, str):
        env['SSL_CERT_FILE'] = ctx.options.verify
    done = subprocess.run(  # nosec B603  fixed argv
        [sys.executable, str(script), '--api', ctx.options.app_url, *args],
        env=env, capture_output=True, text=True, timeout=7200, check=False,
    )  # fmt: skip
    if done.returncode != 0:
        raise RuntimeError(tool_failure(args, done, key))


def tool_failure(args: Sequence[str], done: subprocess.CompletedProcess[str], key: str) -> str:
    """The error text of a library tool that exited non-zero: the end of its stdout and of its stderr (where
    a traceback goes), with the person's key and any setup token masked."""
    text = (
        f'{args[0]} {args[-1]} exited {done.returncode}: {done.stdout[-300:]}'
        f' | stderr: {done.stderr[-600:]}'
    )
    return mask(text.replace(key, '<key>') if key else text)


def post_when_built(client: Client, path: str, files: list[Any], key: str, **kwargs: Any) -> Any:
    """One upload POST; a project made a moment ago answers 409 project_building, so it is asked again."""
    reply = client.send('POST', path, files=files, key=key, timeout=600, **kwargs)
    for _ in range(BUILD_WAIT_TRIES):
        if reply.status != 409 or reply.error != 'project_building':
            break
        time.sleep(2.0)
        reply = client.send('POST', path, files=files, key=key, timeout=600, **kwargs)
    return reply


def upload_folder(
    client: Client, project: str, folder: Path, key: str, limit: int | None = None
) -> int:
    """The images of ``folder`` through the front's upload route, 50 at a time; the count sent."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    files = files[:limit] if limit else files
    path = wire.UPLOAD.format(project=project)
    for i in range(0, len(files), UPLOAD_BATCH):
        batch = [
            ('images', (p.name, p.read_bytes(), 'image/jpeg')) for p in files[i : i + UPLOAD_BATCH]
        ]
        reply = post_when_built(client, path, batch, key)
        if reply.status != 200:
            raise RuntimeError(f'upload answered {reply.status} {reply.error}')
    return len(files)


def row_bootstrap(ctx: Ctx) -> dict[str, Any]:
    """The owner sets up from the link (or signs in), adds B and a disposable person, and loads the public libraries."""
    a = setup_owner(ctx)
    add_person(ctx, 'b')
    ctx.people['a'].key = make_key(ctx, 'a')
    ctx.people['b'].key = make_key(ctx, 'b')
    loaded: list[str] = []
    for slug, folder in ctx.options.a_libraries:
        _library_tool(
            ctx,
            ctx.people['a'].key,
            'run',
            '--project',
            slug,
            '--folder',
            str(folder),
            '--create',
            'library',
        )
        loaded.append(slug)
    if ctx.options.a_libraries:
        ctx.slugs['a_lib'] = ctx.options.a_libraries[0][0]
    sent = 0
    if ctx.options.b_upload_folder:
        # one slug per run: a second run on the same stack does not meet 409 slug_taken
        ctx.slugs['b_lib'] = f'{ctx.people["b"].email.split("@")[0]}-coco-val'
        _library_tool(ctx, ctx.people['b'].key, 'create', '--kind', 'library', ctx.slugs['b_lib'])
        sent = upload_folder(
            ctx.session('b'), ctx.slugs['b_lib'], ctx.options.b_upload_folder, ctx.people['b'].key
        )
    ctx.save()
    ok = bool(a.user_id and ctx.people['b'].user_id and loaded)
    measured = {'a_libraries': loaded, 'b_photos_uploaded': sent, 'people': sorted(ctx.people)}
    bar = "owner set up from the link; B made by the admin route; A's kit libraries and B's upload loaded"
    return verdict(bar, measured, ok)


def harvest(ctx: Ctx) -> tuple[dict[str, str], list[str]]:
    """A's real path values (project slugs, a job id) and every id of A worth searching for in B's answers."""
    a = ctx.session('a')
    values = {'project': ctx.slugs['a_lib']}
    ids = [ctx.slugs['a_lib']]
    page = a.send(
        'GET',
        wire.TIMELINE.format(project=ctx.slugs['a_lib']),
        params={'limit': 200, **wire.TIMELINE_BUCKET},
    )
    ids += [str(i['image_id']) for i in (page.json() or {}).get('photos', []) if 'image_id' in i]
    jobs = a.send(
        'GET',
        f'{wire.PROJECTS}/{ctx.slugs["a_lib"]}/jobs',
        params={'limit': 1, **wire.TIMELINE_BUCKET},
    )
    items = (jobs.json() or {}).get('items', [])
    if items:
        values['job_id'] = str(items[0]['id'])
        ids.append(values['job_id'])
    return values, ids


API_PORT_SAMPLE = 24  # operations asked of the API process; one container exec each


def _api_port_rows(ctx: Ctx, values: Mapping[str, str]) -> list[dict[str, Any]]:
    """An evenly spaced sample of the guarded operations the app origin does not proxy, asked inside the API
    container (its own port, no credential), where they must be 401."""
    not_served = sorted(
        op for op in ctx.ops if wire.not_proxied(op[1]) and (op[0], op[1]) not in wire.PUBLIC_OPS
    )
    step = max(len(not_served) // API_PORT_SAMPLE, 1)
    rows: list[dict[str, Any]] = []
    for method, template in not_served[::step]:
        path, _ = contract.fill_path(template, values, lambda: str(uuid.uuid4()))
        body: dict[str, Any] | None = {} if method in contract.UNSAFE else None
        reply, _ = direct(
            ctx.stack,
            ctx.options.py_service,
            1,
            ctx.options.py_port,
            method,
            path,
            {'content-type': 'application/json'},
            body,
        )
        rows.append(_observation(method, template, reply))
    return rows


def row_anonymous(ctx: Ctx) -> dict[str, Any]:
    """Every operation of the served contract with no credential, and the probes."""
    values, _ = harvest(ctx)
    rows, made_up = collect_anonymous(ctx.new_client().anonymous(), ctx.ops, values)
    out = judge.judge_anonymous(rows, made_up)
    probe = ctx.new_client().anonymous()
    answers = {p: probe.send('GET', p).status for p in (*wire.PROBES, wire.METRICS)}
    probes = judge.judge_probes(answers)
    out['measured']['probes'] = probes['measured']
    api_port = judge.judge_api_port(_api_port_rows(ctx, values))
    out['measured']['api_port'] = api_port['measured']
    verdicts = {out['verdict'], probes['verdict'], api_port['verdict']}
    out['verdict'] = 'pass' if verdicts == {'pass'} else 'fail'
    return out


def _b_searches(ctx: Ctx, b: Client) -> str:
    """The answers of B's searches of every kind inside B's own library (none may name an id of A)."""
    slug = ctx.slugs['b_lib']
    calls: list[tuple[str, dict[str, Any]]] = []
    for q in SEARCH_QUERIES:
        calls += [
            (f'{wire.LIBRARY}/search', {'q': q}),
            (f'{wire.LIBRARY}/search/understand', {'q': q}),
        ]
        calls.append((f'{wire.PROJECTS}/{{project}}/search/text', {'q': q}))
    own = (
        b.send(
            'GET', wire.TIMELINE.format(project=slug), params={'limit': 1, **wire.TIMELINE_BUCKET}
        ).json()
        or {}
    )
    for item in own.get('photos', [])[:1]:
        calls.append((f'{wire.LIBRARY}/search', {'example_image_id': item['image_id']}))
        calls.append(
            (f'{wire.PROJECTS}/{{project}}/search/similar', {'image_id': item['image_id']})
        )
    return '\n'.join(b.send('GET', t.format(project=slug), params=p).text for t, p in calls)


def _event_text(ctx: Ctx, b: Client) -> str:
    """B's global event stream for a few seconds while A does something that publishes an event."""
    box: list[str] = []
    reader = threading.Thread(target=lambda: box.append(b.stream_text(wire.EVENTS, STREAM_SECONDS)))
    reader.start()
    a = ctx.session('a')
    a.send('PATCH', f'{wire.PROJECTS}/{ctx.slugs["a_lib"]}', json={})
    reader.join(STREAM_SECONDS + 15)
    return ''.join(box)


def row_isolation(ctx: Ctx) -> dict[str, Any]:
    """B calls every operation with A's real ids; B's searches and event stream hold none of A's ids."""
    values, a_ids = harvest(ctx)
    b = ctx.session('b')
    rows: list[dict[str, Any]] = []
    for method, template in ctx.ops:
        if judge.isolation_expectation(template) == 'skip':
            continue
        path, _ = contract.fill_path(template, values, lambda: str(uuid.uuid4()))
        body: dict[str, Any] | None = {} if method in contract.UNSAFE else None
        rows.append(_observation(method, template, b.send(method, path, json=body)))
    listed = b.send('GET', wire.PROJECTS).text
    leaks = judge.find_leaks('\n'.join([listed, _b_searches(ctx, b), _event_text(ctx, b)]), a_ids)
    return judge.judge_isolation(rows, leaks)


READ_CLOCKS = (
    'last_seen_at',
    'last_used_at',
)  # move with the counter's own reads, not with a request


def _without_clocks(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_clocks(v) for k, v in value.items() if k not in READ_CLOCKS}
    if isinstance(value, list):
        return [_without_clocks(v) for v in value]
    return value


def _counter(ctx: Ctx, client: Client) -> Callable[[], Any]:
    """What an accepted request would change: A's projects, sessions and keys, and the library's photo count."""

    def read() -> Any:
        parts = [client.send('GET', wire.PROJECTS).text]
        parts += [
            json.dumps(_without_clocks(client.send('GET', p).json()), sort_keys=True)
            for p in (wire.ACCOUNT_SESSIONS, wire.ACCOUNT_KEYS)
        ]
        stats = (
            client.send('GET', wire.PROJECT_STATS.format(project=ctx.slugs['a_lib'])).json() or {}
        )
        (stats.get('disk') or {}).pop('computed_at', None)  # a clock that moves without any request
        parts.append(json.dumps(stats, sort_keys=True))
        return parts

    return read


def row_csrf(ctx: Ctx) -> dict[str, Any]:
    """Cross-site, null and other-port origins refused on 20 sampled routes and the upload; app origin, keys and CORS."""
    a = ctx.session('a')
    count = _counter(ctx, a)
    cases: list[dict[str, Any]] = []
    sampled = contract.sample_unsafe([op for op in ctx.ops if not wire.not_proxied(op[1])], 20)
    key = ctx.people['a'].key
    cross: list[tuple[str, dict[str, str], Any]] = [
        ('foreign origin', {}, FOREIGN_ORIGIN),
        ('origin null', {}, 'null'),
        ('other localhost port', {}, 'http://localhost:9999'),
        ('cross-site fetch metadata', {'Sec-Fetch-Site': 'cross-site'}, None),
    ]
    for method, template in sampled:
        path = template.replace('{project}', ctx.slugs['a_lib'])
        path = re.sub(r'\{[^}]+\}', str(uuid.uuid4()), path)
        name, headers, origin = cross[len(cases) % len(cross)]
        cases.append(csrf_case(a, name=f'{name}: {method} {template}', expect='refused', method=method,
                               path=path, headers=headers, origin=origin, counter=count, body={}))  # fmt: skip
    upload = wire.UPLOAD.format(project=ctx.slugs['a_lib'])
    cases.append(csrf_case(a, name='foreign origin: front upload', expect='refused', method='POST', path=upload,
                           origin=FOREIGN_ORIGIN, counter=count,
                           send_kwargs={'files': [('images', ('x.jpg', JSON_UPLOAD, 'image/jpeg'))]}))  # fmt: skip
    login = {'email': ctx.people['a'].email, 'password': ctx.people['a'].password}
    cases.append(csrf_case(ctx.new_client(), name='login csrf', expect='refused', method='POST', path=wire.LOGIN,
                           origin=FOREIGN_ORIGIN, counter=lambda: 0, body=login))  # fmt: skip
    method, template = sampled[0]
    path = re.sub(r'\{[^}]+\}', str(uuid.uuid4()), template)
    cases.append(csrf_case(a, name='app origin passes the check', expect='allowed', method=method, path=path,
                           counter=lambda: 0, body={}))  # fmt: skip
    cases.append(csrf_case(ctx.new_client().anonymous(), name='key from a foreign origin', expect='allowed',
                           method=method, path=path, origin=FOREIGN_ORIGIN, counter=lambda: 0, body={},
                           send_kwargs={'key': key}))  # fmt: skip
    cases.append(csrf_case(ctx.new_client().anonymous(), name='preflight from a LAN address', expect='no_allow',
                           method='OPTIONS', path=wire.PROJECTS, origin=None, counter=lambda: 0,
                           headers={'Origin': LAN_PREFLIGHT_ORIGIN, 'Access-Control-Request-Method': 'POST'}))  # fmt: skip
    return judge.judge_csrf(cases)
