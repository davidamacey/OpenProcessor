"""Rows about data: jobs, quota, locked (lane EK13). Judged in ``_accounts_judge_data``."""

from __future__ import annotations

import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from scripts.bench import (
    _accounts_contract as contract,
    _accounts_judge_data as judge,
    _accounts_wire as wire,
)
from scripts.bench._accounts_rows_access import (
    _library_tool,
    add_person,
    make_key,
    post_when_built,
    reauth,
    run_walk,
)


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from scripts.bench._accounts_ctx import Ctx, Person
    from scripts.bench._accounts_http import Client

SOURCE_ROOTS_SET = 204
KEY_TICK_SECONDS = 120.0
TICK_POLL_SECONDS = 5.0
IMAGE_SUFFIXES = ('.jpg', '.jpeg', '.png')
PARALLEL_UPLOADS = 20
MARGIN_FILES = 2
ERASE_WAIT_SECONDS = 20.0  # the erase is a job: about 1 s in practice
ERASE_POLL_SECONDS = 1.0
PLACEHOLDER = re.compile(r'\{([^}]+)\}')


def _sql_one(ctx: Ctx, template: str, **params: str | int) -> str:
    rows = ctx.stack.query(template, **params)
    return rows[0][0] if rows else ''


def _user_key(ctx: Ctx, name: str) -> str:
    return _sql_one(
        ctx, 'select user_key from users where email = {email}', email=ctx.people[name].email
    )


def _first_number(obj: Any, needle: str) -> int | None:
    """The first integer under a key containing ``needle`` (the served usage sentence's number)."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if needle in key and isinstance(value, int) and not isinstance(value, bool):
                return value
            found = _first_number(value, needle)
            if found is not None:
                return found
    return None


def _job_probe(ctx: Ctx, name: str) -> str:
    """Make a library for ``name``, stop the jobs worker, queue one job of theirs; the job's id."""
    client = ctx.session(name)
    slug = f'jobs-{name}'
    client.send('POST', wire.PROJECTS, json={'slug': slug, 'display_name': slug, 'kind': 'library'})
    ctx.stack.compose('stop', 'jobs-worker')
    reply = client.send(
        'POST', f'{wire.LIBRARY.format(project=slug)}/events/rebuild', json={'scope': 'all'}
    )
    ids = [v for v in (reply.json() or {}).values() if isinstance(v, str) and len(v) == 36]
    if not ids:
        raise RuntimeError(f'queueing a job for {name} answered {reply.status} {reply.error}')
    return ids[0]


def _failure_code(ctx: Ctx, job_id: str, want: str) -> str | None:
    """Start the worker and wait (bounded) for the job to end; ``want`` if its record names that code."""
    ctx.stack.compose('start', 'jobs-worker')
    deadline = time.monotonic() + KEY_TICK_SECONDS
    while time.monotonic() < deadline:
        row = _sql_one(ctx, 'select to_jsonb(j)::text from jobs j where id = {id}', id=job_id)
        if want in row:
            return want
        time.sleep(TICK_POLL_SECONDS)
    return None


def row_jobs(ctx: Ctx) -> dict[str, Any]:
    """A runs the label-and-train walk; the job rows, claims and keys are read from the database as the owner role."""
    a_key = _user_key(ctx, 'a')
    if not run_walk(ctx):
        raise RuntimeError('the walk did not exit 0')
    jobs: dict[str, dict[str, bool]] = {}
    for kind, needle in (('bulk_ingest', 'ingest'), ('vlm', 'vlm'), ('training', 'train')):
        mine, total, member = (
            int(x)
            for x in ctx.stack.query(
                'select count(*) filter (where requested_by_user_key = {a}), count(*), '
                'count(*) filter (where exists (select 1 from project_members m '
                'where m.project_id = j.project_id and m.user_key = {a})) from jobs j where kind like {pattern}',
                a=int(a_key),
                pattern=f'%{needle}%',
            )[0]
        )
        claims = ctx.stack.query(
            'select count(*) filter (where actor_user_key = {a}), '
            'count(*) filter (where actor_user_key is not null and actor_user_key <> {a}) from claims',
            a=int(a_key),
        )[0]
        if total:
            jobs[kind] = {
                'requested_by_is_a': mine == total,
                'library_is_a': member == total,
                'actor_is_a': int(claims[0]) > 0 and int(claims[1]) == 0,
                'key_revoked_within_tick': _keys_revoked(ctx),
            }
    removed, disabled = add_person(ctx, 'r1'), add_person(ctx, 'd2')
    r_job = _job_probe(ctx, 'r1')
    ctx.stack.query('delete from project_members where user_key = {u}', u=int(_user_key(ctx, 'r1')))
    got_removed = _failure_code(ctx, r_job, wire.NOT_A_MEMBER)
    d_job = _job_probe(ctx, 'd2')
    owner = ctx.session('a')
    reauth(owner, ctx.people['a'])
    owner.send('PATCH', f'{wire.ADMIN_USERS}/{disabled.user_id}', json={'state': 'disabled'})
    got_disabled = _failure_code(ctx, d_job, wire.USER_NOT_ACTIVE)
    del removed
    return judge.judge_jobs({'jobs': jobs, 'removed': got_removed, 'disabled': got_disabled})


def _keys_revoked(ctx: Ctx) -> bool:
    """No live job key is left once its job has ended (polled across one periodic tick)."""
    deadline = time.monotonic() + KEY_TICK_SECONDS
    sql = (
        'select count(*) from api_keys k join jobs j on j.id = k.job_id '
        "where k.kind = 'job' and k.revoked_at is null and j.status in ('completed','failed','cancelled','interrupted')"
    )
    while time.monotonic() < deadline:
        if _sql_one(ctx, sql) == '0':
            return True
        time.sleep(TICK_POLL_SECONDS)
    return False


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def _usage(client: Client) -> int | None:
    return _first_number(client.send('GET', wire.ACCOUNT_USAGE).json(), 'used')


def row_quota(ctx: Ctx) -> dict[str, Any]:
    """A fresh person at 200 MB (or 60 percent of the public set when it is smaller) uploads until the limit."""
    folder = ctx.options.b_upload_folder
    if folder is None:
        raise RuntimeError('--b-upload-folder (the public images) is required')
    files = _images(folder)
    quota = min(200 * 1024 * 1024, int(sum(f.stat().st_size for f in files) * 0.6))
    person = add_person(ctx, 'q1', quota=quota)
    person.key = make_key(ctx, 'q1')
    slug = f'{person.email.split("@")[0]}-quota'  # one slug per run: a second run does not meet 409 slug_taken
    _library_tool(ctx, person.key, 'create', '--kind', 'library', slug)
    client, sent, size = ctx.session('q1'), [], 0
    for f in files:
        if size + f.stat().st_size > quota - MARGIN_FILES * f.stat().st_size:
            break
        sent.append(f)
        size += f.stat().st_size
    batch = ctx.new_client().anonymous()
    path = wire.UPLOAD.format(project=slug)

    def put(group: list[Path]) -> Any:
        parts = [('images', (f.name, f.read_bytes(), 'image/jpeg')) for f in group]
        return post_when_built(batch, path, parts, person.key, origin=None)

    stored_ids: list[str] = []
    for i in range(0, len(sent), 50):
        stored_ids += stored_image_ids(put(sent[i : i + 50]))
    before = _usage(client)
    rest = [f for f in files if f not in sent]
    over = put(rest[: max(1, (quota - size) // max(1, rest[0].stat().st_size) + 5)])
    after_over = _usage(client)
    singles = rest[-PARALLEL_UPLOADS:]
    with ThreadPoolExecutor(PARALLEL_UPLOADS) as pool:
        results = list(pool.map(lambda f: put([f]), singles))
    accepted = sum(
        f.stat().st_size for f, r in zip(singles, results, strict=True) if stored_image_ids(r)
    )
    usage = _usage(client)
    o: dict[str, Any] = {
        'quota_bytes': quota, 'over_status': over.status, 'over_error': over.error,
        'kept_after_413': None if before is None or after_over is None else after_over - before,
        'parallel_usage': usage, 'usage': usage, 'uploaded_sum': size + accepted,
        'folder_counted': _folder_counted(ctx, person, client, slug),
        'erase_lowered': _erase_lowers(client, slug, stored_ids[:1]),
    }  # fmt: skip
    return judge.judge_quota(o)


def grant_source_roots(ctx: Ctx, person: Person) -> bool:
    """Let ``person`` ingest from every folder the install offers (``PUT /admin/users/{id}/source_roots``, a
    step-up route of the owner); ``False`` when the install offers none, so a folder ingest cannot be tried."""
    owner = ctx.session('a')
    offered = owner.send('GET', wire.ADMIN_SOURCE_ROOTS)
    roots = [r['root_name'] for r in (offered.json() or {}).get('roots', [])]
    if not roots:
        return False
    reauth(owner, ctx.people['a'])
    path = wire.USER_SOURCE_ROOTS.format(user_id=person.user_id)
    granted = owner.send('PUT', path, json={'root_names': roots})
    if granted.status != SOURCE_ROOTS_SET:
        raise RuntimeError(
            f'the source folders of {person.name} answered {granted.status} {granted.error}'
        )
    return True


def _folder_counted(ctx: Ctx, person: Person, client: Client, slug: str) -> bool | None:
    folder = ctx.options.extra.get('quota_folder')
    if not folder or not grant_source_roots(ctx, person):
        return None
    before = _usage(client)
    _library_tool(ctx, person.key, 'run', '--project', slug, '--folder', str(folder))
    return _usage(client) != before


def stored_image_ids(reply: Any) -> list[str]:
    """The image ids the front stored from one upload answer: a 200 also carries a per-file ``failed`` result
    (``quota_exceeded``) for the files that lost a race inside the quota check, and those hold no bytes."""
    if reply.status != 200:
        return []
    results = (reply.json() or {}).get('results', [])
    return [
        str(r['image_id']) for r in results if r.get('status') == 'success' and r.get('image_id')
    ]


def _erase_lowers(client: Client, slug: str, uploaded_ids: Sequence[str]) -> bool | None:
    """Erase one uploaded photo (a folder photo is never counted); the usage moves when the erase job ends."""
    if not uploaded_ids:
        return None
    lib = wire.LIBRARY.format(project=slug)
    before = _usage(client)
    client.send(
        'POST', f'{lib}/photos/trash', json={'selection': {'image_ids': list(uploaded_ids[:1])}}
    )
    client.send('POST', f'{lib}/trash/empty', json={'confirm_count': 1})
    deadline = time.monotonic() + ERASE_WAIT_SECONDS
    while before is not None:
        after = _usage(client)
        if after is not None and after < before:
            return True
        if time.monotonic() >= deadline:
            break
        time.sleep(ERASE_POLL_SECONDS)
    return False


SURFACE_PARTS = {
    'memories': '/library/memories', 'places': '/library/places', 'map': '/library/map',
    'people': '/library/people', 'timeline_counts': '/library/timeline/buckets',
    'duplicates': '/library/duplicates', 'exports': '/library/exports', 'prints': '/library/prints',
}  # fmt: skip


def _surface_texts(ctx: Ctx, a: Client, locked: list[str]) -> dict[str, str]:
    """What every surface answers while the folder is unlocked; each text is searched for the locked ids."""
    slug = ctx.slugs['a_lib']
    texts: dict[str, list[str]] = {name: [] for name in judge.LOCKED_SURFACES}
    for spec in ctx.specs:
        for method, template in contract.photo_list_ops(spec):
            if 'locked' not in template and set(PLACEHOLDER.findall(template)) <= {'project'}:
                texts['photo_lists'].append(
                    a.send(
                        method,
                        template.format(project=slug),
                        params={'limit': 200, **wire.TIMELINE_BUCKET},
                    ).text
                )
    for method, template in ctx.ops:
        for surface, part in SURFACE_PARTS.items():
            if (
                method == 'GET'
                and part in template
                and '{' not in template.replace('{project}', '')
            ):
                texts[surface].append(a.send('GET', template.format(project=slug)).text)
    lib = wire.LIBRARY.format(project=slug)
    for q in ('a', 'person', 'car'):
        texts['search'].append(a.send('GET', f'{lib}/search', params={'q': q}).text)
    texts['search'].append(
        a.send('GET', f'{wire.PROJECTS}/{slug}/search/similar', params={'image_id': locked[0]}).text
    )
    selection = {'selection': {'image_ids': locked}, 'dry_run': True}
    zip_body = {'parts': [{'image_ids': locked}]}
    texts['zips'].append(a.send('POST', f'{lib}/exports/zip/estimate', json=zip_body).text)
    texts['send_to_project'].append(
        a.send('POST', f'{lib}/send_to_project', json={**selection, 'target': 'none'}).text
    )
    return {k: '\n'.join(v) for k, v in texts.items()}


def row_locked(ctx: Ctx) -> dict[str, Any]:
    a, slug = ctx.session('a'), ctx.slugs['a_lib']
    pin = f'{random.SystemRandom().randrange(10**6):06d}'  # a throwaway PIN of the gate stack
    reauth(a, ctx.people['a'])
    ctx.remember(pin)
    a.send('PUT', wire.ACCOUNT_PIN, json={'pin': pin})
    a.send('POST', wire.ACCOUNT_UNLOCK, json={'pin': pin})
    page = (
        a.send(
            'GET', wire.TIMELINE.format(project=slug), params={'limit': 200, **wire.TIMELINE_BUCKET}
        ).json()
        or {}
    )
    tiles = {str(t['image_id']): t for t in page.get('photos', [])[: judge.LOCKED_PHOTOS]}
    ids = list(tiles)
    lib = wire.LIBRARY.format(project=slug)
    a.send('POST', f'{lib}/locked/move_in', json={'selection': {'image_ids': ids}})
    leaks = judge.locked_ids_in(_surface_texts(ctx, a, ids), ids)
    listed = (a.send('GET', wire.LOCKED_PHOTOS.format(project=slug)).json() or {}).get('photos', [])
    a.send('POST', wire.ACCOUNT_LOCK)
    file_status = _file_status(ctx, a, ids[0])
    after_lock = a.send('GET', wire.LOCKED_PHOTOS.format(project=slug))
    a.send('POST', wire.ACCOUNT_UNLOCK, json={'pin': pin})
    time.sleep(
        ctx.options.expiry_wait_s
    )  # no test clock route exists in the live harness: a real wait, recorded
    expired = a.send('GET', wire.LOCKED_PHOTOS.format(project=slug))
    a.send('POST', wire.ACCOUNT_UNLOCK, json={'pin': pin})
    a.send('POST', f'{lib}/locked/move_out', json={'selection': {'image_ids': ids}})
    back = (
        a.send(
            'GET', wire.TIMELINE.format(project=slug), params={'limit': 200, **wire.TIMELINE_BUCKET}
        ).json()
        or {}
    ).get('photos', [])
    intact = all(
        _stable(tiles[str(t['image_id'])]) == _stable(t)
        for t in back
        if str(t['image_id']) in tiles
    )
    o = {
        'leaks': leaks, 'locked_count': len(ids), 'unlocked_count': len(listed),
        'after_lock': (after_lock.status, after_lock.error), 'after_expiry': (expired.status, expired.error),
        'file_status': file_status, 'moved_out_intact': intact and len([t for t in back if str(t['image_id']) in tiles]) == len(ids),
        'expiry_by': f'a real wait of {ctx.options.expiry_wait_s:.0f} s (no test clock route)',
    }  # fmt: skip
    return judge.judge_locked(o)


def _stable(tile: dict[str, Any]) -> dict[str, Any]:
    """A tile without the fields that legitimately change when a photo is locked and moved out."""
    return {k: v for k, v in tile.items() if not any(w in k for w in ('lock', 'visib', 'hidden'))}


def _file_status(ctx: Ctx, locked_session: Client, image_id: str) -> int | None:
    for method, template in ctx.ops:
        if (
            method == 'GET'
            and '{image_id}' in template
            and ('original' in template or 'thumb' in template)
            and set(PLACEHOLDER.findall(template)) <= {'project', 'image_id'}
        ):
            path = template.format(project=ctx.slugs['a_lib'], image_id=image_id)
            return locked_session.send('GET', path).status
    return None
