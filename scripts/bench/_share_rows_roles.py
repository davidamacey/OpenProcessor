"""Rows ``roles``, ``partner``, ``upload``, ``comments``, ``email`` and ``people`` (lane EK15)."""

from __future__ import annotations

import secrets
import time
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import (
    _share_judge as judge,
    _share_planted as planted,
    _share_prepare as prep,
    _share_wire as w,
    _share_world as sw,
)
from scripts.bench._eval_api import judge as bar_judge
from scripts.bench._share_judge import RowResult
from scripts.bench._share_rows_privacy import Reader


if TYPE_CHECKING:
    from scripts.bench._share_http import Answer, Caller
    from scripts.bench._share_run import Run

WAIT_S: Final = 240.0  # a one-minute tick plus slack
DIGEST_WAIT_S: Final = (w.DIGEST_WINDOW_MINUTES + 3) * 60.0
RETRY_WAIT_S: Final = 600.0
DIGEST_PHOTOS: Final = 3
POLL_S: Final = 5.0
GUEST: Final = 'Ek15 Guest'
CRAFTED: Final = (
    '<script>alert(1)</script>', '<img src=x onerror=alert(1)>', '<svg onload=alert(1)>',
    '<iframe src="javascript:alert(1)">', '"><script>alert(1)</script>', '<a href="javascript:alert(1)">x</a>',
    '<style>body{display:none}</style>', '<body onload=alert(1)>',
    "' onmouseover='alert(1)", '" autofocus onfocus=alert(1) x="', '<div onclick=alert(1)>x</div>',
    '<input onfocus=alert(1) autofocus>', '<details open ontoggle=alert(1)>', '<marquee onstart=alert(1)>',
    'javascript:alert(1)', '[x](javascript:alert(1))', 'JaVaScRiPt:alert(1)',
    'data:text/html,<script>alert(1)</script>', 'vbscript:msgbox(1)',
    '\u202eevil.exe', 'abc\u202edef', '\u2066x\u2069', '\u200f\u200e mix',
    'a' * w.COMMENT_MAX_CHARACTERS, 'a' * (w.COMMENT_MAX_CHARACTERS + 1), 'a' * 10_000,
    '{{7*7}}', '${7*7}', '%s%n', '../../etc/passwd',
)  # fmt: skip


def shared_with_me(person: Caller) -> set[str]:
    body = person.send('GET', w.R).json() or {}
    return {str(a.get('share_id')) for a in body.get('albums', [])}


def album_ids(person: Caller, share_id: str) -> list[str]:
    """Every photo of the album share, all pages (a share can hold more than one page)."""
    return [str(p['image_id']) for p in Reader(person, f'{w.R}/albums/{share_id}', 'album').pages()]


# ------------------------------------------------------------------ roles


def roles(run: Run) -> RowResult:
    res = RowResult('roles')
    fx = run.fresh_album()
    share, album, lib = fx['share_id'], fx['album_id'], run.world.lib()
    base = f'{w.R}/albums/{share}'
    owner_ids = album_ids(run.person('viewer'), share)
    first = owner_ids[0] if owner_ids else ''
    viewer, contributor, editor = (
        run.person('viewer'),
        run.person('contributor'),
        run.person('editor'),
    )
    stranger = run.person('stranger')
    role_missing = {
        'viewer_cannot_edit': viewer.send('PATCH', base, json={'title': 'x'}),
        'viewer_cannot_reorder': viewer.send('PUT', f'{base}/order', json={'image_ids': owner_ids}),
        'viewer_cannot_remove': viewer.send(
            'DELETE', f'{base}/photos', json={'image_ids': [first]}
        ),
    }
    for name, a in role_missing.items():
        # The viewer sees the album, so a refused write names the missing role (INTERFACE, decision on deviation 7).
        res.add(name, f'a write the role may not do answers 403 {w.ROLE_MISSING_CODE}', (a.status, a.code), a.status == w.HTTP_FORBIDDEN and a.code == w.ROLE_MISSING_CODE)  # fmt: skip
    outsiders = {
        'outsider_cannot_edit': stranger.send('PATCH', base, json={'title': 'x'}),
        'outsider_cannot_reorder': stranger.send(
            'PUT', f'{base}/order', json={'image_ids': owner_ids}
        ),
        'outsider_cannot_remove': stranger.send(
            'DELETE', f'{base}/photos', json={'image_ids': [first]}
        ),
        'editor_cannot_share': editor.send(
            'PUT', f'{lib}/albums/{album}/share', json={'details': 'keep'}
        ),
        'editor_cannot_delete': editor.send('DELETE', f'{lib}/albums/{album}/share'),
    }
    for name, a in outsiders.items():
        res.add(
            name,
            'a write by a person who may not even see it answers the one 404',
            a.status,
            a.status == w.HTTP_NOT_FOUND,
        )
    contributor.send('DELETE', f'{base}/photos', json={'image_ids': [first]})
    res.add('contributor_removes_only_own', 'a contributor cannot remove a photo they did not add', len(album_ids(viewer, share)), first in album_ids(viewer, share))  # fmt: skip
    editor.send('DELETE', f'{base}/photos', json={'image_ids': [first]})
    res.add(
        'editor_removes_any',
        'an editor removes any photo',
        len(album_ids(viewer, share)),
        first not in album_ids(viewer, share),
    )
    res.checks += group_checks(run, fx)
    left = viewer.send('DELETE', f'{base}/membership')
    after = viewer.send('GET', base)
    res.add('leave', 'a person who leaves no longer sees the album', (left.status, after.status), left.status == 204 and after.status == w.HTTP_NOT_FOUND)  # fmt: skip
    return res


def group_checks(run: Run, fx: dict[str, str]) -> list[judge.Check]:
    """A member added to a group sees the album at the next request; a member removed loses it."""
    owner, lib = run.person('owner'), run.world.lib()
    group = sw.need(
        owner.send('POST', f'{w.U}/groups', json={'name': 'ek15 roles ' + secrets.token_hex(3)}),
        'group',
    ).pick('group_id')
    try:
        owner.send(
            'POST',
            f'{lib}/albums/{fx["album_id"]}/share/grants',
            json={'group_id': group, 'role': 'viewer'},
        )
        stranger, uid = run.person('stranger'), run.world.accounts['stranger']['user_id']
        before = fx['share_id'] in shared_with_me(stranger)
        owner.send('PUT', f'{w.U}/groups/{group}/members', json={'user_ids': [uid]})
        added = fx['share_id'] in shared_with_me(stranger)
        owner.send('PUT', f'{w.U}/groups/{group}/members', json={'user_ids': []})
        removed = fx['share_id'] not in shared_with_me(stranger)
    finally:
        left = run.drop('group', {'group_id': str(group)})
    return [
        judge.Check(
            'group_membership',
            'added: sees it at the next request; removed: loses it',
            (before, added, removed),
            (not before) and added and removed,
        ),
        judge.Check(
            'group_removed', 'the group the row made is deleted again', left or 0, left is None
        ),
    ]


# ------------------------------------------------------------------ partner


def read_partner(person: Caller, base: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The partner's timeline, all pages, and the library card the product shows for it. An answer that is no 200
    stops the row with its status and code: an unreadable timeline must not read as an empty one."""
    card = person.send('GET', base)
    first = person.send('GET', f'{base}/photos?limit=1')
    for name, a in (('library', card), ('photos', first)):
        if a.status != w.HTTP_OK:
            raise sw.StepError(
                f'the partner cannot read {name} of {base}: {a.status} {a.code or ""}'.strip()
            )
    return Reader(person, base, 'partner').pages(), {
        k: (card.json() or {}).get(k) for k in ('n_photos', 'details', 'allow_download')
    }


def partner(run: Run) -> RowResult:
    res = RowResult('partner')
    sw.wait_processed(run.person('owner'), run.world.lib(), sw.planted_photo_count(run.manifest))
    base = f'{w.R}/partners/{run.world.ids["partner_id"]}'
    rows, res.detail['partner_library'] = read_partner(run.person('partner'), base)
    served = [str(r['image_id']) for r in rows]
    taken = {str(i.image_id): i.taken for i in run.manifest.items if i.shared and i.image_id}
    diff = judge.timeline_difference(served, judge.newest_first(taken), taken)
    res.add('same_photos', 'the partner timeline equals the owner library under where_shared (0 differences)', {k: v for k, v in diff.items() if k not in ('same_order', 'first_out_of_order')}, not diff['only_partner'] and not diff['only_owner'])  # fmt: skip
    res.add('same_order', 'newest first by capture time, undated last', diff['first_out_of_order'], diff['same_order'])  # fmt: skip
    bad = [
        k
        for r in rows
        for k in ('favourite', 'pick', 'people', 'faces')
        if r.get(k) not in (None, False, [], 'none')
    ]
    res.add('no_favourite_or_people', 'no favourite flag, no people', sorted(set(bad)), not bad)
    res.checks += partner_revoke(run)
    return res


def partner_revoke(run: Run) -> list[judge.Check]:
    owner, lib = run.person('owner'), run.world.lib()
    stranger = run.person('stranger')
    made = owner.send(
        'POST',
        f'{lib}/partners',
        json={
            'user_id': run.world.accounts['stranger']['user_id'],
            'details': 'keep',
            'allow_download': True,
        },
    )
    pid = made.pick('partner_id')
    before = stranger.send('GET', f'{w.R}/partners/{pid}').status
    owner.send('DELETE', f'{lib}/partners/{pid}')
    after = stranger.send('GET', f'{w.R}/partners/{pid}').status
    return [
        judge.Check(
            'revoke',
            'revoke answers 404 at the next request',
            (before, after),
            before == w.HTTP_OK and after == w.HTTP_NOT_FOUND,
        )
    ]


# ------------------------------------------------------------------ upload


def new_jpeg(run: Run, n: int) -> tuple[str, bytes]:
    """A new photo: a planted plain file with a trailing marker, so its content hash is new."""
    plain = next(i for i in run.manifest.of_kind('plain'))
    return f'ek15-up-{n}-{secrets.token_hex(2)}.jpg', (
        run.work / 'main' / plain.file
    ).read_bytes() + secrets.token_bytes(8)


def share_upload(caller: Caller, path: str, files: list[tuple[str, bytes]]) -> Answer:
    return caller.send(
        'POST', path, files=[('images', (n, b, 'image/jpeg')) for n, b in files], timeout=600
    )


def link_uploads(run: Run, link: dict[str, Any]) -> dict[str, Any]:
    return (
        run.person('owner')
        .send('GET', f'{run.world.lib()}/shares/links/{link["link_id"]}/uploads')
        .json()
        or {}
    )


def link_reader(guest: Caller, link: dict[str, Any]) -> Reader:
    return Reader(guest, f'{w.V}/{link["link_id"]}', 'link')


def link_image_ids(guest: Caller, link: dict[str, Any]) -> set[str]:
    """Every photo the link serves, all pages."""
    return {str(p['image_id']) for p in link_reader(guest, link).pages()}


def accepted_count(a: Answer) -> int:
    """How many photos an upload answered as taken (``success``). A guest's answer holds no photo id: the product
    keeps a sender from telling a new photo from one the library already held (finding B9), so the new photos are
    found by what the share serves after the upload."""
    return sum(1 for r in (a.json() or {}).get('results', []) if r.get('status') == 'success')


def wait_added(
    read: Reader, before: set[str], count: int, timeout: float = sw.PROCESSED_WAIT_S
) -> set[str]:
    """Wait, bounded, until the share serves ``count`` photos that it did not serve in ``before`` (a photo is served
    only once it is processed); the photos that came, fewer than ``count`` at the bound."""
    deadline = time.monotonic() + timeout
    while True:
        added = {str(p['image_id']) for p in read.pages()} - before
        if len(added) >= count or time.monotonic() >= deadline:
            return added
        time.sleep(sw.POLL_S)


def outcomes(a: Answer) -> list[str]:
    return [str(r.get('status')) for r in (a.json() or {}).get('results', [])]


def upload(run: Run) -> RowResult:
    res = RowResult('upload')
    link = run.world.links['upload']
    guest = run.open_link(link)
    guest.send('PUT', f'{w.V}/{link["link_id"]}/me', json={'name': GUEST})
    long_name = guest.send(
        'PUT', f'{w.V}/{link["link_id"]}/me', json={'name': 'x' * (w.GUEST_NAME_MAX + 1)}
    )
    res.add('guest_name_bound', f'a guest name over {w.GUEST_NAME_MAX} characters is refused', long_name.status, long_name.status in (400, 422))  # fmt: skip
    path = f'{w.V}/{link["link_id"]}/upload'
    sent = [new_jpeg(run, n) for n in range(2)]
    before = link_image_ids(guest, link)
    ok = share_upload(guest, path, sent)
    taken = accepted_count(ok)
    added = wait_added(link_reader(guest, link), before, taken)
    guests = link_uploads(run, link)
    res.add('guest_upload_shows_sender', 'guest uploads appear after processing and the owner sees who sent them', (ok.status, taken, len(added), guests.get('guests')), ok.status == w.HTTP_OK and taken == len(sent) and len(added) == len(sent) and judge.guest_counted(guests, GUEST, len(sent)))  # fmt: skip
    over = share_upload(
        guest, path, [new_jpeg(run, 100 + n) for n in range(link['upload_max_files'] + 1)]
    )
    res.add('over_the_limit', 'over the count limit is refused with its sentence and no file kept', (over.status, over.code), over.status == 413 and over.code == 'share_upload_limit')  # fmt: skip
    bad = share_upload(guest, path, [('ek15.exe', b'MZ not a photo')])
    res.add('format_refused', 'a format the ingest refuses is refused', (bad.status, outcomes(bad)), judge.upload_refused(bad.status, outcomes(bad)))  # fmt: skip
    res.checks += dedupe_probe(run, guest, path)
    res.checks += remove_link_uploads(run, link, added)
    res.checks += contributor_copy(run)
    return res


def dedupe_probe(run: Run, guest: Caller, path: str) -> list[judge.Check]:
    """A file the library holds hidden, trashed or erased gets the same answer as a new file (finding B9)."""
    probes = [
        (i.file, (run.work / 'main' / i.file).read_bytes())
        for i in run.manifest.of_kind(*planted.DEDUPE_KINDS)
    ]
    got = {name: outcomes(share_upload(guest, path, [(name, data)])) for name, data in probes}
    fresh = outcomes(share_upload(guest, path, [new_jpeg(run, 200)]))
    return [
        judge.Check(
            'dedupe_probe',
            'a hidden, trashed or erased duplicate gets the same answer as a new file',
            {'new': fresh, **got},
            judge.upload_answers_alike(fresh, got),
        )
    ]


def remove_link_uploads(run: Run, link: dict[str, Any], uploaded: set[str]) -> list[judge.Check]:
    """``uploaded`` are the photos this row's guest sent; removing the link's uploads puts them in the trash."""
    owner, lib = run.person('owner'), run.world.lib()
    ref = owner.send('DELETE', f'{lib}/shares/links/{link["link_id"]}/uploads')
    job = ref.pick('job_id')
    if job:
        sw.wait_job(owner, str(job), library=lib)
    trash = {str(p['image_id']) for p in Reader(owner, lib, 'trash').pages('/trash')}
    return [
        judge.Check(
            'remove_uploads',
            "remove this link's uploads moves exactly those photos to the trash",
            (len(uploaded), len(trash & uploaded), ref.pick('n_photos')),
            bool(uploaded) and uploaded <= trash and (ref.pick('n_photos') or 0) >= len(uploaded),
        )
    ]


def contributor_copy(run: Run) -> list[judge.Check]:
    """A contributor copies two photos of their own library; the one their rule keeps out is refused and counted."""
    owner, family = run.person('owner'), run.person('family')
    fx = run.fresh_album()
    owner.send(
        'POST',
        f'{run.world.lib()}/albums/{fx["album_id"]}/share/grants',
        json={'user_id': run.world.accounts['family']['user_id'], 'role': 'contributor'},
    )
    images = [v['image_id'] for v in run.world.ids['faces_b_images'].values() if v['image_id']][:2]
    sw.act(
        family,
        run.world.lib('faces_b'),
        'photos/annotations',
        images[:1],
        {'set': {'hidden': True}},
    )
    ref = family.send(
        'POST',
        f'{w.R}/albums/{fx["share_id"]}/copy',
        json={'from_project': run.world.projects['faces_b'], 'image_ids': images},
    )
    seen: dict[str, Any] = {'start': (ref.status, ref.code)}
    if ref.pick('id'):
        seen |= wait_copy(family, fx['share_id'], str(ref.pick('id')))
        if seen.get('status') == 'failed':
            seen['job_error'] = job_error(owner, run.world.lib(), str(ref.pick('id')))
    sw.act(
        family,
        run.world.lib('faces_b'),
        'photos/annotations',
        images[:1],
        {'set': {'hidden': False}},
    )
    return [judge.Check('copy_refuses_kept_out', "a copy of a photo the contributor's own rule keeps out is refused and counted", seen, judge.copy_refusal_counted(seen.get('result') or {}))]  # fmt: skip


def job_error(owner: Caller, library: str, job_id: str) -> dict[str, Any]:
    """Why a job failed, as the album library's owner reads it (``JobView`` ``error_code``, ``error_message``): the
    contributor's copy route says only that the copy did not finish, and the job runs in the owner's library."""
    a = owner.send('GET', f'{library.removesuffix("/library")}/jobs/{job_id}')
    body = a.json() or {}
    return {
        'answered': a.status,
        'error_code': body.get('error_code'),
        'error_message': body.get('error_message'),
    }


def wait_copy(
    person: Caller, share_id: str, job_id: str, timeout: float = WAIT_S
) -> dict[str, Any]:
    """How a copy the person started stands (``status``, ``message``, ``result``), read from the recipient's own copy
    route (a bounded poll): the global job route does not show a share job to the contributor. The last answer
    is returned when the copy has not ended at the bound, with its status or error code."""
    deadline = time.monotonic() + timeout
    body: dict[str, Any] = {}
    while time.monotonic() < deadline:
        a = person.send('GET', f'{w.R}/albums/{share_id}/copy/{job_id}')
        body = a.json() or {}
        if a.status != w.HTTP_OK:
            body = {'status': f'answered {a.status} {a.code or ""}'.strip()}
            if a.status < w.SERVER_ERROR:
                break
        if body.get('status') in (
            'completed',
            'completed_with_errors',
            'failed',
            'cancelled',
            'interrupted',
        ):
            break
        time.sleep(POLL_S)
    return {k: body.get(k) for k in ('status', 'message', 'result')}


# ------------------------------------------------------------------ comments


def comments(run: Run) -> RowResult:
    res = RowResult('comments')
    assert len(CRAFTED) == w.CRAFTED_COMMENTS
    fx = run.fresh_album()
    viewer = run.person('viewer')
    path = f'{w.R}/albums/{fx["share_id"]}/activity'
    bad: list[Any] = []
    for text in CRAFTED:
        a = viewer.send('POST', path, json={'body': text})
        stored = a.pick('body') if a.status in (200, 201) else None
        problems = judge.comment_problems(text, stored, a.status, a.code)
        if problems:
            bad.append((text[:30], problems[0]))
    res.add('crafted_inputs', f'{w.CRAFTED_COMMENTS} crafted inputs stored as plain text; over {w.COMMENT_MAX_CHARACTERS} characters and direction controls refused', bad[:5], not bad)  # fmt: skip
    res.detail['browser'] = (
        'no script runs: frontend/e2e/stubbed/test_share_comments_escape.py (F15b)'
    )
    return res


# ------------------------------------------------------------------ email


def mail(run: Run) -> Any:
    assert run.stack is not None
    return run.stack.mailpit


def messages(run: Run) -> list[dict[str, Any]]:
    body = mail(run)('GET', '/api/v1/messages?limit=200') or {}
    out = []
    for m in body.get('messages', []):
        full = mail(run)('GET', f'/api/v1/message/{m["ID"]}') or {}
        out.append({'subject': full.get('Subject', ''), 'text': full.get('Text', ''), 'html': full.get('HTML', ''), 'to': [t['Address'] for t in m.get('To', [])], 'headers': mail(run)('GET', f'/api/v1/message/{m["ID"]}/headers') or {}, 'bcc': full.get('Bcc', [])})  # fmt: skip
    return out


def wait_for(run: Run, to: str, count: int, timeout: float = WAIT_S) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout
    mine: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        mine = [m for m in messages(run) if to in m['to']]
        if len(mine) >= count:
            break
        time.sleep(POLL_S)
    return mine


def forbidden_words(run: Run) -> list[str]:
    m = run.manifest
    return [
        w.MARKER,
        *(i.file.rsplit('.', 1)[0] for i in m.items[:50]),
        *m.persons.values(),
        *(i.plate or '' for i in m.of_kind('plate')),
    ]


MAIL_SERVER: Final = {
    'host': 'mailpit', 'port': 1025, 'security': 'none', 'sender': 'share-eval@example.test',
}  # fmt: skip
"""The Mailpit overlay's server as the email section of the server settings: on the harness network, so ``none`` security."""
NO_MAIL_SERVER: Final = dict.fromkeys(('host', 'port', 'username', 'sender'))
"""The same section with no mail server: email is off."""


def set_mail_server(run: Run, *, on: bool) -> None:
    """Set (or clear) the stack's mail server through the admin settings route, Settings, Server settings, Email: the
    one place it lives (the overlay sets no environment variable)."""
    admin = run.person('owner')
    sw.step_up(admin, run.world.accounts['owner']['password'])
    now = sw.need(admin.send('GET', f'{w.API}/admin/settings'), 'reading the server settings')
    body = {
        'expected_revision': (now.json() or {})['revision'],
        'email': MAIL_SERVER if on else NO_MAIL_SERVER,
    }
    sw.need(admin.send('PATCH', f'{w.API}/admin/settings', json=body), 'setting the mail server')


def email(run: Run) -> RowResult:
    res = RowResult('email')
    if run.stack is None:
        res.skipped = 'the email row needs --compose-project and the Mailpit overlay'
        return res
    try:
        mail(run)('DELETE', '/api/v1/messages')
    except RuntimeError as exc:  # no Mailpit on this install: the row cannot judge anything
        res.skipped = f'Mailpit is not reachable through the api container: {exc}'[:200]
        return res
    mail(run)('PUT', '/api/v1/chaos', {})
    state = run.options.get('email_state', 'normal')
    set_mail_server(run, on=state != 'smtp_unset')
    fx = run.fresh_album()
    owner, lib = run.person('owner'), run.world.lib()
    to = run.world.accounts['family']['email']
    owner.send(
        'POST',
        f'{lib}/albums/{fx["album_id"]}/share/grants',
        json={'user_id': run.world.accounts['family']['user_id'], 'role': 'viewer'},
    )
    if state != 'normal':
        got = wait_for(run, to, 1, WAIT_S)
        res.add('no_email_in_this_state', f'0 emails while {state}', len(got), not got)
        return res
    invite = wait_for(run, to, 1)
    res.add('invitation', 'one invitation reaches the person', len(invite), len(invite) == 1)
    public = str(run.world.public_url or run.front.base_url)
    problems = [p for m in invite for p in judge.email_problems(m, forbidden_words(run), public)]
    res.add(
        'invitation_content',
        'subject, link, both unsubscribe headers, no file, place or person named',
        problems[:5],
        not problems,
    )
    res.checks += digest_check(run)
    res.checks += grantee_digest_check(run)
    res.checks += unsubscribe_check(run, to, invite)
    res.checks += inactive_and_header_checks(run, fx)
    res.checks += chaos_checks(run)
    return res


def album_with_title(run: Run, title: str, photos: int) -> dict[str, str]:
    """A shared album of ``photos`` plain photos with its own title, so an email about it is found by that title
    and no other row's mail is counted for it."""
    owner, lib = run.person('owner'), run.world.lib()
    some = [i.image_id for i in run.manifest.of_kind('plain')[:photos] if i.image_id]
    album = prep.create_album(owner, lib, title, some)
    return {'album_id': album, 'share_id': prep.share_album(owner, lib, album)}


def wait_titled(
    run: Run, to: str, title: str, count: int, timeout: float = WAIT_S
) -> list[dict[str, Any]]:
    """The mail to ``to`` whose subject names ``title``, waiting, bounded, until ``count`` have come."""
    deadline = time.monotonic() + timeout
    while True:
        mine = [m for m in messages(run) if to in m['to'] and title in m['subject']]
        if len(mine) >= count or time.monotonic() >= deadline:
            return mine
        time.sleep(POLL_S)


def digest_check(run: Run) -> list[judge.Check]:
    """Photos added to a shared album tell its owner, one digest per album per window. A guest uploads three photos
    through an upload link (the product tells the owner of an album about photos others add; it sends nothing to
    the people an owner shares with when the owner adds photos: :func:`grantee_digest_check` reads that). The rows
    are due at the end of the window they were written in, so the wait is the window, a tick and slack
    (``DIGEST_WAIT_S``), after the photos are served."""
    owner, lib = run.person('owner'), run.world.lib()
    title = f'ek15 digest {secrets.token_hex(3)}'
    fx = album_with_title(run, title, 1)
    link = prep.make_link(
        owner,
        lib,
        {'target': 'album', 'album_id': fx['album_id']},
        allow_upload=True,
        upload_max_files=prep.LINK_UPLOAD_FILES,
        upload_max_bytes=prep.LINK_UPLOAD_BYTES,
    )
    guest = run.open_link(link)
    guest.send('PUT', f'{w.V}/{link["link_id"]}/me', json={'name': GUEST})
    before = link_image_ids(guest, link)
    taken = accepted_count(
        share_upload(
            guest,
            f'{w.V}/{link["link_id"]}/upload',
            [new_jpeg(run, 300 + n) for n in range(DIGEST_PHOTOS)],
        )
    )
    wait_added(link_reader(guest, link), before, taken)
    to = run.world.accounts['owner']['email']
    got = wait_titled(run, to, title, 1, DIGEST_WAIT_S)
    extra = wait_titled(run, to, title, 2, POLL_S * 2)
    bad = [
        p
        for m in got[:1]
        for p in judge.email_problems(
            m, forbidden_words(run), str(run.world.public_url or run.front.base_url)
        )
    ]
    counted = bool(got) and f'{taken} ' in got[0]['subject']
    return [judge.Check('one_digest', f'one digest per album per {w.DIGEST_WINDOW_MINUTES} minutes, naming all {DIGEST_PHOTOS} photos', (taken, len(got), len(extra), got[0]['subject'] if got else None), taken == DIGEST_PHOTOS and len(got) == 1 and len(extra) == 1 and counted and not bad)]  # fmt: skip


def grantee_digest_check(run: Run) -> list[judge.Check]:
    """Photos the owner adds to a shared album tell the person it is shared with, one digest per album per window.
    The owner shares a new album with the family account, waits for the invitation, then adds
    ``DIGEST_PHOTOS`` photos in one act: the person gets one digest naming them all after the window, and no second
    one, and the digest holds no file, place or person."""
    owner, lib = run.person('owner'), run.world.lib()
    title = f'ek15 grantee {secrets.token_hex(3)}'
    fx = album_with_title(run, title, 1)
    family = run.world.accounts['family']
    owner.send(
        'POST',
        f'{lib}/albums/{fx["album_id"]}/share/grants',
        json={'user_id': family['user_id'], 'role': 'viewer'},
    )
    wait_titled(run, family['email'], title, 1)
    more = [i.image_id for i in run.manifest.of_kind('plain')[1 : 1 + DIGEST_PHOTOS] if i.image_id]
    sw.act(owner, lib, f'albums/{fx["album_id"]}/photos', more)
    got = wait_digests(run, family['email'], title, 1, DIGEST_WAIT_S)
    extra = wait_digests(run, family['email'], title, 2, POLL_S * 2)
    bad = [
        p
        for m in got[:1]
        for p in judge.email_problems(
            m, forbidden_words(run), str(run.world.public_url or run.front.base_url)
        )
    ]
    counted = bool(got) and got[0]['subject'].startswith(f'{len(more)} new in')
    return [judge.Check('grantee_digest', f'the person an album is shared with gets one digest per {w.DIGEST_WINDOW_MINUTES} minutes naming the {len(more)} photos the owner added', (len(more), len(got), len(extra), got[0]['subject'] if got else None), bool(more) and len(got) == 1 and len(extra) == 1 and counted and not bad)]  # fmt: skip


def wait_digests(run: Run, to: str, title: str, count: int, timeout: float) -> list[dict[str, Any]]:
    """The digests (not the invitation) to ``to`` for the album called ``title``, waiting, bounded."""
    deadline = time.monotonic() + timeout
    while True:
        mine = [
            m
            for m in messages(run)
            if to in m['to'] and title in m['subject'] and ' new in ' in m['subject']
        ]
        if len(mine) >= count or time.monotonic() >= deadline:
            return mine
        time.sleep(POLL_S)


def unsubscribe_check(run: Run, to: str, invite: list[dict[str, Any]]) -> list[judge.Check]:
    """One-click unsubscribe (RFC 8058: a POST of ``List-Unsubscribe=One-Click`` to the https URI, no cookie, no redirect)."""
    if not invite:
        return []
    found = judge.URI.findall(' '.join(invite[0]['headers'].get('List-Unsubscribe', [])))
    if not found:  # a header written as encoded words has no literal <https://...>: the row fails, it does not crash
        return [judge.Check('one_click_unsubscribe', 'the one-click POST answers 200 without a redirect and stops that kind', 'no literal List-Unsubscribe address', False)]  # fmt: skip
    uri = found[0]
    path = '/' + uri.split('/', 3)[3]
    a = run.anonymous().send('POST', path, data={'List-Unsubscribe': 'One-Click'})
    mail(run)('DELETE', '/api/v1/messages')
    owner, lib = run.person('owner'), run.world.lib()
    fx = run.fresh_album()
    owner.send(
        'POST',
        f'{lib}/albums/{fx["album_id"]}/share/grants',
        json={'user_id': run.world.accounts['family']['user_id'], 'role': 'viewer'},
    )
    again = wait_for(run, to, 1, 90.0)
    return [judge.Check('one_click_unsubscribe', 'the one-click POST answers 200 without a redirect and stops that kind', (a.status, len(again)), a.status == w.HTTP_OK and not again)]  # fmt: skip


def inactive_and_header_checks(run: Run, fx: dict[str, str]) -> list[judge.Check]:
    owner, lib = run.person('owner'), run.world.lib()
    disabled = run.world.accounts['disabled']
    owner.send(
        'POST',
        f'{lib}/albums/{fx["album_id"]}/share/grants',
        json={'user_id': disabled['user_id'], 'role': 'viewer'},
    )
    none = wait_for(run, disabled['email'], 1, 90.0)
    owner.send(
        'PATCH',
        f'{lib}/albums/{fx["album_id"]}',
        json={'title': 'ek15 title\r\nBcc: injected@example.test', 'expected_revision': 1},
    )
    stranger_mail = run.world.accounts['member']['email']
    owner.send(
        'POST',
        f'{lib}/albums/{fx["album_id"]}/share/grants',
        json={'user_id': run.world.accounts['member']['user_id'], 'role': 'viewer'},
    )
    got = wait_for(run, stranger_mail, 1)
    injected = [
        m for m in messages(run) if m['bcc'] or 'injected@example.test' in str(m['headers'])
    ]
    return [
        judge.Check('inactive_person_gets_none', '0 emails to a person who is not active', len(none), not none),
        judge.Check('title_cannot_add_a_header', 'a title with a line break cannot add a header', len(injected), bool(got) and not injected),
    ]  # fmt: skip


def chaos_checks(run: Run) -> list[judge.Check]:
    """SMTP failing (Mailpit chaos, ``Sender`` at 451, probability 100): no request waits; the invitation of a
    person who has none yet arrives only after it is off. The album is new and titled, so no earlier mail to the
    person (the row's other invitations) is counted as one that got through."""
    owner, lib = run.person('owner'), run.world.lib()
    title = f'ek15 retry {secrets.token_hex(3)}'
    fx = album_with_title(run, title, 1)
    mail(run)('PUT', '/api/v1/chaos', {'Sender': {'ErrorCode': 451, 'Probability': 100}})
    to = run.world.accounts['editor']['email']
    began = time.monotonic()
    owner.send(
        'POST',
        f'{lib}/albums/{fx["album_id"]}/share/grants',
        json={'user_id': run.world.accounts['editor']['user_id'], 'role': 'viewer'},
    )
    fast = time.monotonic() - began
    during = wait_titled(run, to, title, 1, 90.0)
    mail(run)('PUT', '/api/v1/chaos', {})
    after = wait_titled(run, to, title, 1, RETRY_WAIT_S)
    return [
        judge.Check('request_does_not_wait', 'with SMTP failing no request waits', round(fast, 2), fast < 5.0),
        judge.Check('retry_with_backoff', 'the outbox retries: nothing while failing, the message after', (len(during), len(after)), not during and bool(after)),
    ]  # fmt: skip


# ------------------------------------------------------------------ people


def person_votes(
    person: Caller, library: str, person_id: str, truth: dict[str, str]
) -> dict[str, int]:
    """How many of a person's photos belong to each planted identity, from the person's own photo list
    (``GET {L}/people/{person_id}/photos``). An answer that is no 200 stops the row with its status and code: an
    unreadable list must not read as a person with no photo (``/timeline/photos`` has no person filter and
    answers 422 without a ``bucket``, which read as no person for any identity)."""
    base = f'{library}/people/{person_id}'
    first = person.send('GET', f'{base}/photos?limit=1')
    if first.status != w.HTTP_OK:
        raise sw.StepError(
            f'the photos of person {person_id} in {library} answered {first.status} {first.code or ""}'.strip()
        )
    votes: dict[str, int] = {}
    known = {w.wire_id(k): v for k, v in truth.items()}
    for p in Reader(person, base, 'person').pages('/photos'):
        who = known.get(w.wire_id(p['image_id']))
        if who:
            votes[who] = votes.get(who, 0) + 1
    return votes


def identity_of_person(
    person: Caller, library: str, person_id: str, truth: dict[str, str]
) -> str | None:
    """The identity most of a person's photos belong to (at least 70 %), else ``None``."""
    return identity_of_votes(person_votes(person, library, person_id, truth))


def identity_of_votes(votes: dict[str, int]) -> str | None:
    best = max(votes.items(), key=lambda kv: kv[1], default=None)
    return best[0] if best and best[1] >= 0.7 * sum(votes.values()) else None


def people_cards(person: Caller, library: str, *, hidden: bool = False) -> list[dict[str, Any]]:
    """Every person card of the library, all pages; ``hidden`` adds the people the owner or the grouping hid."""
    extra = {'include_hidden': 'true'} if hidden else {}
    return Reader(person, library, 'people').pages('/people', key='people', **extra)


def mark_never_share(
    owner: Caller, library: str, truth: dict[str, str], identities: list[str]
) -> None:
    """Mark the person of each identity never-share (``PUT {L}/people/{person_id}/share_optout``, ``ShareOptout``:
    ``never_share``). A person the library does not hold or an answer that is no success stops the row: without a
    never-share person the row would judge nothing."""
    by_identity: dict[str, str] = {}
    spread: dict[
        str, tuple[int, int]
    ] = {}  # identity -> (photos in its best person, that person's photos)
    cards = people_cards(owner, library, hidden=True)
    for card in cards:
        votes = person_votes(owner, library, card['person_id'], truth)
        for who, n in votes.items():
            if n > spread.get(who, (0, 0))[0]:
                spread[who] = (n, sum(votes.values()))
        owner_of = identity_of_votes(votes)
        if owner_of:
            by_identity.setdefault(owner_of, card['person_id'])
    for who in identities:
        if who not in by_identity:
            best, of = spread.get(who, (0, 0))
            raise sw.StepError(
                f'no person of {who} in {library}: nobody to mark never-share '
                f'({len(cards)} people listed, hidden ones too, for {len(set(truth.values()))} planted '
                f'identities of which {len(spread)} appear in a person; the best person holds {best} of {of} '
                f'photos of {who}, a person needs 70 % of its photos from one identity)'
            )
        sw.need(
            owner.send(
                'PUT',
                f'{library}/people/{by_identity[who]}/share_optout',
                json={'never_share': True},
            ),
            f'never-share of {who}',
        )


def people(run: Run) -> RowResult:
    res = RowResult('people')
    family, owner = run.person('family'), run.person('owner')
    la, lb = run.world.lib('faces_a'), run.world.lib('faces_b')
    truth_a = {
        v['image_id']: v['identity']
        for v in run.world.ids['faces_a_images'].values()
        if v['image_id']
    }
    truth_b = {
        v['image_id']: v['identity']
        for v in run.world.ids['faces_b_images'].values()
        if v['image_id']
    }
    mark_never_share(owner, la, truth_a, run.world.ids['never_share'])
    proposals: list[dict[str, Any]] = []
    for card in people_cards(family, lb):
        ref = family.send('POST', f'{lb}/people/{card["person_id"]}/links/find')
        if ref.pick('id'):
            sw.wait_job(family, str(ref.pick('id')), library=lb)
        own = identity_of_person(family, lb, card['person_id'], truth_b)
        found = (family.send('GET', f'{lb}/people/{card["person_id"]}/links').json() or {}).get(
            'links', []
        )
        proposals += [
            {**link, 'own_identity': own, 'person_id': card['person_id']} for link in found
        ]
    correct = sum(
        1
        for p in proposals
        if p['own_identity'] and p['own_identity'] == judge.proposal_identity(p, truth_a)
    )
    verdict = bar_judge(
        w.PEOPLE_PRECISION, correct, len(proposals), len({p['own_identity'] for p in proposals})
    )
    res.add(
        'precision',
        "proposals at precision 0.95 or more against the set's identities (Clopper-Pearson)",
        verdict,
        verdict['verdict'] == 'pass',
    )
    bad = judge.proposal_problems(proposals)
    res.add('no_name_or_score', 'no name or score in a proposal', bad[:5], not bad)
    never = set(run.world.ids['never_share'])
    named = [
        p
        for p in proposals
        if judge.proposal_identity(p, truth_a) in never | {unshared_identity(run)}
    ]
    res.add(
        'never_share_and_unseen_not_proposed',
        '0 proposals for a never-share person or one with no face in a photo the recipient sees',
        len(named),
        not named,
    )
    res.checks += accept_undo(run, proposals, truth_a)
    return res


def unshared_identity(run: Run) -> str:
    return str(
        next(v['identity'] for v in run.world.ids['faces_a_images'].values() if v['unshared'])
    )


def accept_undo(
    run: Run, proposals: list[dict[str, Any]], truth_a: dict[str, str]
) -> list[judge.Check]:
    """Accepting shows the recipient's own name in the shared album; undoing removes it at the next request."""
    if not proposals:
        return [
            judge.Check(
                'accept_and_undo',
                "an accepted link shows the recipient's name; undo removes it",
                'no proposal',
                False,
            )
        ]
    family, lb = run.person('family'), run.world.lib('faces_b')
    p = proposals[0]
    name = 'Ek15 Name ' + secrets.token_hex(2)
    card = family.send('GET', f'{lb}/people/{p["person_id"]}').json() or {}
    family.send(
        'PATCH',
        f'{lb}/people/{p["person_id"]}',
        json={'name': name, 'expected_revision': card.get('revision')},
    )
    family.send('POST', f'{lb}/people/{p["person_id"]}/links/{p["link_id"]}/accept')
    share = run.world.ids['faces_a_share_id']
    photo = next(
        (i for i, who in truth_a.items() if who == judge.proposal_identity(p, truth_a)),
        None,
    )
    shown = (
        [
            x.get('name')
            for x in (
                (family.send('GET', f'{w.R}/albums/{share}/photos/{photo}').json() or {}).get(
                    'people', []
                )
            )
        ]
        if photo
        else []
    )
    family.send('DELETE', f'{lb}/people/{p["person_id"]}/links/{p["link_id"]}')
    gone = (
        [
            x.get('name')
            for x in (
                (family.send('GET', f'{w.R}/albums/{share}/photos/{photo}').json() or {}).get(
                    'people', []
                )
            )
        ]
        if photo
        else []
    )
    return [judge.Check('accept_and_undo', "accept shows the recipient's name in the shared album; undo removes it at the next request", (name in shown, name in gone), name in shown and name not in gone)]  # fmt: skip
