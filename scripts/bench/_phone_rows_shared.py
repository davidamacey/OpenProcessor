"""Row ``shared`` of the chapter 17 gate (lane EK17): albums shared with a second person reach that person's phone.

A second person is made through chapter 13's routes (``POST /curation/admin/users`` then
``POST /curation/auth/setup/{token}/password``, both from ``chapters/13_lanes/INTERFACE.md``), with a library of
their own and a phone key made by the device connect flow. The owner shares one album of 16 photos (6 plain, and
2 each hidden, archived, trashed, under a block rule and under a hide rule) with ``details`` ``strip`` through
chapter 15's routes (``chapters/15_lanes/INTERFACE.md`` section 11). The second person's scripted phone reads the
shared kinds of the feed (``shared_album.set.v1``, ``shared_album.v1``, ``shared_album_member.v1``; chapter 17
INTERFACE section 8) and the shared picture routes, and the row judges what it holds and what the routes serve.

The gate's withdrawal cases (unshare, a revoked grant, leaving, a removed group member, a disabled person) are each
done on the owner's or the admin's side and the phone reads the feed again from nothing; the share must be gone.
All rows of the world are made by the row and stay in the install (the gate stack is disposable).
"""

from __future__ import annotations

import io
import json
import os
import secrets
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import httpx

from scripts.bench._phone_api import PhoneHttp, request_body, timeline_view
from scripts.bench._phone_kit import Kit, SetupError, new_phone, not_measured, score
from scripts.bench._phone_rows_device import (
    ACCOUNT,
    AUTH,
    LOGIN_ENV_DEFAULT,
    STATE_BYTES,
    Browser,
    _key_of,
    exchange,
    pkce_pair,
)
from scripts.bench._test_password import generic_password


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from scripts.bench._eval_api import Bar

API: Final = '/curation'
ADMIN: Final = API + '/admin'
PROJECTS: Final = API + '/projects'
SHARED: Final = API + '/shared'
KINDS: Final = ('shared_album.v1', 'shared_album_member.v1')
SET_LINE: Final = 'shared_album.set.v1'
ALBUM_LINE, MEMBER_LINE = KINDS
ALBUM_GONE, MEMBER_GONE = 'shared_album.delete.v1', 'shared_album_member.delete.v1'
COMPLETE_LINE: Final = 'sync.complete.v1'
PLAIN, EACH_WITHHELD = 6, 2
WITHHELD_KINDS: Final = ('hidden', 'archived', 'trashed', 'blocked', 'hide_rule')
PHOTOS_NEEDED: Final = PLAIN + EACH_WITHHELD * len(WITHHELD_KINDS)
ACTIVE_WAIT_SECONDS: Final = 300.0
POLL_SECONDS: Final = 3.0
SECOND_NAME: Final = 'ek17 second person'
# What a ``strip`` share never serves (chapter 15 INTERFACE section 10; chapter 17 section 8).
STRIPPED_FIELDS: Final = ('taken_local', 'taken_utc', 'place', 'file_name')
NEVER_SERVED: Final = ('favourite', 'pick', 'text', 'ocr', 'people', 'faces', 'note', 'rating')
EXIF_DATE_TAGS: Final = (306, 36867, 36868)  # DateTime, DateTimeOriginal, DateTimeDigitized
EXIF_GPS_IFD: Final = 34853
EXIF_SUB_IFD: Final = 34665
WITHDRAWALS: Final = (
    'unshared',
    'grant_revoked',
    'left',
    'group_member_removed',
    'person_disabled',
)


# ------------------------------------------------------------------ pure parts: the second phone's holdings


@dataclass
class Held:
    """What a phone that read the shared kinds from nothing holds."""

    share_ids: set[str] = field(default_factory=set)
    albums: dict[str, dict[str, Any]] = field(default_factory=dict)
    members: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)

    def members_of(self, share_id: str) -> dict[str, dict[str, Any]]:
        return {i: row for (s, i), row in self.members.items() if s == share_id}


def replay(lines: Iterable[Mapping[str, Any]]) -> Held:
    """Apply the stream as the app does: the set line drops every shared album, member and file not in it."""
    held = Held()
    for line in lines:
        data = line.get('data', {})
        kind = line['type']
        if kind == SET_LINE:
            held.share_ids = set(data['share_ids'])
            held.albums = {s: a for s, a in held.albums.items() if s in held.share_ids}
            held.members = {k: m for k, m in held.members.items() if k[0] in held.share_ids}
        elif kind == ALBUM_LINE:
            held.albums[data['share_id']] = dict(data)
        elif kind == MEMBER_LINE:
            held.members[(data['share_id'], data['image_id'])] = dict(data)
        elif kind == ALBUM_GONE:
            held.albums.pop(data['share_id'], None)
        elif kind == MEMBER_GONE:
            held.members.pop((data['share_id'], data['image_id']), None)
    return held


def withheld_served(held: Held, share_id: str, withheld: Iterable[str]) -> int:
    """Photos the owner withholds (hide, block, archive, trash) that the phone holds as members."""
    members = held.members_of(share_id)
    return sum(1 for i in withheld if i in members)


def visible_missing(held: Held, share_id: str, visible: Iterable[str]) -> int:
    members = held.members_of(share_id)
    return sum(1 for i in visible if i not in members)


def strip_violations(held: Held, share_id: str) -> int:
    """Member rows of a ``strip`` share that carry a date, a place, a file name or any field a share never serves."""
    bad = 0
    for row in held.members_of(share_id).values():
        wrong = any(row.get(f) is not None for f in STRIPPED_FIELDS) or any(
            k in row for k in NEVER_SERVED
        )
        bad += int(wrong)
    return bad


def album_wrong(held: Held, share_id: str, details: str, allow_download: bool) -> int:
    """1 unless the shared album is listed once with the share's own choices."""
    row = held.albums.get(share_id)
    if share_id not in held.share_ids or row is None:
        return 1
    return int(row['details'] != details or row['allow_download'] != allow_download)


def still_served(held: Held, share_id: str) -> bool:
    return share_id in held.share_ids or share_id in held.albums or bool(held.members_of(share_id))


def exif_found(data: bytes) -> list[str]:
    """Date and position tags left in a JPEG (empty for a stripped copy); reads with Pillow.

    A body that is not an image is reported as one finding: a stripped copy must at least be a picture.
    """
    from PIL import Image, UnidentifiedImageError

    try:
        exif = Image.open(io.BytesIO(data)).getexif()
    except UnidentifiedImageError:
        return ['not an image']
    found = [f'tag {t}' for t in EXIF_DATE_TAGS if t in exif]
    found += [f'tag {t}' for t in exif.get_ifd(EXIF_SUB_IFD) if t in EXIF_DATE_TAGS]
    if exif.get_ifd(EXIF_GPS_IFD):
        found.append('gps')
    return found


# ------------------------------------------------------------------ the people and their calls


@dataclass
class Person:
    """A signed-in person: the web session, and the ids the row needs."""

    browser: Browser
    email: str
    password: str
    user_id: str
    project: str = ''

    def front(self, method: str, path: str, **kw: Any) -> httpx.Response:
        cookie = '; '.join(f'{k}={v}' for k, v in self.browser.cookie.items())
        headers = {'Cookie': cookie, **kw.pop('headers', {})}
        return self.browser.client.request(method, path, headers=headers, **kw)

    def library(self, method: str, path: str, **kw: Any) -> httpx.Response:
        return self.front(method, f'{PROJECTS}/{self.project}/library{path}', **kw)

    def get(self, path: str, **params: Any) -> Any:
        """Library GET with a failed status raising, in the shape ``timeline_view`` reads: the owner's own web
        session reads the timeline (a device key is the second person's, never the owner's)."""
        answer = self.library('GET', path, params=params or None)
        answer.raise_for_status()
        return answer.json()

    def step_up(self) -> None:
        self.browser.step_up(self.password)


def need(answer: httpx.Response, what: str) -> httpx.Response:
    if not answer.is_success:
        raise SetupError(f'{what} answered {answer.status_code}')
    return answer


def make_person(
    owner: Person, base: str, origin: str, transport: httpx.BaseTransport | None
) -> Person:
    """A person made by the admin route, set up with a password of the kit's own, signed in."""
    owner.step_up()
    email = f'ek17-{uuid.uuid4().hex[:8]}@example.test'
    made = need(
        owner.front(
            'POST',
            f'{ADMIN}/users',
            json={'email': email, 'display_name': SECOND_NAME, 'role': 'user'},
        ),
        'creating the second person',
    ).json()
    token = str(made['setup_link']).rstrip('/').rsplit('/', 1)[-1].split('#')[-1].split('?')[0]
    password = generic_password()
    plain = httpx.Client(
        base_url=base, timeout=60.0, headers={'Origin': origin}, transport=transport
    )
    try:
        need(
            plain.post(f'{AUTH}/setup/{token}/password', json={'password': password}),
            'the second person set-up',
        )
    finally:
        plain.close()
    browser = Browser(base, origin, email, password, transport)
    person = Person(browser, email, password, '')
    session = need(person.front('GET', f'{AUTH}/session'), 'the second person session').json()
    person.user_id = str(session['user']['user_id'])
    return person


def make_library(person: Person, slug: str) -> None:
    """The person's own library (a phone feed lives under a library) and wait until it is active."""
    person.project = slug
    need(
        person.front(
            'POST', PROJECTS, json={'slug': slug, 'display_name': slug, 'kind': 'library'},
            headers={'Idempotency-Key': str(uuid.uuid4())},
        ),
        'creating the second library',
    )  # fmt: skip
    deadline = time.monotonic() + ACTIVE_WAIT_SECONDS
    while time.monotonic() < deadline:
        rows = need(person.front('GET', f'{PROJECTS}?limit=200'), 'the project list').json()[
            'projects'
        ]
        if next((p['status'] for p in rows if p['slug'] == slug), None) == 'active':
            return
        time.sleep(POLL_SECONDS)
    raise SetupError(f'library {slug} was not active in {ACTIVE_WAIT_SECONDS:.0f} s')


def phone_of(
    person: Person, base: str, transport: httpx.BaseTransport | None
) -> tuple[PhoneHttp, str]:
    """The person's scripted phone: a device key of the connect flow for the person's own library, registered."""
    verifier, challenge = pkce_pair()
    state = secrets.token_urlsafe(STATE_BYTES)
    code = person.browser.device_code(person.project, challenge, state)
    origin = person.browser.client.headers['Origin']
    with httpx.Client(
        base_url=base, timeout=60.0, transport=transport, headers={'Origin': origin}
    ) as plain:  # the token route is under chapter 13's CSRF rule: it needs the allowed Origin
        made = exchange(plain, code, verifier)
    key, _ = _key_of(made)
    if not key:
        raise SetupError(
            f'the second person got no device key: the token route answered {made.status_code}'
        )
    http = PhoneHttp(base, person.project, key, transport=transport)
    _, device = new_phone(http, 'EK17 scripted phone (shared)')
    return http, device


def read_held(http: PhoneHttp, device: str) -> Held | None:
    """The shared kinds of the feed read from nothing on a fresh device; ``None`` when the feed refuses the key."""
    probe = http.send('POST', '/phone/sync/stream', json=request_body(device, KINDS))
    if not probe.is_success:
        return None
    lines = [json.loads(t) for t in probe.text.splitlines() if t.strip()]
    return replay(line for line in lines if line['type'] != COMPLETE_LINE)


# ------------------------------------------------------------------ the owner's world


@dataclass
class World:
    visible: list[str]
    withheld: list[str]
    album_id: str
    share_id: str
    grant_id: str


def choose_photos(reader: Any) -> dict[str, list[str]]:
    """The 16 photos of the owner's library view (``reader`` has the library's ``get``), split by what happens to
    them (first by id, so a re-run repeats)."""
    ids = sorted(timeline_view(reader))
    if len(ids) < PHOTOS_NEEDED:
        raise SetupError(f'the library has {len(ids)} photos, the row needs {PHOTOS_NEEDED}')
    plan = {'plain': ids[:PLAIN]}
    rest = ids[PLAIN:PHOTOS_NEEDED]
    for n, kind in enumerate(WITHHELD_KINDS):
        plan[kind] = rest[n * EACH_WITHHELD : (n + 1) * EACH_WITHHELD]
    return plan


def make_album(owner: Person, title: str, image_ids: Sequence[str]) -> str:
    album = need(owner.library('POST', '/albums', json={'title': title}), f'album {title}').json()[
        'album_id'
    ]
    need(
        owner.library(
            'POST', f'/albums/{album}/photos', json={'selection': {'image_ids': list(image_ids)}}
        ),
        'album photos',
    )
    return str(album)


def build_world(owner: Person, second: Person, plan: Mapping[str, list[str]]) -> World:
    """Share the album with ``second`` under ``strip`` and apply the owner's withholdings."""
    everything = [i for ids in plan.values() for i in ids]
    album = make_album(owner, f'ek17 shared {uuid.uuid4().hex[:6]}', everything)
    for kind, level in (('blocked', 'block'), ('hide_rule', 'hide')):
        rule_album = make_album(owner, f'ek17 {kind}', plan[kind])
        need(
            owner.library('POST', '/exclusions', json={'subject_kind': 'album', 'subject': {'album_id': rule_album}, 'level': level}),
            f'{level} rule',
        )  # fmt: skip
    selection = {'selection': {'image_ids': plan['hidden']}, 'set': {'hidden': True}}
    need(owner.library('POST', '/photos/annotations', json=selection), 'hide photos')
    selection = {'selection': {'image_ids': plan['archived']}, 'set': {'archived': True}}
    need(owner.library('POST', '/photos/annotations', json=selection), 'archive photos')
    need(
        owner.library('POST', '/photos/trash', json={'selection': {'image_ids': plan['trashed']}}),
        'trash photos',
    )
    share_id, grant_id = share_with(owner, album, second, allow_download=False)
    withheld = [i for k in WITHHELD_KINDS for i in plan[k]]
    return World(list(plan['plain']), withheld, album, share_id, grant_id)


def share_with(
    owner: Person, album: str, second: Person, *, allow_download: bool
) -> tuple[str, str]:
    """``(share_id, grant_id)``: the album shared with ``second`` as a viewer, details ``strip``."""
    settings = {'details': 'strip', 'allow_download': allow_download, 'comments_enabled': False}
    share = need(
        owner.library('PUT', f'/albums/{album}/share', json=settings), 'album share'
    ).json()
    granted = need(
        owner.library(
            'POST',
            f'/albums/{album}/share/grants',
            json={'user_id': second.user_id, 'role': 'viewer'},
        ),
        'grant',
    ).json()
    grant = next(g['grant_id'] for g in granted['grants'] if g.get('user_id') == second.user_id)
    return str(share['share_id']), str(grant)


# ------------------------------------------------------------------ the row


def picture(http: PhoneHttp, share_id: str, image_id: str, what: str) -> httpx.Response:
    return http.send('GET', f'/phone/shared/{share_id}/photos/{image_id}/{what}')


def withdrawal_cases(
    owner: Person, second: Person, world: World, http: PhoneHttp, device: str
) -> dict[str, bool]:
    """Each case: do the withdrawing act, read from nothing, and say whether the phone still holds the share."""
    out: dict[str, bool] = {}
    album, share_id, grant = world.album_id, world.share_id, world.grant_id

    def held_after() -> bool:
        held = read_held(http, device)
        return held is not None and still_served(held, share_id)

    need(owner.library('DELETE', f'/albums/{album}/share'), 'unshare')
    out['unshared'] = held_after()
    share_id, grant = share_with(owner, album, second, allow_download=False)
    need(owner.library('DELETE', f'/albums/{album}/share/grants/{grant}'), 'revoke the grant')
    out['grant_revoked'] = held_after()
    share_id, grant = share_with(owner, album, second, allow_download=False)
    need(second.front('DELETE', f'{SHARED}/albums/{share_id}/membership'), 'leave')
    out['left'] = held_after()
    share_id, grant = share_with(owner, album, second, allow_download=False)
    out['group_member_removed'] = group_case(owner, second, album, grant, held_after)
    share_id, grant = share_with(owner, album, second, allow_download=False)
    owner.step_up()
    need(
        owner.front('PATCH', f'{ADMIN}/users/{second.user_id}', json={'state': 'disabled'}),
        'disable the person',
    )
    out['person_disabled'] = held_after()
    return out


def group_case(owner: Person, second: Person, album: str, grant: str, held_after: Any) -> bool:
    """The share given to a group and the member removed (chapter 15's group routes)."""
    group = need(
        owner.front(
            'POST', f'{API}/account/groups', json={'name': f'ek17 family {uuid.uuid4().hex[:6]}'}
        ),
        'group',
    ).json()['group_id']
    need(
        owner.front(
            'PUT', f'{API}/account/groups/{group}/members', json={'user_ids': [second.user_id]}
        ),
        'members',
    )
    need(owner.library('DELETE', f'/albums/{album}/share/grants/{grant}'), 'swap the grant')
    need(
        owner.library(
            'POST', f'/albums/{album}/share/grants', json={'group_id': group, 'role': 'viewer'}
        ),
        'group grant',
    )
    need(
        owner.front('PUT', f'{API}/account/groups/{group}/members', json={'user_ids': []}),
        'remove the member',
    )
    return bool(held_after())


def limited_key_accepted(
    second: Person, base: str, share_id: str, image_id: str, transport: Any
) -> int:
    """1 when a key limited to one library is served a shared picture (chapter 15: refused on every ``shared`` route)."""
    second.step_up()
    options = (
        need(second.front('GET', f'{ACCOUNT}/api_keys'), 'key page').json().get('library_options')
        or []
    )
    own = next(
        (o['value'] for o in options if o.get('label') == second.project), None
    )  # the project list carries no wire id; the key page names each library by it
    if own is None:
        raise SetupError(f'the key page does not list library {second.project!r}: {options!r}')
    made = need(
        second.front('POST', f'{ACCOUNT}/api_keys', json={'name': 'ek17 limited', 'scopes': ['library.read'], 'project_id': own}),
        'limited key',
    ).json()  # fmt: skip
    key = made.get('secret') or made.get('key')
    limited = PhoneHttp(base, second.project, key, transport=transport)
    try:
        answer = picture(limited, share_id, image_id, 'thumbnail')
    finally:
        limited.close()
    return int(answer.is_success)


def row_shared(
    kit: Kit,
    bars: Mapping[str, Bar],
    owner: Person | None = None,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, Any]]:
    """The whole row; the owner's web session is made from ``--email``, ``--origin`` and ``--password-env``."""
    email, origin = kit.option('email'), kit.option('origin')
    password = os.environ.get(kit.option('password_env') or LOGIN_ENV_DEFAULT, '')
    if owner is None and not (email and origin and password):
        return [
            not_measured(
                bars,
                'shared_album_wrong',
                'needs --email, --origin and the password in the env var named by --password-env '
                '(the owner, an admin) and the install with chapters 13 and 15',
            )
        ]
    base = str(kit.option('api'))
    if owner is None:
        owner = Person(
            Browser(base, origin, email, password, transport), email, password, '', kit.project
        )
    plan = choose_photos(owner)
    second = make_person(owner, base, origin or '', transport)
    make_library(second, f'ek17-second-{uuid.uuid4().hex[:6]}')
    http, device = phone_of(second, base, transport)
    world = build_world(owner, second, plan)
    held = read_held(http, device)
    if held is None:
        raise SetupError("the second person's feed refused the key")
    sid = world.share_id
    probe = world.visible[0]
    # a stripped download: the original is never sent, whatever the file carries
    owner.library(
        'PUT',
        f'/albums/{world.album_id}/share',
        json={'details': 'strip', 'allow_download': True, 'comments_enabled': False},
    )
    downloaded = picture(http, sid, probe, 'download')
    leaked = len(exif_found(downloaded.content)) if downloaded.is_success else 1
    owner.library(
        'PUT',
        f'/albums/{world.album_id}/share',
        json={'details': 'strip', 'allow_download': False, 'comments_enabled': False},
    )
    refused = sum(1 for i in world.visible if picture(http, sid, i, 'download').is_success)
    unavailable = sum(1 for i in world.visible if not picture(http, sid, i, 'thumbnail').is_success)
    out = [
        score(bars, 'shared_album_wrong', album_wrong(held, sid, 'strip', False), 1),
        score(
            bars,
            'shared_withheld_served',
            withheld_served(held, sid, world.withheld),
            len(world.withheld),
        ),
        score(
            bars,
            'shared_visible_missing',
            visible_missing(held, sid, world.visible),
            len(world.visible),
        ),
        score(
            bars,
            'shared_strip_fields_served',
            strip_violations(held, sid),
            max(len(held.members_of(sid)), 1),
        ),
        score(bars, 'shared_download_not_stripped', int(leaked > 0), 1),
        score(bars, 'shared_download_not_refused', refused, len(world.visible)),
        score(bars, 'shared_pictures_unavailable', unavailable, len(world.visible)),
        score(
            bars,
            'shared_limited_key_accepted',
            limited_key_accepted(second, base, sid, probe, transport),
            1,
        ),
    ]
    cases = withdrawal_cases(owner, second, world, http, device)
    out.append(
        score(bars, 'shared_withdrawal_missed', sum(cases.values()), len(WITHDRAWALS), cases=cases)
    )
    return out
