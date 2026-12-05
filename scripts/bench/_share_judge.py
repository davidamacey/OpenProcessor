"""The verdicts of the sharing evaluation rows, as pure functions of recorded answers (lane EK15).

Nothing here calls the stack: every function takes what a row saw and answers whether it meets the bar of
``_share_wire.py``. The tests feed them recorded answers (a leak, a missing header, a 403 where a 404 is due,
a wrong role answer) and need no stack.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import _share_wire as w


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

ALLOWED_STATUSES: Final = frozenset(
    {200, 201, 202, 204, 400, 409, 413, 415, 422}
)  # a call that got past the guard
UNIQUE_HEADERS_SKIPPED: Final = frozenset(
    {'date', 'x-request-id', 'x-op-request-id', 'server-timing'}
)
ZIP_NAME: Final = re.compile(r'^photo-\d+\.[a-z0-9]+$')
URI: Final = re.compile(r'<(https?://[^<>\s]+)>')
SERVED_GROUPS: Final = frozenset(
    {'EXIF', 'XMP', 'IPTC', 'MakerNotes', 'Photoshop', 'Ducky', 'Meta', 'APP14'}
)
PLAIN_GROUPS: Final = frozenset(
    {'File', 'System', 'ExifTool', 'ICC_Profile', 'JFIF', 'Composite', 'PNG'}
)
KEPT_TAGS: Final = {  # the tags a choice may serve (INTERFACE section 10), besides the colour profile and orientation
    'coarse': ('DateTimeOriginal', 'CreateDate', 'OffsetTime', 'GPS', 'Make', 'Model', 'LensModel', 'ExposureTime',
               'FNumber', 'ISO', 'FocalLength', 'ExposureCompensation'),
    'drop': ('DateTimeOriginal', 'CreateDate', 'OffsetTime', 'Make', 'Model', 'LensModel', 'ExposureTime',
             'FNumber', 'ISO', 'FocalLength', 'ExposureCompensation'),
    'strip': (),
}  # fmt: skip
ALWAYS_REFUSED_TAGS: Final = (
    'Region', 'Keywords', 'Subject', 'HierarchicalSubject', 'SerialNumber', 'ThumbnailImage', 'PreviewImage',
    'JpgFromRaw', 'Title', 'Description', 'Caption', 'ImageDescription', 'OwnerName', 'Artist', 'Copyright',
)  # fmt: skip


@dataclass(frozen=True)
class Expect:
    """The statuses a cell may answer: ``statuses`` always, plus 403 when its code is in ``codes_403``."""

    statuses: frozenset[int]
    codes_403: frozenset[str] = frozenset()
    why: str = ''

    def accepts(self, status: int, code: str | None) -> bool:
        if status == w.HTTP_FORBIDDEN:
            return code is not None and code in self.codes_403
        return status in self.statuses


@dataclass
class Check:
    name: str
    bar: str
    measured: Any
    ok: bool


@dataclass
class RowResult:
    row: str
    checks: list[Check] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)
    skipped: str = ''  # a row that cannot run says why (exit 8 at the caller)

    def add(self, name: str, bar: str, measured: Any, ok: bool) -> None:
        self.checks.append(Check(name, bar, measured, bool(ok)))

    @property
    def verdict(self) -> str:
        if self.skipped:
            return 'too_few'
        return 'pass' if self.checks and all(c.ok for c in self.checks) else 'fail'

    def as_json(self) -> dict[str, Any]:
        return {
            'row': self.row, 'verdict': self.verdict, 'detail': self.detail, 'skipped': self.skipped,
            'checks': [{'name': c.name, 'bar': c.bar, 'measured': c.measured, 'ok': c.ok} for c in self.checks],
        }  # fmt: skip


# ------------------------------------------------------------------ the authorisation matrix

_ALLOW = ALLOWED_STATUSES | {
    404,
    410,
    429,
}  # a public route may answer a bad body or an unknown link
_NONE_401 = frozenset({401})
_NOT_FOUND = frozenset({404})
_PERSONS = frozenset({
    'viewer', 'contributor', 'editor', 'group_member', 'partner', 'no_share', 'owner', 'admin_not_owner',
    'other_library',
})  # fmt: skip
_KEYS = frozenset({'key_read', 'key_limited', 'key_job', 'key_service'})
_VISITORS = frozenset({
    'anonymous', 'link', 'other_link_cookie', 'expired_session', 'gate_session', 'link_cookie_on_shared_route',
})  # fmt: skip
_REVOKED = frozenset(
    {'disabled_with_grant', 'owner_deleting'}
)  # their sessions ended with the account state
_REVOKED_ANSWER = Expect(
    frozenset({401, 404}), frozenset({'user_not_active'}), 'the account is not active'
)


def role_on_album(kind: str) -> str | None:
    """The role the kit gave ``kind`` on the standing album share (the group member holds a viewer grant by group; the
    ``session_on_link_route`` caller is the viewer's session)."""
    return {'viewer': 'viewer', 'contributor': 'contributor', 'editor': 'editor', 'group_member': 'viewer',
            'session_on_link_route': 'viewer', 'key_read': 'viewer', 'key_limited': 'viewer'}.get(kind)  # fmt: skip


def expectation(route: w.Route, kind: str, link: Mapping[str, Any] | None = None) -> Expect:
    """``_expectation`` plus the answers of a sub-resource the matrix cannot make (a person link, a zip, an activity
    row): an allowed caller may get a 404 for those ids, which the guard cannot tell from a missing row."""
    ex = _expectation(route, kind, link)
    soft = route.fixture == 'person' or any(
        p in route.path for p in ('{export_id}', '{activity_id}')
    )
    if soft and ex.statuses & ALLOWED_STATUSES:
        return Expect(ex.statuses | {404}, ex.codes_403, ex.why)
    if route.path.endswith('/password') and route.cls == 'public':
        return Expect(
            ex.statuses | {401},
            ex.codes_403 | {w.PASSWORD_WRONG_CODE},
            'a wrong password: 403 with its own code (a 401 stays open)',
        )
    return ex


def _expectation(route: w.Route, kind: str, link: Mapping[str, Any] | None = None) -> Expect:
    """What ``kind`` must get from ``route`` (INTERFACE sections 5 and 12; a route outside a share is 404, never 403).

    ``link`` holds the option set of a link visitor: ``allow_download``, ``allow_upload``.
    """
    if route.cls == 'public':
        return Expect(frozenset(_ALLOW), why='public: never 401, 403 or 5xx')
    if kind == 'session_on_link_route' and route.cls != 'link':
        kind = 'viewer'  # a signed-in person's session is a person everywhere but on a link route
    if kind == 'link_cookie_on_shared_route' and route.cls == 'link':
        kind = 'link'  # the same cookie on its own link's route is that link's visitor
    if kind in _REVOKED:
        return _REVOKED_ANSWER
    if route.cls == 'link':
        return _link_expect(route, kind, link or {})
    if kind in _VISITORS:
        return Expect(_NONE_401, why='no session')
    if route.cls == 'admin':
        return _admin_expect(kind)
    if route.cls == 'user':
        return _user_expect(route, kind)
    if route.cls == 'member':
        return _member_expect(kind)
    return _shared_expect(route, kind)


def _link_expect(route: w.Route, kind: str, link: Mapping[str, Any]) -> Expect:
    if kind != 'link':
        return Expect(_NOT_FOUND, why='no live cookie of this link: the one 404')
    if (route.needs == 'download' and not link.get('allow_download', True)) or (
        route.needs == 'upload' and not link.get('allow_upload', False)
    ):
        return Expect(_NOT_FOUND, why=f'the link does not allow {route.needs}')
    return Expect(frozenset(ALLOWED_STATUSES), why='an open session of the link')


def _admin_expect(kind: str) -> Expect:
    if kind in ('owner', 'admin_not_owner'):
        return Expect(frozenset(ALLOWED_STATUSES))
    if kind in _KEYS:
        return Expect(frozenset({401}), frozenset({'scope_missing', 'admin_required'}))
    return Expect(frozenset(), frozenset({'admin_required'}), 'not an admin')


def _user_expect(route: w.Route, kind: str) -> Expect:
    if route.fixture == 'group' and kind in _PERSONS and kind != 'owner':
        # The standing group is the owner's; a group is per person (``groups.rename_group`` answers
        # ``group_not_found`` for one the person did not make), so everyone else gets the one 404.
        return Expect(_NOT_FOUND, why='a group the person did not make: the one 404')
    if kind in _PERSONS:
        return Expect(frozenset(ALLOWED_STATUSES))
    return Expect(
        frozenset({401}), frozenset({'scope_missing'}), 'a key never reaches the account routes'
    )


def _member_expect(kind: str) -> Expect:
    if kind == 'owner':
        return Expect(frozenset(ALLOWED_STATUSES))
    if kind in _KEYS:
        return Expect(frozenset({401, 404}), frozenset({'scope_missing'}))
    return Expect(_NOT_FOUND, why='not the library owner: an admin sees no photos')


def _shared_expect(route: w.Route, kind: str) -> Expect:
    if kind in _KEYS:
        return _key_expect(route, kind)
    if route.role == 'person':
        return Expect(frozenset(ALLOWED_STATUSES) if kind in _PERSONS else _NONE_401)
    if kind == 'owner':
        return Expect(
            frozenset(ALLOWED_STATUSES | {404}),
            why='the owner holds no grant: the cards do not say',
        )
    if route.role == 'partner':
        return Expect(frozenset(ALLOWED_STATUSES) if kind == 'partner' else _NOT_FOUND)
    have = role_on_album(kind)
    if have is None:
        return Expect(_NOT_FOUND, why='no grant: the one 404, whatever the route asks')
    if w.ROLE_RANK[have] >= w.ROLE_RANK.get(route.role, 99):
        return Expect(frozenset(ALLOWED_STATUSES))
    return Expect(
        frozenset(),
        frozenset({w.ROLE_MISSING_CODE}),
        'a grant too weak for the route: the person already holds the album, so 403 says what is missing',
    )


def _key_expect(route: w.Route, kind: str) -> Expect:
    codes = frozenset({'scope_missing'})
    if kind in ('key_job', 'key_service'):
        return Expect(frozenset({401, 404}), codes)
    if kind == 'key_limited':
        return Expect(
            _NOT_FOUND, codes, 'a key limited to one library is refused on every shared route'
        )
    if route.role == 'partner':
        return Expect(
            _NOT_FOUND,
            codes,
            'the key stands for a viewer, not the partner of this share: the one 404',
        )
    have = role_on_album(kind)
    if route.method in ('GET', 'HEAD') and (
        route.role == 'person' or (have and w.ROLE_RANK[have] >= w.ROLE_RANK.get(route.role, 99))
    ):
        return Expect(frozenset(ALLOWED_STATUSES))
    if route.method in ('GET', 'HEAD') and have:
        return Expect(
            frozenset(),
            frozenset({w.ROLE_MISSING_CODE}),
            'the key stands for a person who holds the album at a role below the route: 403 names the role, as for the person',
        )
    return Expect(frozenset({404}), codes, 'library.read does not write')


def matrix_differences(cells: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The cells whose answer the expectation refuses: ``{route, caller, status, code, expected}``.

    A cell is ``{route, caller, status, code, expect}`` with ``expect`` an ``Expect``; a 5xx never passes.
    """
    out = []
    for c in cells:
        ex: Expect = c['expect']
        if c['status'] >= w.SERVER_ERROR or not ex.accepts(c['status'], c.get('code')):
            out.append(
                {k: c[k] for k in ('route', 'caller', 'status', 'code')}
                | {'expected': sorted(ex.statuses)}
            )
    return out


def split_unbuilt(
    catalogue: Iterable[w.Route], mounted: Collection[tuple[str, str]] | None
) -> tuple[list[w.Route], dict[str, list[str]]]:
    """The catalogue's routes the app mounts (or all of them when ``mounted`` is unknown), and ``lane -> routes``
    of the routes of a lane that has not built them yet (``not built: <lane>``). A route with no lane named in
    ``LANE_OF_ROUTE_END`` is always kept: an unmounted one of those is a catalogue mistake the tables must show."""
    built: list[w.Route] = []
    waiting: dict[str, list[str]] = {}
    for r in catalogue:
        lane = next((name for end, name in w.LANE_OF_ROUTE_END if r.path.endswith(end)), None)
        if (
            lane is not None
            and mounted is not None
            and w.route_shape(r.method, r.path) not in mounted
        ):
            waiting.setdefault(lane, []).append(r.key)
        else:
            built.append(r)
    return built, waiting


INTERNAL_INGEST_PREFIX = '/internal/ingest/'
"""The front's calls to the API for an upload (class ``link`` or ``shared``): the kit sends the front's own two
upload routes (``w.FRONT_ROUTES``), which make these calls."""

PHONE_SHARED_PREFIX = '/curation/projects/{}/library/phone/shared/'
"""The shape of the phone's routes that read an album shared with the person (class ``shared``)."""


def table_coverage(
    catalogue: Iterable[w.Route], access: Mapping[Any, str], roles: Mapping[Any, str]
) -> dict[str, list[str]]:
    """Routes of the kit's catalogue missing from chapter 13's ``ROUTE_ACCESS`` or the least roles, and the
    ``shared`` or ``link`` entries of either table the catalogue lacks (``0 routes in neither``)."""
    mine = {w.route_shape(r.method, r.path): r for r in catalogue}

    def shapes(table: Mapping[Any, str]) -> dict[tuple[str, str], str]:
        return {
            w.route_shape(*k) if isinstance(k, tuple) else w.route_shape(*k.split(' ', 1)): v
            for k, v in table.items()
        }

    acc, rol = shapes(access), shapes(roles)
    shared = {
        s
        for s, cls in acc.items()
        if cls in ('shared', 'link')
        and not s[1].startswith((PHONE_SHARED_PREFIX, INTERNAL_INGEST_PREFIX))
    }  # the phone's shared routes are the phone kit's rows (scripts/bench/phone_eval.py)
    return {
        'not_in_access_table': sorted(' '.join(s) for s in mine if s not in acc),
        'not_in_roles_table': sorted(' '.join(s) for s, r in mine.items() if r.cls in ('shared', 'link') and s not in rol),
        'access_entries_not_in_kit': sorted(' '.join(s) for s in shared if s not in mine),
        'roles_entries_not_in_access': sorted(' '.join(s) for s in rol if s not in acc),
    }  # fmt: skip


# ------------------------------------------------------------------ headers, bodies, leaks


def effective_header(name: str, value: str | None) -> str:
    """The value a header has for a browser. A ``Referrer-Policy`` set by two layers reads ``a, b`` and the last
    recognised token is the policy (Referrer Policy, "parse a referrer policy from a Referrer-Policy header",
    https://www.w3.org/TR/referrer-policy/#parse-referrer-policy-from-header); every other header is compared as
    sent."""
    text = (value or '').lower().replace(' ', '')
    if name == 'referrer-policy' and text:
        return text.rsplit(',', 1)[-1]
    return text


def header_problems(headers: Mapping[str, str], kind: str) -> list[str]:
    """Headers of D9 that an answer lacks or sets wrongly. ``kind``: ``json``, ``picture`` or ``page``."""
    low = {k.lower(): v for k, v in headers.items()}
    want = w.HEADERS_JSON if kind == 'json' else w.HEADERS_PICTURE
    bad = [
        f'{k}: {low.get(k)!r}'
        for k, v in want.items()
        if effective_header(k, low.get(k)) != v.replace(' ', '').lower()
    ]
    if kind == 'picture':
        cc = low.get('cache-control', '')
        if not all(x in cc for x in w.PICTURE_CACHE_WORDS) or 'public' in cc:
            bad.append(f'cache-control: {cc!r}')
    if kind == 'page':
        cc = low.get('cache-control', '')
        if 'no-store' not in [x.strip() for x in cc.lower().split(',')]:
            bad.append(f'cache-control: {cc!r}')
        bad += csp_problems(low.get('content-security-policy', ''))
    return bad


def csp_problems(policy: str) -> list[str]:
    """A missing policy, or a source of it that names a host (a third party) or a wildcard."""
    if not policy:
        return ['content-security-policy: missing']
    bad = []
    for directive in policy.split(';'):
        parts = directive.split()
        if (parts and parts[0].endswith('-src')) or parts[:1] == ['default-src']:
            bad += [
                f'{parts[0]} {p}'
                for p in parts[1:]
                if p.startswith(('http:', 'https:')) or p == '*'
            ]
    return bad


def robots_problems(text: str) -> list[str]:
    return [] if w.ROBOTS_DISALLOW.lower() in text.lower() else ['robots.txt does not disallow /s/']


def server_path_problems(text: str) -> list[str]:
    return [m for m in w.SERVER_PATH_MARKERS if m in text]


def never_served(obj: Any, trail: str = '') -> list[str]:
    """JSON paths of a field a share never serves (text read from a photo, boxes, a person's choices)."""
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in w.NEVER_SERVED and v not in (None, [], '', False):
                found.append(f'{trail}/{k}')
            found += never_served(v, f'{trail}/{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found += never_served(v, f'{trail}/{i}')
    return found


def leaks(
    surfaces: Mapping[str, str], forbidden: Mapping[str, Sequence[str]]
) -> list[tuple[str, str, str]]:
    """``(surface, label, needle)`` for every forbidden string found in any surface's text."""
    return [
        (s, label, n)
        for s, text in surfaces.items()
        for label, needles in forbidden.items()
        for n in needles
        if n and n in text
    ]


def same_answers(answers: Sequence[tuple[int, Mapping[str, str], bytes]]) -> tuple[bool, str]:
    """Byte-identical bodies and equal header sets (minus date and request id) for a group of answers."""
    if not answers:
        return False, 'no answers'
    first = answers[0]

    def sig(h: Mapping[str, str]) -> frozenset[tuple[str, str]]:
        return frozenset(
            (k.lower(), v) for k, v in h.items() if k.lower() not in UNIQUE_HEADERS_SKIPPED
        )

    for status, headers, body in answers[1:]:
        if status != first[0]:
            return False, f'status {status} against {first[0]}'
        if body != first[2]:
            return False, 'bodies differ'
        if sig(headers) != sig(first[1]):
            return False, f'headers differ: {sorted(sig(headers) ^ sig(first[1]))[:3]}'
    return True, ''


def median_gap_ms(a: Sequence[float], b: Sequence[float]) -> float:
    return abs(statistics.median(a) - statistics.median(b))


def limit_verdict(
    statuses: Sequence[int], limit: int, retry_after: Sequence[str | None]
) -> tuple[bool, str]:
    """From one address the ``limit + 1``th request in the window is the first 429 and carries ``Retry-After``."""
    first = next((i for i, s in enumerate(statuses) if s == w.HTTP_TOO_MANY), None)
    if first is None:
        return False, f'no 429 in {len(statuses)} requests'
    if first < limit:
        return False, f'429 after only {first} requests (limit {limit})'
    if not (retry_after[first] or '').isdigit():
        return False, 'the 429 has no Retry-After in seconds'
    return True, ''


# ------------------------------------------------------------------ downloads, zips, ExifTool read-back


def zip_problems(
    names: Sequence[str], manifest: str, choice: str, forbidden: Mapping[str, Sequence[str]]
) -> list[str]:
    """Entry names ``photo-<n>.<ext>`` and no sidecar unless ``keep``; a manifest of counts only."""
    bad = []
    if choice != 'keep':
        bad += [f'entry name {n}' for n in names if n != 'manifest.json' and not ZIP_NAME.match(n)]
        bad += [f'sidecar {n}' for n in names if n.lower().endswith('.xmp')]
    bad += [
        f'manifest holds {label}'
        for label, needles in forbidden.items()
        for n in needles
        if n and n in manifest
    ]
    return bad


def _groups(tags: Mapping[str, Any]) -> list[tuple[str, str, Any]]:
    return [(k.split(':', 1)[0], k.split(':', 1)[-1], v) for k, v in tags.items()]


def rounded_2(v: Any) -> bool:
    try:
        return abs(float(v) - round(float(v), 2)) < 1e-9
    except (TypeError, ValueError):
        return False


def readback_problems(choice: str, tags: Mapping[str, Any], marker: str = w.MARKER) -> list[str]:
    """Problems of an ExifTool read-back (``exiftool -j -G0 -n -a -u``, group-prefixed tags) of a download or a zip entry.

    ``drop`` and ``strip``: no GPS tag; ``coarse``: positions rounded to 2 decimals; ``strip``: no EXIF, XMP, IPTC
    or maker-note tag beyond the colour profile and orientation; ``coarse`` and ``drop``: only the served tags,
    never a face-region name, keyword, serial number or embedded preview; the marker string in no value unless ``keep``.
    """
    if choice == 'keep':
        return []
    bad = []
    for group, name, value in _groups(tags):
        if marker and marker in str(value):
            bad.append(f'marker in {group}:{name}')
        if 'GPS' in name:
            if choice in ('drop', 'strip'):
                bad.append(f'{group}:{name}')
                continue
            if (
                choice == 'coarse'
                and name in ('GPSLatitude', 'GPSLongitude')
                and not rounded_2(value)
            ):
                bad.append(f'{group}:{name} not rounded to 2 decimals: {value}')
        if (
            group in PLAIN_GROUPS
            or (group, name) == ('EXIF', 'Orientation')
            or (group == 'IFD0' and name == 'Orientation')
        ):
            continue
        if group in SERVED_GROUPS and (
            choice == 'strip'
            or any(r in name for r in ALWAYS_REFUSED_TAGS)
            or group == 'MakerNotes'
            or not any(name.startswith(k) for k in KEPT_TAGS[choice])
        ):
            bad.append(f'{group}:{name}')
    return bad


def photo_fields_problems(
    choice: str, photo: Mapping[str, Any], required: Iterable[str] = ()
) -> list[str]:
    """The optional detail fields a ``SharedPhotoDetail`` serves against INTERFACE section 10's table for ``choice``.

    A field of another choice served is a leak; a field in ``required`` (one the planted photo has and the choice
    serves) that is missing is a defect too (``exactly the fields``).
    """
    present = {f for f in w.DETAIL_OPTIONAL if photo.get(f) not in (None, '', [])}
    allowed = w.DETAIL_FIELDS[choice]
    return [f'serves {f}' for f in sorted(present - allowed)] + [
        f'lacks {f}' for f in sorted(set(required) & allowed - present)
    ]


# ------------------------------------------------------------------ roles, partner, uploads, comments, email, people


def timeline_difference(
    partner_ids: Sequence[str],
    owner_ids: Sequence[str],
    ranks: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """The partner's timeline against the owner's own library read under ``where_shared``: same photos, same order.

    ``ranks`` gives each photo the value its list is ordered by (the capture time); two photos of one rank may
    come in either order, as the product breaks a tie by an internal key the kit cannot read. Without it the
    order is the ids' own."""
    both = set(partner_ids) & set(owner_ids)
    rank = (lambda i: ranks.get(i) or '') if ranks is not None else (lambda i: i)
    served = [rank(i) for i in partner_ids if i in both]
    expected = [rank(i) for i in owner_ids if i in both]
    first = next((n for n, (a, b) in enumerate(zip(served, expected, strict=True)) if a != b), None)
    return {
        'only_partner': sorted(set(partner_ids) - set(owner_ids)), 'only_owner': sorted(set(owner_ids) - set(partner_ids)),
        'same_order': first is None, 'first_out_of_order': first, 'count': (len(partner_ids), len(owner_ids)),
    }  # fmt: skip


def newest_first(taken: Mapping[str, str | None]) -> list[str]:
    """Photo ids in the order the product lists a library by capture time (``order=taken``, the default and the
    partner's: ``src/db/queries/library_filter/__init__.py`` ``ORDERS['taken']``): newest first, undated last."""
    dated = sorted((i for i, t in taken.items() if t), key=lambda i: taken[i] or '', reverse=True)
    return dated + [i for i, t in taken.items() if not t]


def comment_problems(
    sent: str, stored: str | None, status: int, code: str | None = None
) -> list[str]:
    """A comment is refused above 2,000 characters; a bidi override or isolate (Trojan Source, CVE-2021-42574) is
    refused with ``share_comment_refused`` and never stored; any other text is stored as sent, plain."""
    if len(sent) > w.COMMENT_MAX_CHARACTERS:
        return (
            []
            if status in (400, 413, 422) and stored is None
            else [f'over {w.COMMENT_MAX_CHARACTERS} characters answered {status}']
        )
    if any(char in w.COMMENT_BIDI_CONTROLS for char in sent):
        return (
            []
            if status == 422 and code == w.COMMENT_REFUSED_CODE and stored is None
            else [f'a direction control answered {status} {code}, not 422 {w.COMMENT_REFUSED_CODE}']
        )
    if status not in (200, 201):
        return [f'a plain text comment answered {status}']
    return (
        []
        if stored == sent
        else ['the stored text differs from the text sent (changed, escaped or cut)']
    )


def email_problems(
    message: Mapping[str, Any], forbidden: Sequence[str], public_url: str
) -> list[str]:
    """One message of Mailpit: subject without a line break, an https link to the share, both unsubscribe headers
    (one https URI), nothing that names a photo's file, place or person."""
    bad = []
    subject = str(message.get('subject', ''))
    if re.search(r'[\r\n]', subject):
        bad.append('line break in the subject')
    headers = {k.lower(): v for k, v in (message.get('headers') or {}).items()}
    unsub = ' '.join(headers.get('list-unsubscribe', []))
    uris = URI.findall(unsub)
    if len(uris) != 1 or not uris[0].startswith('https://'):
        bad.append(f'List-Unsubscribe is not one https URI: {unsub!r}')
    if (
        'list-unsubscribe=one-click'
        not in ' '.join(headers.get('list-unsubscribe-post', [])).lower()
    ):
        bad.append('List-Unsubscribe-Post is not One-Click')
    body = f'{message.get("text", "")}\n{message.get("html", "")}'
    if public_url.rstrip('/') not in body:
        bad.append('no link to the share on the public address')
    bad += [f'names {x!r}' for x in forbidden if x and x in f'{subject}\n{body}']
    return bad


def proposal_problems(proposals: Iterable[Mapping[str, Any]]) -> list[str]:
    """A proposal shows a crop of a photo the recipient may see: no name, no score (D16)."""
    bad = []
    for p in proposals:
        bad += [
            f'proposal serves {k}'
            for k in ('name', 'display_name', 'score', 'similarity', 'cosine')
            if k in p
        ]
    return bad


UPLOAD_ACCEPTED: Final = 'success'
UPLOAD_REFUSED: Final = 'failed'
"""The two words of a share upload's per-file answer (the curation upload dialect: ``BatchIngestResponse``)."""


def upload_refused(status: int, outcomes: Sequence[str]) -> bool:
    """A refused upload: an error status, or every file answered ``failed``."""
    return status >= 400 or (bool(outcomes) and all(o == UPLOAD_REFUSED for o in outcomes))


def upload_answers_alike(fresh: Sequence[str], probes: Mapping[str, Sequence[str]]) -> bool:
    """A duplicate the library holds hidden, trashed or erased answers as a new file does, in the two words only
    (finding B9: the answer is no oracle on the owner's library)."""
    return all(list(v) == list(fresh) for v in probes.values()) and set(fresh) <= {
        UPLOAD_ACCEPTED,
        UPLOAD_REFUSED,
    }


def guest_counted(uploads: Mapping[str, Any], name: str, photos: int) -> bool:
    """The owner's ``GET {L}/shares/links/{link_id}/uploads`` lists the guest name with at least ``photos`` photos
    (a link's photo tiles carry no sender: ``added_by`` is null for a link)."""
    return any(
        g.get('guest_name') == name and int(g.get('n_photos', 0)) >= photos
        for g in uploads.get('guests', [])
    )


def copy_refusal_counted(result: Mapping[str, Any]) -> bool:
    """A finished copy of two photos, one kept out by the contributor's own library rules: one added, one left out
    by the rules (``SharedCopyResult``)."""
    return result.get('added') == 1 and result.get('left_out_by_rules') == 1


_CROP_PHOTO: Final = re.compile(r'/photos/([^/?#]+)/')


def proposal_identity(proposal: Mapping[str, Any], truth: Mapping[str, str]) -> str | None:
    """The planted identity of the photo a proposal's ``crop_url`` points at (``.../photos/<image id>/thumbnail``)."""
    found = _CROP_PHOTO.search(str(proposal.get('crop_url') or ''))
    if not found:
        return None
    return {w.wire_id(k): v for k, v in truth.items()}.get(w.wire_id(found.group(1)))
