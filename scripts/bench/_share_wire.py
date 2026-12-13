"""The names of the chapter 15 sharing API the evaluation kit speaks, and every bar it judges by (lane EK15).

Every route, role, class, code and header below is read from ``chapters/15_lanes/INTERFACE.md`` (sections 3, 5, 7,
8, 10 to 13; ``{L}`` owner side, ``{R}`` a signed-in recipient, ``{V}`` a link visitor, ``{U}`` the person's own
account). The kit never trusts this file against the served contract: ``share_eval.py --check-routes`` compares
each route and each field it reads with ``contracts/openapi/curation.json`` and the front's
``contracts/json/front_routes.json`` and stops (exit 8) naming what differs. The bars are constants written
here, before any call, so nothing is tuned after the numbers are seen.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from scripts.bench._eval_api import Bar


API: Final = '/curation'
L: Final = API + '/projects/{project}/library'
R: Final = API + '/shared'
V: Final = API + '/s'
U: Final = API + '/account'
FRONT_UPLOADS: Final = (
    V + '/{link_id}/upload',
    R + '/albums/{share_id}/upload',
)  # INTERFACE section 8

MAX_GROUPS_PER_PERSON: Final = (
    100  # src/domain/share_words.py: the 101st group is refused 409 too_many_groups
)
GROUPS_AT_ONCE: Final = (
    2  # most groups the authz matrix holds beyond the standing one: a spare and one cell's
)


def wire_id(value: object) -> str:
    """An id as the kit compares ids: lower case, no hyphens. The product serves a photo as 32 hex digits
    (``src/domain/wire_ids.py``) and a person hyphenated; a kit that compares by text reads either form."""
    return str(value).replace('-', '').lower()


LINK_ADDRESS_PAGE: Final = '/s/l/{link_id}'

# D9 of the chapter file: on every share answer and page.
HEADERS_JSON: Final = {
    'referrer-policy': 'no-referrer',
    'x-robots-tag': 'noindex, nofollow, noarchive',
    'cache-control': 'no-store',
}
HEADERS_PICTURE: Final = {
    'referrer-policy': 'no-referrer',
    'x-robots-tag': 'noindex, nofollow, noarchive',
}
PICTURE_CACHE_WORDS: Final = ('private',)  # INTERFACE fact 6: ``private, max-age=600``
ROBOTS_DISALLOW: Final = 'Disallow: /s/'

# What the one 404 of a not-live link must leave out: nothing echoed from the request.
NOT_FOUND_CODE: Final = 'share_not_found'
LOCKED_CODE: Final = 'share_password_locked'
PASSWORD_WRONG_CODE: Final = 'share_password_wrong'  # 403 on a wrong link password
ROLE_MISSING_CODE: Final = (
    'share_role_missing'  # 403: a person with a grant whose role is too weak for the route
)
STALE_ZIP_CODE: Final = 'share_zip_stale'
SERVER_PATH_MARKERS: Final = (
    '/verify-data',
    '/mnt/',
    '/app/',
    '/home/',
    'image_path',
    'source_missing',
)
HTTP_OK: Final = 200
HTTP_FORBIDDEN: Final = 403
HTTP_NOT_FOUND: Final = 404
HTTP_GONE: Final = 410
HTTP_TOO_MANY: Final = 429
HTTP_UNAVAILABLE: Final = 503
SERVER_ERROR: Final = 500

DETAILS: Final = ('keep', 'coarse', 'drop', 'strip')
ROLES: Final = ('viewer', 'contributor', 'editor')
ROLE_RANK: Final = {'viewer': 1, 'contributor': 2, 'editor': 3, 'owner': 4}
# INTERFACE section 10: the optional detail fields of a served photo, by choice.
DETAIL_OPTIONAL: Final = (
    'taken',
    'place',
    'position',
    'camera',
    'lens',
    'exposure',
    'file_name',
    'width',
    'height',
)
PICTURE_SIZE: Final = frozenset(
    {'width', 'height'}
)  # what `strip` serves alone; every other choice serves them too
DETAIL_FIELDS: Final = {
    'keep': frozenset({'taken', 'place', 'position', 'camera', 'lens', 'exposure', 'file_name'})
    | PICTURE_SIZE,
    'coarse': frozenset({'taken', 'place', 'position', 'camera', 'lens', 'exposure'})
    | PICTURE_SIZE,
    'drop': frozenset({'taken', 'camera', 'lens', 'exposure'}) | PICTURE_SIZE,
    'strip': PICTURE_SIZE,
}
# Fields a share answer never carries (INTERFACE section 10): text read from a photo, boxes, a person's choices.
NEVER_SERVED: Final = (
    'text_lines', 'box_text', 'ocr', 'plate', 'face_box', 'faces', 'favourite', 'pick', 'rating', 'note', 'notes',
)  # fmt: skip

# The marker of the planted privacy set: one string in a file name, title, caption, keywords, face-region name.
MARKER: Final = 'ek15-marker-7f3a9c'


@dataclass(frozen=True)
class Route:
    """One route of INTERFACE section 11: its class (section 5), least role (section 12) and the fixture it needs."""

    method: str
    path: str
    cls: str  # public, member, user, admin, shared, link
    role: (
        str  # least role: owner, viewer, contributor, editor, partner, visitor, person, admin, any
    )
    fixture: str  # album, link, partner, group, person, none
    needs: str = ''  # download, upload, comments: the share option the route needs
    destructive: bool = False

    @property
    def key(self) -> str:
        return f'{self.method} {self.path}'


def _r(
    method: str,
    path: str,
    cls: str,
    role: str,
    fixture: str,
    needs: str = '',
    destructive: bool = False,
) -> Route:
    return Route(method, path, cls, role, fixture, needs, destructive)


_A = L + '/albums/{album_id}/share'
_LK = L + '/shares/links'
_PT = L + '/partners'
_PL = L + '/people/{person_id}'
_AL = R + '/albums/{share_id}'
_PR = R + '/partners/{partner_id}'
_LV = V + '/{link_id}'
_PICS = ('', '/thumbnail', '/preview', '/full', '/download')
_VIDEOS = ('/playback', '/file', '/download')

ROUTES: Final[tuple[Route, ...]] = (
    _r('GET', L + '/shares/choices', 'member', 'owner', 'none'),
    _r('GET', _A, 'member', 'owner', 'album'),
    _r('PUT', _A, 'member', 'owner', 'album'),
    _r('POST', _A + '/grants', 'member', 'owner', 'album'),
    _r('PATCH', _A + '/grants/{grant_id}', 'member', 'owner', 'album'),
    _r('DELETE', _A + '/grants/{grant_id}', 'member', 'owner', 'album', destructive=True),
    _r('DELETE', _A, 'member', 'owner', 'album', destructive=True),
    _r('DELETE', _A + '/activity/{activity_id}', 'member', 'owner', 'album', destructive=True),
    _r('POST', _LK, 'member', 'owner', 'album'),
    _r('GET', _LK, 'member', 'owner', 'none'),
    _r('PATCH', _LK + '/{link_id}', 'member', 'owner', 'link'),
    _r('POST', _LK + '/{link_id}/rotate', 'member', 'owner', 'link', destructive=True),
    _r('DELETE', _LK + '/{link_id}', 'member', 'owner', 'link', destructive=True),
    _r('GET', _LK + '/{link_id}/uploads', 'member', 'owner', 'link'),
    _r('DELETE', _LK + '/{link_id}/uploads', 'member', 'owner', 'link', destructive=True),
    _r('GET', _PT, 'member', 'owner', 'none'),
    _r('POST', _PT, 'member', 'owner', 'none'),
    _r('PATCH', _PT + '/{partner_id}', 'member', 'owner', 'partner'),
    _r('DELETE', _PT + '/{partner_id}', 'member', 'owner', 'partner', destructive=True),
    _r('GET', _PL + '/links', 'member', 'owner', 'person'),
    _r('POST', _PL + '/links/find', 'member', 'owner', 'person'),
    _r('POST', _PL + '/links/{link_id}/accept', 'member', 'owner', 'person'),
    _r('POST', _PL + '/links/{link_id}/refuse', 'member', 'owner', 'person'),
    _r('DELETE', _PL + '/links/{link_id}', 'member', 'owner', 'person', destructive=True),
    _r('PUT', _PL + '/share_optout', 'member', 'owner', 'person'),
    _r('GET', U + '/groups', 'user', 'person', 'none'),
    _r('POST', U + '/groups', 'user', 'person', 'none'),
    _r('PATCH', U + '/groups/{group_id}', 'user', 'person', 'group'),
    _r('DELETE', U + '/groups/{group_id}', 'user', 'person', 'group', destructive=True),
    _r('PUT', U + '/groups/{group_id}/members', 'user', 'person', 'group'),
    _r('GET', U + '/people', 'user', 'person', 'none'),
    _r('GET', U + '/notifications', 'user', 'person', 'none'),
    _r('PUT', U + '/notifications', 'user', 'person', 'none'),
    _r('POST', API + '/notifications/unsubscribe/{token}', 'public', 'any', 'none'),
    _r('GET', API + '/notifications/unsubscribe/{token}', 'public', 'any', 'none'),
    _r('GET', R, 'shared', 'person', 'none'),
    _r('GET', R + '/partners', 'user', 'person', 'none'),
    _r('GET', _AL, 'shared', 'viewer', 'album'),
    _r('GET', _AL + '/photos', 'shared', 'viewer', 'album'),
    *(_r('GET', _AL + '/photos/{image_id}' + p, 'shared', 'viewer', 'album', 'download' if p == '/download' else '') for p in _PICS),
    *(_r('GET', _AL + '/videos/{image_id}' + p, 'shared', 'viewer', 'album', 'download' if p == '/download' else '') for p in _VIDEOS),
    _r('PATCH', _AL, 'shared', 'editor', 'album'),
    _r('PUT', _AL + '/order', 'shared', 'editor', 'album'),
    _r('DELETE', _AL + '/photos', 'shared', 'contributor', 'album'),
    _r('POST', _AL + '/copy', 'shared', 'contributor', 'album'),
    _r('GET', _AL + '/copy/{job_id}', 'shared', 'contributor', 'album'),
    _r('DELETE', _AL + '/membership', 'shared', 'viewer', 'album', destructive=True),
    _r('GET', _AL + '/activity', 'shared', 'viewer', 'album'),
    _r('POST', _AL + '/activity', 'shared', 'viewer', 'album', 'comments'),
    _r('DELETE', _AL + '/activity/{activity_id}', 'shared', 'viewer', 'album', destructive=True),
    _r('GET', _PR, 'shared', 'partner', 'partner'),
    _r('GET', _PR + '/photos', 'shared', 'partner', 'partner'),
    *(_r('GET', _PR + '/photos/{image_id}' + p, 'shared', 'partner', 'partner', 'download' if p == '/download' else '') for p in _PICS),
    *(_r('GET', _PR + '/videos/{image_id}' + p, 'shared', 'partner', 'partner', 'download' if p == '/download' else '') for p in _VIDEOS),
    _r('POST', V + '/open', 'public', 'any', 'none'),
    _r('POST', _LV + '/password', 'public', 'any', 'link'),
    _r('PUT', _LV + '/me', 'link', 'visitor', 'link'),
    _r('GET', _LV, 'link', 'visitor', 'link'),
    _r('GET', _LV + '/photos', 'link', 'visitor', 'link'),
    *(_r('GET', _LV + '/photos/{image_id}' + p, 'link', 'visitor', 'link', 'download' if p == '/download' else '') for p in _PICS),
    *(_r('GET', _LV + '/videos/{image_id}' + p, 'link', 'visitor', 'link', 'download' if p == '/download' else '') for p in _VIDEOS),
    _r('POST', _LV + '/zip', 'link', 'visitor', 'link', 'download'),
    _r('GET', _LV + '/zip/{export_id}', 'link', 'visitor', 'link', 'download'),
    _r('GET', _LV + '/zip/{export_id}/file', 'link', 'visitor', 'link', 'download'),
    _r('GET', API + '/server/remote_access', 'admin', 'admin', 'none'),
)  # fmt: skip

# Routes of lanes that had not merged when this catalogue was written: lane, and the end of the path that names them.
# A route listed here is checked against the tables only once the app mounts it (``_share_judge.split_unbuilt``).
LANE_OF_ROUTE_END: Final = (('/uploads', 'L-GU'), ('/copy', 'L-CP'))

# The two routes of the front (Rust, ``engine/crates/op_api/src/upload/share.rs``): class and least role of their own.
FRONT_ROUTES: Final[tuple[Route, ...]] = (
    _r('POST', FRONT_UPLOADS[0], 'link', 'visitor', 'link', 'upload'),
    _r('POST', FRONT_UPLOADS[1], 'shared', 'contributor', 'album'),
)

# Every caller kind of INTERFACE section 12 (the list there is the list here).
CALLER_KINDS: Final = (
    'anonymous', 'link', 'other_link_cookie', 'expired_session', 'gate_session', 'session_on_link_route',
    'link_cookie_on_shared_route', 'viewer', 'contributor', 'editor', 'group_member', 'partner', 'no_share',
    'owner', 'admin_not_owner', 'other_library', 'disabled_with_grant', 'owner_deleting', 'key_read',
    'key_limited', 'key_job', 'key_service',
)  # fmt: skip
# The option sets of a link visitor (the first six change what the page may do; the last two the kind of link).
LINK_OPTION_SETS: Final = (
    'keep', 'coarse', 'drop', 'strip', 'no_download', 'password', 'upload', 'photos',
)  # fmt: skip

# Bars: constants of the row, never tuned after the numbers are seen.
PEOPLE_PRECISION: Final = Bar(
    'people_precision', 0.95, 0.95, 'lower', min_photos=40, min_identities=10
)
ENUMERATION_HITS: Final = Bar('enumeration_hits', 0.0, 0.006, 'upper', min_photos=600)
ENUMERATION_PACED: Final = 600  # live requests under the limit
ENUMERATION_SPOOFED: Final = 100  # more, each with another X-Forwarded-For
ENUMERATION_MEDIAN_MS: Final = 5.0  # revoked against unknown key, median answer time difference
OPEN_LIMIT_PER_MINUTE: Final = 30  # INTERFACE 7.4: ``POST {V}/open`` per address
PASSWORD_WRONG_PER_ADDRESS: Final = 10  # per (link, address) in 15 minutes
PASSWORD_WRONG_PER_LINK: Final = 100  # per link an hour
COMMENT_MAX_CHARACTERS: Final = 2000
COMMENT_REFUSED_CODE: Final = 'share_comment_refused'
COMMENT_BIDI_CONTROLS: Final = frozenset(
    chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))
)
CRAFTED_COMMENTS: Final = 30
DIGEST_WINDOW_MINUTES: Final = 15
GUEST_NAME_MAX: Final = 40
ZIP_STALE_STATUS: Final = HTTP_GONE
PLANTED_ALBUM_SIZE: Final = 300
TIMING_ALBUM_PHOTOS: Final = 2000
TIMING_PASSWORD_VISITORS: Final = 20

# Request and answer fields the kit sends and reads, by wire model (INTERFACE sections 4 to 11; the sharing
# wire models name them, ``share_eval.py --check-routes`` checks every field against the served contract before a row runs).
REQUEST_FIELDS: Final[dict[str, tuple[str, ...]]] = {
    'LinkCreate': (
        'target', 'album_id', 'image_ids', 'expires_in_days', 'password', 'slug', 'title', 'details',
        'allow_download', 'allow_upload', 'upload_max_files', 'upload_max_bytes',
    ),
    'AlbumShareSettings': ('details', 'allow_download', 'comments_enabled'),
    'GrantCreate': ('user_id', 'group_id', 'role'),
    'LinkOpen': ('key', 'slug'),
    'LinkPassword': ('password',),
    'GuestName': ('name',),
    'CommentCreate': ('body',),
    'PartnerCreate': ('user_id', 'details', 'allow_download'),
    'GroupCreate': ('name',),
    'GroupMembers': ('user_ids',),
    'SharedRemove': ('image_ids',),
    'SharedCopy': ('image_ids',),
}  # fmt: skip
RESPONSE_FIELDS: Final[dict[str, tuple[str, ...]]] = {
    'ShareLinkCreated': ('link', 'url'),
    'ShareLink': ('link_id',),
    'AlbumShare': ('share_id',),
    'LinkGate': ('link_id', 'needs_password'),
    'PartnerShare': ('partner_id',),
    'UserGroup': ('group_id',),
    'SharedPhotos': ('photos', 'next_cursor'),
    'SharedPhoto': ('image_id', 'thumbnail_url', 'preview_url', 'full_url', 'download_url'),
    'SharedPhotoDetail': (*DETAIL_OPTIONAL, 'people'),
    'ShareActivity': ('items',),
    'ShareActivityItem': ('activity_id', 'body'),
    'SharedWithMe': ('albums',),
    'ShareZip': ('export_id', 'state'),
    'PersonLinks': ('links',),
    'PersonLink': ('link_id', 'state', 'crop_url'),
}  # fmt: skip


_PARAM: Final = re.compile(r'\{[^}]*\}')


def route_shape(method: str, path: str) -> tuple[str, str]:
    """A route with every ``{name}`` replaced by ``{}``: how the kit's catalogue and the served tables are compared."""
    return method.upper(), _PARAM.sub('{}', path)
