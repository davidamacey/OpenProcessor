"""The least role of every route a share visitor or a recipient may call (chapter 15 INTERFACE sections 5 and 12).

A share request carries one role: an album's ``viewer``, ``contributor`` or ``editor`` (one grant, direct or
through a group; the database's ``op_share_role`` is the only place that rule is written), a link's
``visitor`` or a partner's ``partner``. :data:`ROUTE_ROLES` names, for each route of the ``shared`` and
``link`` classes (``src/routers/_access.py``), the least role that may call it; ``require_role`` of the guard
refuses a weaker one. ``tests/sharing/test_share_roles.py`` fails for a route of those classes with no entry and
for an entry with no route, so a route cannot be added without deciding who may call it. A route lane appends
its rows, next to the route.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

from src.domain.share_words import CONTRIBUTOR, EDITOR, VIEWER


if TYPE_CHECKING:
    from collections.abc import Mapping

VISITOR: Final = 'visitor'
PARTNER: Final = 'partner'

ScopeRole = Literal['viewer', 'contributor', 'editor', 'visitor', 'partner']

_ALBUM_RANK: Final[dict[str, int]] = {VIEWER: 1, CONTRIBUTOR: 2, EDITOR: 3}

_ALBUM: Final = '/curation/shared/albums/{share_id}'

_PARTNER: Final = '/curation/shared/partners/{partner_id}'

_INTERNAL: Final = '/internal/ingest/v1'

_PHOTO: Final = f'{_ALBUM}/photos/{{image_id}}'

_PHONE_PHOTO: Final = (
    '/curation/projects/{project}/library/phone/shared/{share_id}/photos/{image_id}'
)

ROUTE_ROLES: Final[Mapping[tuple[str, str], str]] = MappingProxyType(
    {
        # album shares, the recipient's side (lane L-AL); GET /curation/shared lists the person's own albums
        ('GET', '/curation/shared'): VIEWER,
        ('GET', _ALBUM): VIEWER,
        ('GET', f'{_ALBUM}/photos'): VIEWER,
        ('GET', _PHOTO): VIEWER,
        ('GET', f'{_PHOTO}/thumbnail'): VIEWER,
        ('GET', f'{_PHOTO}/preview'): VIEWER,
        ('GET', f'{_PHOTO}/full'): VIEWER,
        ('GET', f'{_PHOTO}/download'): VIEWER,
        # plan 15 section 4.12: a video of an album share
        ('GET', f'{_ALBUM}/videos/{{image_id}}/playback'): VIEWER,
        ('GET', f'{_ALBUM}/videos/{{image_id}}/file'): VIEWER,
        ('GET', f'{_ALBUM}/videos/{{image_id}}/download'): VIEWER,
        # chapter 17's phone reads the same pictures of an album shared with the person (lane L-SA)
        ('GET', f'{_PHONE_PHOTO}/thumbnail'): VIEWER,
        ('GET', f'{_PHONE_PHOTO}/preview'): VIEWER,
        ('GET', f'{_PHONE_PHOTO}/download'): VIEWER,
        ('PATCH', _ALBUM): EDITOR,
        ('PUT', f'{_ALBUM}/order'): EDITOR,
        ('DELETE', f'{_ALBUM}/photos'): CONTRIBUTOR,
        ('DELETE', f'{_ALBUM}/membership'): VIEWER,
        # lane L-CP: a contributor or an editor copies photos of their own library into the album
        ('POST', f'{_ALBUM}/copy'): CONTRIBUTOR,
        ('GET', f'{_ALBUM}/copy/{{job_id}}'): CONTRIBUTOR,
        # activity (lane L-AC): a viewer may read, comment, like, and delete their own line
        ('GET', f'{_ALBUM}/activity'): VIEWER,
        ('POST', f'{_ALBUM}/activity'): VIEWER,
        ('DELETE', f'{_ALBUM}/activity/{{activity_id}}'): VIEWER,
        # lane L-PA: a partner reads one library, read-only
        ('GET', _PARTNER): PARTNER,
        ('GET', f'{_PARTNER}/photos'): PARTNER,
        ('GET', f'{_PARTNER}/photos/{{image_id}}'): PARTNER,
        ('GET', f'{_PARTNER}/photos/{{image_id}}/thumbnail'): PARTNER,
        ('GET', f'{_PARTNER}/photos/{{image_id}}/preview'): PARTNER,
        ('GET', f'{_PARTNER}/photos/{{image_id}}/full'): PARTNER,
        ('GET', f'{_PARTNER}/photos/{{image_id}}/download'): PARTNER,
        ('GET', f'{_PARTNER}/videos/{{image_id}}/playback'): PARTNER,
        ('GET', f'{_PARTNER}/videos/{{image_id}}/file'): PARTNER,
        ('GET', f'{_PARTNER}/videos/{{image_id}}/download'): PARTNER,
        # lane L-SL: a link visitor
        ('PUT', '/curation/s/{link_id}/me'): VISITOR,
        ('GET', '/curation/s/{link_id}'): VISITOR,
        ('GET', '/curation/s/{link_id}/photos'): VISITOR,
        ('GET', '/curation/s/{link_id}/photos/{image_id}'): VISITOR,
        ('GET', '/curation/s/{link_id}/photos/{image_id}/thumbnail'): VISITOR,
        ('GET', '/curation/s/{link_id}/photos/{image_id}/preview'): VISITOR,
        ('GET', '/curation/s/{link_id}/photos/{image_id}/full'): VISITOR,
        ('GET', '/curation/s/{link_id}/photos/{image_id}/download'): VISITOR,
        ('GET', '/curation/s/{link_id}/videos/{image_id}/playback'): VISITOR,
        ('GET', '/curation/s/{link_id}/videos/{image_id}/file'): VISITOR,
        ('GET', '/curation/s/{link_id}/videos/{image_id}/download'): VISITOR,
        ('POST', '/curation/s/{link_id}/zip'): VISITOR,
        ('GET', '/curation/s/{link_id}/zip/{export_id}'): VISITOR,
        ('GET', '/curation/s/{link_id}/zip/{export_id}/file'): VISITOR,
        # lane L-GU: the front's two calls for an upload into a shared album
        ('POST', f'{_INTERNAL}/links/{{link_id}}/share_target'): VISITOR,
        ('POST', f'{_INTERNAL}/links/{{link_id}}/uploaded'): VISITOR,
        ('POST', f'{_INTERNAL}/albums/{{share_id}}/share_target'): CONTRIBUTOR,
        ('POST', f'{_INTERNAL}/albums/{{share_id}}/uploaded'): CONTRIBUTOR,
    }
)
"""(method, path template) to the least role, for the ``shared`` and ``link`` routes; read-only, a route lane
adds its rows to the literal. ``HEAD`` is read as ``GET``."""


def role_allows(have: str, least: str) -> bool:
    """Whether a share role may do what ``least`` asks. An album role holds every lesser album role; a
    ``visitor`` and a ``partner`` hold their own and nothing else; an unknown role holds nothing."""
    if have == least:
        return have in _ALBUM_RANK or have in (VISITOR, PARTNER)
    return _ALBUM_RANK.get(have, 0) >= _ALBUM_RANK.get(least, 1 << 30)


def least_role(method: str, path_template: str) -> str | None:
    """The least role of a route, or ``None`` when nobody named one (the guard then refuses it)."""
    return ROUTE_ROLES.get(('GET' if method == 'HEAD' else method, path_template))
