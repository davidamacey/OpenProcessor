"""The words and constants of sharing: what each details choice is called and serves, the role names and
what they allow, and the expiry choices of a link. Every sentence a share screen shows lives here or in
a file beside it; the frontend holds none. Lanes of chapter 15 append the rest (refusals, email, the
remote-access checks).

The details choices are the four of ``INTERFACE.md`` section 10; whether a choice is *allowed* is the
library's location policy (``src/domain/location_policy.py``), decided by the service, never here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


GIB: Final = 1024**3

DEFAULT_EXPIRY_DAYS: Final = 30
UPLOAD_FILES_DEFAULT: Final = 200
UPLOAD_BYTES_DEFAULT: Final = 2 * GIB
SHARE_ZIP_KEEP_HOURS: Final = 24
SESSION_DAYS: Final = 7
SESSION_MAX_PER_LINK: Final = 500
"""Live visitor sessions a link keeps; the oldest is deleted when a new one would pass it."""
LINK_COOKIE_PREFIX: Final = '__Host-op_link_'
"""A link visitor's cookie is ``__Host-op_link_<link_id>``: one per link, so two links open in one browser keep
their own sessions. ``Secure``, ``HttpOnly``, ``SameSite=Strict``, ``Path=/``, no ``Domain``."""

SHARE_NOT_FOUND_WORDS: Final = 'This link or share is not available.'
"""The one sentence of the one 404 of every share route: it never says which of the causes it was."""
SHARE_EXPIRED_WORDS: Final = 'This link has expired. Ask the person who sent it for a new one.'

KEEP: Final = 'keep'
COARSE: Final = 'coarse'
DROP: Final = 'drop'
STRIP: Final = 'strip'


def link_cookie_name(link_id: str) -> str:
    """The cookie of the link with this wire id (the canonical lower-case form of a UUID)."""
    return f'{LINK_COOKIE_PREFIX}{link_id}'


VIEWER: Final = 'viewer'
CONTRIBUTOR: Final = 'contributor'
EDITOR: Final = 'editor'


@dataclass(frozen=True)
class DetailsWords:
    """One details choice: its value on the wire, its label and what a visitor learns."""

    value: str
    label: str
    help: str


DETAILS_WORDS: Final = (
    DetailsWords(
        KEEP,
        'Everything',
        'Date and time, the place name and position, the camera, lens and exposure, and the file name.',
    ),
    DetailsWords(
        COARSE,
        'Blur the place',
        'Date and time, the town and above, the position rounded to two decimals, the camera, lens '
        'and exposure.',
    ),
    DetailsWords(DROP, 'No place', 'Date and time, the camera, lens and exposure. No place.'),
    DetailsWords(STRIP, 'Only the picture', 'Nothing but the picture and its size.'),
)


@dataclass(frozen=True)
class RoleWords:
    """One role of a shared album: its value on the wire, its name and what it allows."""

    value: str
    label: str
    help: str


ROLE_WORDS: Final = (
    RoleWords(
        VIEWER, 'Viewer', 'Can see the album and its photos and comment. Can download if allowed.'
    ),
    RoleWords(
        CONTRIBUTOR,
        'Contributor',
        'Can also add photos, and remove the photos they added.',
    ),
    RoleWords(
        EDITOR,
        'Editor',
        'Can also remove any photo, change the order, and edit the title, description and cover.',
    ),
)

EXPIRY_DAYS: Final = (1, 7, 30, 90, 365)


def expiry_label(days: int) -> str:
    """The served name of an expiry choice."""
    if days == 1:
        return '1 day'
    if days == 365:
        return '1 year'
    return f'{days} days'


# --- user groups and the people directory (lane L-UG) --------------------------------------------------

MAX_GROUPS_PER_PERSON: Final = 100
"""Groups one person may make: the list is served whole (one page of the wire), each with its members."""
PEOPLE_QUERY_MIN: Final = 2
"""Characters of a name the people search needs, so it never serves the whole list."""
PEOPLE_QUERY_MAX: Final = 80
PEOPLE_FOUND_MAX: Final = 20
"""People one search answers (``UserPicks`` holds at most this many)."""

GROUP_REFUSAL_WORDS: Final[dict[str, str]] = {
    'group_not_found': 'That group does not exist, or it is not yours.',
    'group_name_taken': 'You already have a group with that name. Choose another name.',
    'group_full': 'A group holds at most {members} people. Remove someone before adding another.',
    'too_many_groups': 'You already have {groups} groups, the most allowed. Delete one you no longer use first.',
    'unknown_member': 'One of those people is not on this server or cannot be added.',
    'query_too_short': 'Type at least two letters of a name.',
}
"""The sentence of each way a request about groups or the people search is refused
(``src.services.sharing.groups``, ``src.services.sharing.directory``); ``{members}`` and ``{groups}`` are
filled with the limits by the route."""
