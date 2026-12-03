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

SHARE_NOT_FOUND_WORDS: Final = 'This link or share is not available.'
"""The one sentence of the one 404 of every share route: it never says which of the causes it was."""

KEEP: Final = 'keep'
COARSE: Final = 'coarse'
DROP: Final = 'drop'
STRIP: Final = 'strip'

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
