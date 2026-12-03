"""The words and constants of sharing: what each details choice is called and serves, the role names and
what they allow, and the expiry choices of a link. Every sentence a share screen shows lives here or in
a file beside it; the frontend holds none. Lanes of chapter 15 append the rest (refusals, email, the
remote-access checks).

The details choices are the four of ``INTERFACE.md`` section 10; whether a choice is *allowed* is the
library's location policy (``src/domain/location_policy.py``), decided by the service, never here.
"""

from __future__ import annotations

import datetime as dt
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


# --- email (lane L-EM) ------------------------------------------------------------------------------------------
# An email holds words, counts and a link: never a picture, a photo's file name, a place, a person's name (but the
# sender's display name), or a comment's text.

DIGEST_WINDOW: Final = dt.timedelta(minutes=15)
"""Photos added to one album are one email per person per window: every row written inside a window is due at its end."""
TICK_BATCH: Final = 200
"""The most due emails one tick of ``op.periodic.share_notify`` takes."""
TICK_BUDGET_SECONDS: Final = 60
"""A tick starts no new send past this (the task's soft limit is 120 seconds); the rest waits for the next minute."""
SMTP_TIMEOUT_SECONDS: Final = 20
RETRY_DELAYS: Final = (
    dt.timedelta(minutes=1),
    dt.timedelta(minutes=5),
    dt.timedelta(minutes=30),
    dt.timedelta(hours=2),
)
"""A failed send is tried again after 1, 5, 30 and 120 minutes (the last delay repeats)."""
MAX_ATTEMPTS: Final = 6
"""After this many failures a row is final: it is not tried again."""
EXPIRE_AFTER: Final = dt.timedelta(days=3)
"""A row older than this is never sent (news three days old is not news): it ends as ``expired``."""

# What a row ended as without being sent (``last_error_code`` of a row whose ``sent_at`` is set).
ENDED_KIND_OFF: Final = 'kind_off'
ENDED_NOT_ACTIVE: Final = 'not_active'
ENDED_NO_ADDRESS: Final = 'no_address'
ENDED_NOTHING_SHARED: Final = 'nothing_shared'
ENDED_GONE: Final = 'share_gone'
ENDED_EXPIRED: Final = 'expired'
SEND_REFUSED: Final = 'smtp_refused'
SEND_UNREACHABLE: Final = 'smtp_unreachable'
SEND_ADDRESS: Final = 'smtp_recipient'
SEND_SETTINGS: Final = 'smtp_settings'
SEND_LOCALITY: Final = 'smtp_not_private'


@dataclass(frozen=True)
class NotificationWords:
    """One kind of email: its name and help in the settings, and its subject and text."""

    kind: str
    label: str
    help: str
    subject: str
    body: str
    """Placeholders: ``{sharer}``, ``{album}``, ``{count}``, ``{link}``."""


NOTIFICATION_WORDS: Final = (
    NotificationWords(
        'album_shared',
        'When an album is shared with me',
        'One email each time someone shares an album with you.',
        '{sharer} shared the album {album} with you',
        '{sharer} shared the album "{album}" with you.\n\nOpen it after you sign in:\n{link}',
    ),
    NotificationWords(
        'photos_added',
        'When photos are added to an album shared with me',
        'One email at most every 15 minutes for each album.',
        '{count} new in {album}',
        '{count} photos were added to the shared album "{album}".\n\nOpen it after you sign in:\n{link}',
    ),
    NotificationWords(
        'comment_added',
        'When someone comments on my shared album',
        'One email for each comment. The email does not hold the comment.',
        '{sharer} commented on {album}',
        '{sharer} commented on your shared album "{album}".\n\nRead it after you sign in:\n{link}',
    ),
    NotificationWords(
        'partner_added',
        'When someone shares their library with me',
        'One email when a partner share is set up for you.',
        '{sharer} shared their photo library with you',
        '{sharer} shared their photo library with you.\n\nOpen it after you sign in:\n{link}',
    ),
)
ACCOUNT_LINK_SETUP: Final = NotificationWords(
    'account_link',
    'A link to set up or reset your sign-in',
    'Sent when the administrator chooses to email it.',
    'Set up your sign-in',
    'The administrator of this photo server sent you a link to set up your sign-in. It works for 72 hours.\n\n{link}',
)
ACCOUNT_LINK_RESET: Final = NotificationWords(
    'account_link',
    ACCOUNT_LINK_SETUP.label,
    ACCOUNT_LINK_SETUP.help,
    'Reset your sign-in',
    'The administrator of this photo server sent you a link to reset your sign-in. It works for 72 hours.\n\n{link}',
)
UNSUBSCRIBE_LINE: Final = 'Stop these emails: {link}'
UNSUBSCRIBE_SENTENCE: Final = 'Stop these emails? "{what}"'
NO_ACCOUNT_SENTENCE: Final = (
    'No email is sent until the server has a mail account and a secure public address. '
    'Ask the person who runs this server.'
)
SENDER_FALLBACK: Final = 'Someone'
ALBUM_FALLBACK: Final = 'an album'
EMAIL_NOT_SET_UP: Final = (
    'Email needs a mail account and a public address on this server. Copy the link instead.'
)
