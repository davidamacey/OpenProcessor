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
SHARE_ROLE_MISSING_WORDS: Final = (
    'Your role in this album does not let you do that. Ask the owner if you need more.'
)
"""A person who can see an album but whose role is too weak for the act: they already know the album exists, so
the refusal says what is missing (403), unlike every other share refusal."""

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


PEOPLE_NO_SHARE_WORDS: Final = (
    'No library is shared with you yet, so there is no one to match this person with.'
)
PEOPLE_FACE_SPACE_WORDS: Final = 'The libraries shared with you were set up with another face model, so their people cannot be compared with yours.'
PEOPLE_MATCH_LABEL: Final = 'Look for this person in the libraries shared with you'


# --- the read path: what a recipient is told ------------------------------------------------------------------

NOT_SHARED_BUDGET_MS: Final = 250
"""How long the owner's "not shared" count may run before it is served as unknown."""
NOT_SHARED_REASONS: Final = (
    ('not_shown', 'Hidden, archived or in the trash'),
    ('kept_out', 'Kept out by a rule'),
    ('unprocessed', 'Not processed yet'),
)
"""The reasons a photo of an album is not shared, in the order they are tried, with their served names."""
VISITOR_LABEL: Final = 'Visitor'
PARTNER_LABEL: Final = 'Partner'
COMMENTS_OFF_WORDS: Final = 'Comments are turned off for this album. Earlier comments stay visible.'
PERSON_LEFT_NAME: Final = 'A person who left'
GUEST_NAME: Final = 'A guest'
ACTIVITY_COMMENT_WORDS: Final = '{name} commented'
ACTIVITY_LIKE_WORDS: Final = '{name} liked a photo'
ACTIVITY_PHOTO_ADDED_WORDS: Final = '{name} added a photo'
ACTIVITY_PHOTOS_ADDED_WORDS: Final = '{name} added {n} photos'


def role_label(role: str) -> str:
    """The served name of a share role (an album's three, a link's visitor, a partner)."""
    labels = {r.value: r.label for r in ROLE_WORDS}
    return labels.get(role) or (VISITOR_LABEL if role == 'visitor' else PARTNER_LABEL)


def activity_sentence(kind: str, name: str, n_photos: int | None = None) -> str:
    """The one line an album's activity shows for a comment, a like or photos added."""
    if kind == 'like':
        return ACTIVITY_LIKE_WORDS.format(name=name)
    if kind == 'photos_added':
        count = n_photos or 1
        if count == 1:
            return ACTIVITY_PHOTO_ADDED_WORDS.format(name=name)
        return ACTIVITY_PHOTOS_ADDED_WORDS.format(name=name, n=count)
    return ACTIVITY_COMMENT_WORDS.format(name=name)


def not_shared_sentence(counts: dict[str, int], *, unknown: bool) -> str:
    """The owner's one line about what the share leaves out."""
    if unknown:
        return 'Counting the photos this share leaves out took too long.'
    total = sum(counts.values())
    if total == 0:
        return 'Every photo of the album is shared.'
    names = [label.lower() for kind, label in NOT_SHARED_REASONS if counts.get(kind)]
    noun = 'photo is' if total == 1 else 'photos are'
    return f'{total} {noun} not shared: {", ".join(names)}.'


# --- album shares: the owner's dialog and a recipient's acts (lane L-AL) ------------------------------------------

DEFAULT_DETAILS_ORDER: Final = (COARSE, DROP, STRIP)
"""A new share offers the first of these the library's location policy allows: the place blurred, then none."""
SHARE_DETAILS_REFUSED_WORDS: Final = (
    "The library's location policy does not allow that choice for a share."
)
SHARE_SELF_WORDS: Final = 'You own this album, so it is already yours. Choose someone else.'
SHARE_UNKNOWN_USER_WORDS: Final = (
    'That person is not on this server, has not set up their sign-in yet, or cannot be added.'
)
SHARE_UNKNOWN_GROUP_WORDS: Final = 'That group does not exist, or it is not yours.'
SHARE_FAVOURITES_WORDS: Final = 'The Favorites album is your hearted photos and cannot be shared. Make an album of them to share.'
SHARE_TOO_MANY_GRANTS_WORDS: Final = 'An album can be shared with at most {grants} people and groups. Remove one before adding another.'
GRANT_NOT_FOUND_WORDS: Final = 'This album is not shared with that person or group.'
NOTHING_SHARED_WITH_ME_WORDS: Final = 'No one has shared an album with you yet.'
REMOVE_ONLY_OWN_WORDS: Final = 'You can take out only the photos you added to this album.'
REMOVE_AT_A_TIME_WORDS: Final = 'Take out at most {photos} photos at a time.'
PUBLIC_URL_MISSING_WORDS: Final = 'This server has no public address yet, so links cannot be made. Ask the person who runs it to set one.'
PUBLIC_URL_NEEDS_HTTPS_WORDS: Final = (
    'Links need a secure (https) address. Ask the person who runs this server to set one.'
)
THIS_DEVICE_ONLY_WORDS: Final = (
    'Links made now work on this computer only, because the server has no public address.'
)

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
PASSWORD_FILE_SENTENCE: Final = (
    'No email is sent: the mail account needs a password and the server cannot read its password file. '
    'Ask the person who runs this server.'
)
MAIL_OFF_SENTENCES: Final[dict[str, str]] = {
    'not_set': NO_ACCOUNT_SENTENCE,
    'no_public_address': NO_ACCOUNT_SENTENCE,
    'password_file': PASSWORD_FILE_SENTENCE,
}
"""The served sentence of each reason email is off (``src.services.sharing.email.outbox.email_off_reason``)."""
SENDER_FALLBACK: Final = 'Someone'
ALBUM_FALLBACK: Final = 'an album'
EMAIL_NOT_SET_UP: Final = (
    'Email needs a mail account and a public address on this server. Copy the link instead.'
)

# --- comments, likes and the activity list (lane L-AC) ----------------------------------------------------------

ACTIVITY_PAGE: Final = 50
"""Lines of activity one page of an album's list holds."""
COMMENT_REFUSAL_WORDS: Final[dict[str, str]] = {
    'comments_off': COMMENTS_OFF_WORDS,
    'control': 'A comment may hold letters, marks, emoji and line breaks, nothing else that does not show.',
    'direction': 'A comment may not hold characters that turn the direction of the text around.',
    'length': 'A comment is 1 to {limit} characters.',
}
"""The sentence of each way a comment is refused (``share_comment_refused``); ``{limit}`` is ``MAX_COMMENT``."""
BIDI_CONTROLS: Final = frozenset(chr(c) for c in (*range(0x202A, 0x202F), *range(0x2066, 0x206A)))
"""Embeddings, overrides and isolates: text that can make a line read as something else (CVE-2021-42574)."""
LINE_BREAKS: Final = frozenset('\n\r')
"""The only control characters a comment may hold."""

# --- partner sharing (lane L-PA) --------------------------------------------------------------------------------

MAX_PARTNERS_PER_LIBRARY: Final = 100
"""The most partner shares one library holds."""
MAX_PARTNER_LIBRARIES: Final = 20
"""The most libraries shared as a partner that one person's list serves (each is read with its month counts)."""
PARTNER_REFUSAL_WORDS: Final[dict[str, str]] = {
    'share_self': 'You cannot share your library with yourself.',
    'share_unknown_user': 'That person is not on this server or cannot be added.',
    'share_details_refused': "The library's location policy does not allow this choice.",
    'partner_exists': 'This library is already shared with that person. Change that share instead.',
    'too_many_partners': 'A library can be shared with at most {partners} people. Stop sharing with someone first.',
    'partner_not_found': 'That partner share does not exist.',
}
"""The sentence of each way a request about partner shares is refused (``src.services.sharing.partners``);
``{partners}`` is filled with the limit by the service."""
NO_PARTNERS_WORDS: Final = 'No library is shared with you as a partner yet.'

# --- public links (lane L-SL) -------------------------------------------------------------------------------

LINK_KEY_BYTES: Final = 32
"""A link key is ``secrets.token_urlsafe(32)``: 43 characters of base64url, 256 random bits."""
LINK_COUNT_CAP: Final = 10_000
"""The photos of one link are counted up to this many; above it the owner's list says "counting" (null)."""
LINK_NEEDS_PUBLIC_URL_WORDS: Final = (
    'Links need the address this server is reached at. Ask the person who runs the server to set '
    'OP_PUBLIC_URL, then make the link again.'
)
LINK_NEEDS_HTTPS_WORDS: Final = (
    'Links beyond this computer need a secure (https) address. Ask the person who runs the server '
    'to set an https OP_PUBLIC_URL, then make the link again.'
)
LINK_THIS_DEVICE_ONLY_WORDS: Final = (
    'This address works on this computer only: nobody else can open it. Set an https address for '
    'the server to share links with other people.'
)
LINK_SLUG_TAKEN_WORDS: Final = 'Another link already uses that address. Choose a different one.'
LINK_SLUG_NEEDS_PASSWORD_WORDS: Final = (
    'A link with your own address must have a password, because the address is not secret.'
)
LINK_DETAILS_REFUSED_WORDS: Final = (
    "This library's location rule does not allow that choice for a link."
)
LINK_COPY_ADDRESS_WORDS: Final = (
    'Copy this address now. It will not be shown again; make a new address if you lose it.'
)
LINK_SLUG_ADDRESS_WORDS: Final = 'Anyone with this address and the password can open the link. The password stays between you and them.'
LINK_UPLOADS_ALBUM_ONLY_WORDS: Final = 'Only a link to an album can take uploads.'
LINK_NOT_ROTATABLE_WORDS: Final = 'A link with your own address has no key to replace. Stop it and make a new one, or change its password.'
LINK_NOT_FOUND_WORDS: Final = 'There is no such link in this library.'
LINK_PHOTOS_NONE_WORDS: Final = 'None of those photos can be shared.'
LINK_LEFT_OUT_WORDS: Final = (
    '{n} of the chosen photos and videos were left out: ones in the trash, hidden or kept out by a rule, '
    'and ones not found.'
)
LINK_SLUG_ADDRESS_FORM_WORDS: Final = 'A custom address has 8 to 64 letters, digits and hyphens, and starts and ends with a letter or digit.'
LINK_TOUCH_SECONDS: Final = 60
"""``last_opened_at`` of a link is written at most once in this many seconds."""
LINK_PASSWORD_LOCK_WORDS: Final = 'Too many wrong passwords. Wait a while before you try again.'
LINK_VIEW_SENTENCE: Final = 'Shared by {name}. This link works until {until}.'
LINK_VIEW_SENTENCE_ANON: Final = 'This link works until {until}.'
LINK_PASSWORD_WRONG_WORDS: Final = 'That password is not right.'
LINK_ZIPS_PER_DAY: Final = 5
LINK_ZIP_WINDOW: Final = dt.timedelta(hours=24)
LINK_ZIP_LIMIT_WORDS: Final = 'This link has already made {n} zip files today. Try again tomorrow.'
LINK_ZIP_TOO_BIG_WORDS: Final = (
    'These photos are too many or too large for one zip. Download them one by one.'
)
LINK_ZIP_LOCATION_WORDS: Final = (
    'This zip holds more about where the photos were taken than the library now shares, so the file was '
    'withdrawn.'
)
LINK_ZIP_STALE_WORDS: Final = (
    'A photo in this zip is no longer shared, so the file was withdrawn. Make a new zip.'
)
LINK_ZIP_KEPT_WORDS: Final = 'The file is kept for 24 hours.'
LINK_ZIP_STATES: Final[dict[str, str]] = {
    'queued': 'Waiting to start',
    'running': 'Writing the zip',
    'cancelling': 'Stopping',
    'completed': 'Ready',
    'completed_with_errors': 'Ready',
    'failed': 'The zip could not be made',
    'cancelled': 'Stopped',
    'expired': 'No longer available',
}

# --- uploads into a shared album (lane L-GU) ---------------------------------------------------------------------
SHARE_UPLOAD_LIMIT_WORDS: Final = (
    'This link has reached its limit for photos or size. Nothing was added.'
)
SHARE_UPLOAD_REFUSED_WORDS: Final = 'This photo was not added.'
LINK_UPLOADS_NONE_WORDS: Final = 'No photos were added through this link.'
LINK_UPLOADS_WORDS: Final = '{n} photos were added through this link.'
LINK_UPLOADS_ONE_WORDS: Final = '1 photo was added through this link.'
LINK_UPLOADS_GUESTS_MAX: Final = 100
"""The most guest names one answer lists."""
LINK_UPLOADS_REMOVE_MAX: Final = 2000
"""The most photos one link can hold (its upload limit), so one remove act names them all."""


def link_uploads_sentence(n: int) -> str:
    """The owner's one line about what guests added through a link."""
    if n == 0:
        return LINK_UPLOADS_NONE_WORDS
    return LINK_UPLOADS_ONE_WORDS if n == 1 else LINK_UPLOADS_WORDS.format(n=n)


# --- a contributor's copy from their own library (lane L-CP) ----------------------------------------------------
COPY_JOB_KIND_LABEL: Final = 'Copy to album'
COPY_SLICE: Final = 64
"""Photos landed and committed together: a slice is one call to the front and one commit."""
COPY_NEEDS_KEEP_WORDS: Final = (
    "Your library's location policy removes or blurs places, and a copy would carry each "
    'photo with its place. Nothing was copied.'
)


COPY_FAILED_WORDS: Final = 'The copy did not finish. Nothing more was added; you can try again.'


def copy_job_label(n: int) -> str:
    """The job's one line while it copies ``n`` photos."""
    return 'Copying 1 photo' if n == 1 else f'Copying {n} photos'


def _photos(n: int) -> str:
    return '1 photo' if n == 1 else f'{n} photos'


def copy_result_words(
    added: int, not_added: int, left_out_by_rules: int, *, cancelled: bool
) -> str:
    """The contributor's own sentence for a finished copy; it never says why a photo was not added."""
    lines = ['Stopped.'] if cancelled else []
    lines.append(f'{_photos(added)} added.' if added else 'No photos added.')
    if not_added:
        lines.append(f'{_photos(not_added)} not added.')
    if left_out_by_rules:
        lines.append(f'{_photos(left_out_by_rules)} left out by your rules.')
    return ' '.join(lines)
