"""The words of accounts and sign-in, served by the models and the errors (the frontend writes none):
a sentence for every refusal code of the chapter, and a label for every scope, role, sign-in method,
audit kind, session state and user state.

A later lane appends the sentence of a code only it raises. Every sentence says what happened and
what the person can do, without a name of a table, a header or a library; none says whether an
account exists (``login_failed`` is one sentence for every cause).
"""

from __future__ import annotations

from typing import Final

from src.domain.access import ELEVATION, PASSWORD_MAX_LENGTH, PIN_LENGTH, PIN_LOCK, PIN_WRONG_LIMIT


ACCOUNT_REFUSALS: Final[dict[str, str]] = {
    'not_signed_in': 'Sign in to continue.',
    'setup_required': (
        'This server has no owner account yet. Run `./openprocessor user setup-link` on the server to '
        'make the link that sets it up.'
    ),
    'session_expired': 'Your session has ended. Sign in again.',
    'login_failed': 'The email or password is not right, or that way of signing in is not open to this account.',
    'two_credentials': 'The request carried both a signed-in session and a key. Send only one of them.',
    'scope_missing': 'This key is not allowed to do that.',
    'admin_required': 'Only an administrator can do that.',
    'reauth_required': 'Confirm your password or passkey to do that.',
    'csrf_origin_mismatch': (
        'The request came from a page this server does not know. Open the server at its own '
        'address and try again.'
    ),
    'too_many_attempts': 'Too many attempts. Wait a little and try again.',
    'rate_limiter_unavailable': 'Sign-in is paused while the server restores a service it needs. Try again shortly.',
    'password_too_short': 'That password is too short. Choose a longer one.',
    'password_too_long': f'A password can have at most {PASSWORD_MAX_LENGTH} characters.',
    'password_common': (  # nosec B105
        'That password is on the list of the most common ones. Choose a longer, less usual phrase.'
    ),
    'setup_link_invalid': 'This link has expired or was already used. Ask an administrator for a new one.',
    'email_taken': 'Another account already uses that email address.',
    'email_required': (
        'Enter your email address. A new setup link is made for it if you ever lose your password or passkey.'
    ),
    'owner_protected': 'The server owner cannot be changed this way.',
    'last_sign_in_method': 'That is the only way this account can sign in. Add another one first.',
    'passkey_unavailable': 'Passkeys need this server to be opened over HTTPS at its set address, or on localhost.',
    'passkey_failed': 'The passkey was not accepted. Try again, or use another way to sign in.',
    'oidc_not_configured': 'Single sign-on is not set up on this server.',
    'server_settings_unreadable': (
        'The sign-in settings cannot be read, so this cannot be done now. An administrator can repair them in '
        'Settings, or run `./openprocessor user password-sign-in on` on the server.'
    ),
    'oidc_failed': 'Single sign-on did not complete. Try again, or use another way to sign in.',
    'oidc_account_not_linked': (
        'This single sign-on account is not linked to an account here. Ask an administrator to '
        'add you.'
    ),
    'pin_not_set': 'Set a PIN for the locked folder first.',
    'pin_wrong': 'That PIN is not right.',
    'locked_folder_locked': 'The locked folder is shut. Enter your PIN to open it.',
    'quota_exceeded': 'That would pass your storage limit. Remove some photos or ask an administrator for more space.',
    'user_not_active': 'This account is not active.',
    'passkey_required': 'This account must sign in with a passkey. Use the passkey button.',
    'https_required': 'Sign in over HTTPS. Open this server at its https address and try again.',
    'sign_in_busy': 'The server is busy checking other sign-ins. Try again in a moment.',
    'photo_locked': 'A photo in the locked folder cannot be changed. Move it out of the folder first.',
    'user_not_found': 'There is no such person.',
    'delete_grace_over': 'The time to cancel this deletion is over. The deletion goes on.',
    'model_share_other_owner': 'A model can be shared only with libraries and workspaces you own.',
}

LOGIN_ERROR_CODES: Final[tuple[str, ...]] = (
    'oidc_failed',
    'oidc_account_not_linked',
    'oidc_not_configured',
    'passkey_required',
    'user_not_active',
    'too_many_attempts',
)
"""The codes a provider round trip can send back to ``/login?error=<code>``."""

LOGIN_MESSAGES: Final[dict[str, str]] = {c: ACCOUNT_REFUSALS[c] for c in LOGIN_ERROR_CODES}
"""The sentence of each of those codes, served in ``AuthStatus.messages``."""

PASSWORD_HINT: Final[str] = (  # nosec B105
    'A phrase of several words is easy to remember and hard to guess.'
)

API_KEY_SHOWN_ONCE: Final[str] = (
    'Copy this key now. It is shown once and cannot be shown again; if you lose it, make a new one.'
)

SETUP_LINK_SHOWN_ONCE: Final[str] = (
    'Copy this link now and give it to the person. It is shown once and works for one set-up only.'
)

PIN_WORDS: Final[dict[str, str]] = {
    'format': f'A PIN is {PIN_LENGTH} digits.',
    'locked': (
        f'After {PIN_WRONG_LIMIT} wrong PINs the folder cannot be opened for '
        f'{int(PIN_LOCK.total_seconds() // 60)} minutes.'
    ),
    'open_for': f'The folder stays open for {int(ELEVATION.total_seconds() // 60)} minutes of use.',
    'sign_in_again': (
        'Too many wrong PINs. Sign in again to confirm it is you, then try your PIN.'
    ),
}

SCOPE_LABELS: Final[dict[str, tuple[str, str]]] = {
    'library.read': ('Read libraries', 'List and open photos, albums, people and places.'),
    'library.write': ('Change libraries', 'Edit, organize and delete photos and albums.'),
    'upload': ('Upload', 'Add photos.'),
    'curation.read': ('Read workspaces', 'See labeling workspaces, items and models.'),
    'curation.write': ('Change workspaces', 'Label, review, train and promote.'),
    'inference': ('Use the models', 'Detect, embed and read text on single images.'),
    'admin': ('Administer', 'Manage people, models and the server.'),
    'events.publish': ('Publish events', 'A server service reporting what it found.'),
}
"""Scope to (label, one line of help)."""

ROLE_LABELS: Final[dict[str, str]] = {'admin': 'Administrator', 'user': 'Member'}

USER_STATE_LABELS: Final[dict[str, str]] = {
    'pending': 'Waiting to set up',
    'active': 'Active',
    'disabled': 'Disabled',
    'deleting': 'Being deleted',
    'deleted': 'Deleted',
}

SIGN_IN_METHOD_LABELS: Final[dict[str, str]] = {
    'password': 'Email and password',  # nosec B105
    'passkey': 'Passkey',
    'oidc': 'Single sign-on',
}

SIGN_IN_BUTTON_LABELS: Final[dict[str, str]] = {
    'password': 'Sign in',  # nosec B105
    'passkey': 'Sign in with a passkey',
    'oidc': 'Sign in with single sign-on',
}
"""The button of each way in on the sign-in page: the act, not the name of the method."""

ACCOUNT_HELP: Final = 'No account yet? Ask the person who runs this server to invite you.'
"""One line under the sign-in buttons for a person who has no account."""

AUTH_METHOD_LABELS: Final[dict[str, str]] = {
    **SIGN_IN_METHOD_LABELS,
    'password': 'Password',  # nosec B105
    'setup': 'Setup link',
}

SESSION_KIND_LABELS: Final[dict[str, str]] = {
    'session': 'Signed in on this device',
    'key': 'Signed in with a key',
}
"""What ``GET /auth/session`` says the caller signed in with."""

PASSKEY_WORDS: Final[dict[str, str]] = {
    'synced': 'Synced across your devices',
    'sync_help': (
        'A passkey that is synced is kept by your phone or browser account, so it also works on your '
        'other devices. A passkey kept on one device works only there: add a second one in case you lose it.'
    ),
    'default_name': 'Passkey added {date}',
    'account_fallback': 'OpenProcessor account',
}
"""Passkeys: the label of a synced passkey, the help on synced passkeys (served on the list), the name given to a new one (the person
renames it; ``{date}`` is the day it was made) and what a passkey prompt calls an account that has neither an
email nor a name yet."""

SESSION_STATE_LABELS: Final[dict[str, str]] = {
    'current': 'This device',
    'active': 'Signed in',
    'expired': 'Expired',
    'revoked': 'Signed out',
}


KEY_STATE_LABELS: Final[dict[str, str]] = {
    'active': 'In use',
    'expired': 'Expired',
    'revoked': 'Revoked',
}

AUDIT_OUTCOME_LABELS: Final[dict[str, str]] = {
    'ok': 'Done',
    'refused': 'Refused',
    'failed': 'Failed',
}

AUDIT_KIND_LABELS: Final[dict[str, str]] = {
    'sign_in': 'Signed in',
    'sign_in_failed': 'Sign-in failed',
    'sign_out': 'Signed out',
    'session_revoked': 'Session ended',
    'reauth': 'Confirmed identity',
    'setup_link_issued': 'Setup link made',
    'setup_completed': 'Setup completed',
    'password_changed': 'Password changed',  # nosec B105
    'passkey_added': 'Passkey added',
    'passkey_removed': 'Passkey removed',
    'api_key_created': 'Key created',
    'api_key_revoked': 'Key revoked',
    'pin_set': 'Locked folder PIN set',
    'pin_failed': 'Wrong locked folder PIN',
    'locked_unlocked': 'Locked folder opened',
    'locked_moved_in': 'Photos moved into the locked folder',
    'locked_moved_out': 'Photos moved out of the locked folder',
    'user_created': 'Person added',
    'user_changed': 'Person changed',
    'user_disabled': 'Person disabled',
    'user_enabled': 'Person enabled',
    'user_delete_scheduled': 'Deletion scheduled',
    'user_delete_cancelled': 'Deletion canceled',
    'user_deleted': 'Person deleted',
    'source_roots_changed': 'Source folders changed',
    'oidc_claims_applied': 'Role or space set by the provider',
    'owner_setup': 'Owner account set up',
    'rate_limited': 'Too many attempts',
    'device_connected': 'Phone connected',
    'device_pairing_approved': 'Phone approved',
    'device_pairing_denied': 'Phone turned away',
    'device_forgotten': 'Phone forgotten',
    'share_granted': 'Album shared',
    'share_grant_changed': 'Share changed',
    'share_revoked': 'Share ended',
    'share_left': 'Left a shared album',
    'share_link_created': 'Link made',
    'share_link_changed': 'Link changed',
    'share_link_revoked': 'Link stopped',
    'share_link_opened': 'Link opened',
    'share_link_password_failed': 'Wrong link password',
    'partner_added': 'Library shared with a partner',
    'partner_revoked': 'Partner share ended',
    'person_link_accepted': 'Person link accepted',
    'person_link_removed': 'Person link removed',
    'server_settings_changed': 'Server settings changed',
}

DEVICE_UNKNOWN: Final[str] = 'Unknown browser'
DEVICE_FORMAT: Final[str] = '{browser} on {system}'
"""The served label of a session's browser: "Firefox on Linux"; the browser alone when the system is unknown."""

AUDIT_BY: Final[str] = '{what} by {who}.'
AUDIT_ABOUT: Final[str] = '{what}: {who}.'
AUDIT_ABOUT_BY: Final[str] = '{what}: {who}, by {actor}.'
AUDIT_PLAIN: Final[str] = '{what}.'
"""How the log's one-line summary reads: what happened, about whom (an administrator's view only), by whom."""

SESSION_NOT_FOUND: Final[str] = 'That session has already ended, or it is not yours.'

PERSON_NOT_FOUND: Final[str] = 'There is no such person.'

DELETE_BLOCKED: Final[str] = (
    'Deleting this person is waiting on {libraries}. A job still running, or a model one of their libraries '
    'shares with a library that is not theirs, holds it up; the server tries again every hour. If it stays, '
    'the server log names the reason (user_delete_blocked).'
)
"""Served on an admin's view of a person whose grace has ended while libraries are still there
(``{libraries}`` is their names, comma separated)."""

KEY_REQUEST_WORDS: Final[dict[str, str]] = {
    'scope_not_allowed': 'Your account cannot give a key one of those permissions. Choose from the list shown.',
    'expiry_invalid': 'The expiry is not a date and time with a time zone.',
    'expiry_past': 'The expiry must be in the future.',
    'too_many_keys': 'You already hold the most keys allowed. Revoke one you no longer use first.',
    'library_not_found': 'You do not own that library, so a key cannot be limited to it.',
    'key_not_found': 'That key does not exist or has already been revoked.',
    'cursor_invalid': 'That page marker is not one this list gave out.',
}
"""The sentence of each way a request about keys is refused (``src.services.accounts.api_keys``)."""


LOCKED_MOVE_NONE: Final[dict[bool, str]] = {
    True: 'No photo moved: they are already in the locked folder, or in the trash.',
    False: 'No photo moved: none of them is in the locked folder.',
}
"""The answer of a move that changed nothing, by direction (``True``: into the folder)."""


def locked_move_sentence(count: int, *, into: bool, dry_run: bool) -> str:
    """What a move into or out of the locked folder did (or, on a dry run, would do), in words."""
    if count == 0:
        return LOCKED_MOVE_NONE[into]
    photos = f'{count:,} photo' if count == 1 else f'{count:,} photos'
    where = 'to the locked folder' if into else 'out of the locked folder'
    return f'{photos} would move {where}.' if dry_run else f'{photos} moved {where}.'
