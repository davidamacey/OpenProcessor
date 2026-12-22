"""The closed lists and constants of accounts and access: scopes, roles, route classes, audit kinds,
the lifetimes and the rate-limit strings.

One copy: the wire models (``src/schemas/curation/accounts.py``), the access table
(``src/routers/_access.py``), the database checks of ``0036_accounts`` and the words
(``account_words``) all read these names. A list changes here and in the migration's check
together; the tests of ``tests/domain/test_access_catalogue.py`` compare them.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Final, Literal, get_args


# --- scopes and roles ---------------------------------------------------------------------

Scope = Literal[
    'library.read',
    'library.write',
    'upload',
    'curation.read',
    'curation.write',
    'inference',
    'admin',
    'events.publish',
]
SCOPES: Final[tuple[str, ...]] = get_args(Scope)
"""The one scope list (the migration's check on ``api_keys.scopes`` reads it)."""

ADMIN_SCOPE: Final = 'admin'
SERVICE_SCOPE: Final = 'events.publish'
PERSON_KEY_SCOPES: Final[tuple[str, ...]] = tuple(s for s in SCOPES if s != SERVICE_SCOPE)
"""What a person's key may hold: every scope but the services' own."""

Role = Literal['admin', 'user']
ROLES: Final[tuple[str, ...]] = get_args(Role)

UserState = Literal['pending', 'active', 'disabled', 'deleting', 'deleted']
USER_STATES: Final[tuple[str, ...]] = get_args(UserState)

# --- sign-in and sessions -----------------------------------------------------------------

AuthMethod = Literal['password', 'passkey', 'oidc', 'setup']
AUTH_METHODS: Final[tuple[str, ...]] = get_args(AuthMethod)
"""How a session was made (``user_sessions.auth_method``); ``setup`` is a setup link."""

SignInMethod = Literal['password', 'passkey', 'oidc']
SIGN_IN_METHODS: Final[tuple[str, ...]] = get_args(SignInMethod)
"""The ways a person can sign in; a person always keeps at least one."""

SessionState = Literal['current', 'active', 'expired', 'revoked']
SESSION_STATES: Final[tuple[str, ...]] = get_args(SessionState)

SessionRevokedReason = Literal[
    'sign_out', 'revoked', 'password_changed', 'user_disabled', 'user_deleted', 'restore', 'expired'
]
SESSION_REVOKED_REASONS: Final[tuple[str, ...]] = get_args(SessionRevokedReason)

# --- audit ---------------------------------------------------------------------------------

_AccountAuditKind = Literal[
    'sign_in',
    'sign_in_failed',
    'sign_out',
    'session_revoked',
    'reauth',
    'setup_link_issued',
    'setup_completed',
    'password_changed',
    'passkey_added',
    'passkey_removed',
    'api_key_created',
    'api_key_revoked',
    'pin_set',
    'pin_failed',
    'locked_unlocked',
    'locked_moved_in',
    'locked_moved_out',
    'user_created',
    'user_changed',
    'user_disabled',
    'user_enabled',
    'user_delete_scheduled',
    'user_delete_cancelled',
    'user_deleted',
    'source_roots_changed',
    'oidc_claims_applied',
    'owner_setup',
    'rate_limited',
    'device_connected',
    'device_forgotten',
]
SharingAuditKind = Literal[
    'share_granted',
    'share_grant_changed',
    'share_revoked',
    'share_left',
    'share_link_created',
    'share_link_changed',
    'share_link_revoked',
    'share_link_opened',
    'share_link_password_failed',
    'partner_added',
    'partner_revoked',
    'person_link_accepted',
    'person_link_removed',
]
SHARING_AUDIT_KINDS: Final[tuple[str, ...]] = get_args(SharingAuditKind)
"""Chapter 15's kinds, after the account kinds in ``AUDIT_KINDS``; ``0038_sharing`` widens the check of the table by them."""
PairingAuditKind = Literal['device_pairing_approved', 'device_pairing_denied']
PAIRING_AUDIT_KINDS: Final[tuple[str, ...]] = get_args(PairingAuditKind)
"""A phone approved or turned away on the signed-in computer; ``0064_phone_pairing`` widens the check by them."""
ServerSettingsAuditKind = Literal['server_settings_changed']
"""An administrator saved a section of the server settings; ``0103_server_settings_key`` widens the check by it."""
AuditKind = Literal[_AccountAuditKind, SharingAuditKind, PairingAuditKind, ServerSettingsAuditKind]
AUDIT_KINDS: Final[tuple[str, ...]] = get_args(AuditKind)
"""The closed list (``audit_events.kind``'s check). ``detail`` holds codes, counts and public ids,
never a token, secret, PIN, password, email or name."""

AuditOutcome = Literal['ok', 'refused', 'failed']
AUDIT_OUTCOMES: Final[tuple[str, ...]] = get_args(AuditOutcome)

# --- route classes -------------------------------------------------------------------------

RouteClass = Literal[
    'public', 'session', 'member', 'user', 'inference', 'admin', 'internal', 'link', 'shared'
]
ROUTE_CLASSES: Final[tuple[str, ...]] = get_args(RouteClass)
"""Every route of the app is in exactly one (``ROUTE_ACCESS`` in ``src/routers/_access.py``). ``link`` is a
link visitor's route (the cookie of the path's link, nothing else); ``shared`` is a signed-in person's route
to an album or a library shared with them (a cookie session, or a key with the library scopes)."""

PROBE_ROUTES: Final[tuple[str, ...]] = ('/live', '/ready', '/metrics')
"""Public, no credential: the compose healthcheck, ``scripts/lib/api_ready.sh`` and Prometheus call
them (the front refuses ``/metrics`` on its public port)."""

ADMIN_CHECK_ROUTE: Final = '/curation/auth/admin_check'
"""Class ``admin``: 204 for an admin session, else 401 or 403; the target of nginx's ``auth_request``
for the gateway sub-paths."""

KEY_SELF_END_ROUTE: Final = ('DELETE', '/curation/auth/device/key')
"""A person's key ends itself (a phone's sign-out). It names no other key, so holding it is the whole
authority: no scope is asked, and it is the one change a key may make under ``/curation/auth/``."""

MAINTENANCE_ROUTE: Final = ('GET', '/curation/maintenance')
"""Chapter 11's maintenance state. Public, and answered with no lookup of the cookie or key a browser
sends: while a restore swaps the database the sessions table is the one being replaced, and the screen
that explains the wait must still load."""

PUBLIC_ROUTES: Final[tuple[tuple[str, str], ...]] = (
    ('GET', '/'),
    *(('GET', path) for path in PROBE_ROUTES),
    MAINTENANCE_ROUTE,
    ('GET', '/curation/auth/status'),
    # what is running and under which terms; the sign-in page offers the source (AGPL-3.0 section 13)
    ('GET', '/curation/about'),
    ('GET', '/curation/about/license'),
    ('GET', '/curation/about/notices'),
    ('POST', '/curation/auth/login'),
    ('GET', '/curation/auth/setup/{token}'),
    ('POST', '/curation/auth/setup/{token}/password'),
    ('POST', '/curation/auth/setup/{token}/passkey/options'),
    ('POST', '/curation/auth/setup/{token}/passkey/verify'),
    ('POST', '/curation/auth/passkey/sign_in/options'),
    ('POST', '/curation/auth/passkey/sign_in/verify'),
    ('GET', '/curation/auth/oidc/start'),
    ('GET', '/curation/auth/oidc/callback'),
    # the unsubscribe of an email (chapter 15, lane L-EM): the token in the address is the credential
    ('GET', '/curation/notifications/unsubscribe/{token}'),
    ('POST', '/curation/notifications/unsubscribe/{token}'),
    # a link visitor has no account: the key, the address and the password travel in the body (chapter 15, lane L-SL)
    ('POST', '/curation/s/open'),
    ('POST', '/curation/s/{link_id}/password'),
    # the phone trades its one-time connect code and PKCE verifier for its own key (chapter 16, lane L-DC)
    ('POST', '/curation/auth/device/token'),
    # the phone reads, claims and polls a pairing the signed-in computer made and approves (lane c-pwsignin)
    ('POST', '/curation/auth/device/pairing/preview'),
    ('POST', '/curation/auth/device/pairing/claim'),
    ('POST', '/curation/auth/device/pairing/token'),
)
"""The public routes (method, path): the walk test and the docs read this one list."""

CREDENTIAL_FREE_ROUTES: Final[frozenset[tuple[str, str]]] = frozenset(
    {MAINTENANCE_ROUTE, *(('GET', path) for path in PROBE_ROUTES)}
)
"""Public routes whose answer is the same with or without a credential: ``authenticate`` looks at none, so
checking a key or a session never reads the database for them. A probe must answer while the database is down
(``/ready`` names it), also to a caller that sends a key."""

CLASS_SCOPES: Final[dict[str, tuple[str, ...]]] = {
    'public': (),
    'session': (),
    'member': ('library.read', 'library.write', 'curation.read', 'curation.write', 'upload'),
    'user': ('curation.read', 'curation.write'),
    'inference': ('inference',),
    'admin': ('admin',),
    'internal': ('upload',),
    'link': (),
    'shared': ('library.read', 'library.write'),
}
"""The scopes a key needs, per class: a member route needs the one of its kind (library reads
``library.read``, library writes ``library.write``, workspaces ``curation.*``, the front's upload
``upload``); a cookie session has every scope its role allows. A ``link`` route takes no key at all, and a
``shared`` route takes a key with the library scope of its method."""

# --- credentials and lifetimes -------------------------------------------------------------

SESSION_COOKIE: Final = '__Host-op_session'
"""``Secure; HttpOnly; SameSite=Lax; Path=/``, no ``Domain`` (the ``__Host-`` prefix needs that)."""

API_KEY_PREFIX: Final = 'op_'
"""A key is ``op_<prefix>_<secret>``; the prefix is ``API_KEY_PREFIX_LENGTH`` characters long."""
API_KEY_PREFIX_LENGTH: Final = 8

SESSION_IDLE: Final = timedelta(days=14)
SESSION_ABSOLUTE: Final = timedelta(days=90)
LAST_SEEN_WRITE_EVERY: Final = timedelta(minutes=5)
"""``last_seen_at``, ``idle_expires_at`` and a key's ``last_used_at`` are written at most this often."""
STEP_UP_WINDOW: Final = timedelta(minutes=10)
ELEVATION: Final = timedelta(minutes=15)
ELEVATION_MAX: Final = timedelta(minutes=60)
SETUP_LINK_TTL: Final = timedelta(hours=72)
FLOW_TTL: Final = timedelta(minutes=5)
JOB_KEY_MAX_TTL: Final = timedelta(hours=24)
AUDIT_RETENTION: Final = timedelta(days=400)
DELETE_GRACE: Final = timedelta(days=7)

PASSWORD_MIN_LENGTH_DEFAULT: Final = 8
PASSWORD_MIN_LENGTH_FLOOR: Final = 8
PASSWORD_MIN_LENGTH_CEILING: Final = 64
"""The shortest password (a server setting) may be set from the floor to the ceiling and defaults to 8: the floor of
NIST SP 800-63B-4 section 3.1.1.2 for a password that is not the only factor, and the usual one for
a home appliance. A public install raises it to 15."""
PASSWORD_MAX_LENGTH: Final = 256
"""Characters, after NFKC normalisation (NIST SP 800-63B-4 section 3.1.1.2)."""
PIN_LENGTH: Final = 6
PIN_WRONG_LIMIT: Final = 5
PIN_LOCK: Final = timedelta(minutes=15)

HASH_CONCURRENCY: Final = 2
"""Password hashes in flight per process (the default Argon2 profile holds 64 MiB each)."""
HASH_WAIT_SECONDS: Final = 2.0
"""A hash that waits longer for a slot answers 503 ``sign_in_busy``."""

MAX_PAGE: Final = 200
"""The largest ``limit`` of an account or admin list."""

# --- rate limits ---------------------------------------------------------------------------
# ``limits`` rate-limit strings (https://limits.readthedocs.io/en/stable/quickstart.html#rate-limit-string-notation),
# counted on the Valkey of ``src/config/queue.py`` under the key prefix ``RATE_LIMIT_KEY_PREFIX``.

RATE_LIMIT_KEY_PREFIX: Final = 'op:rl:'
SIGN_IN_PER_ACCOUNT: Final = '5/minute;20/hour'
SIGN_IN_FAILED_PER_ADDRESS: Final = '30/minute'
"""Failed sign-ins from one address; a correct sign-in is not counted (OWASP Authentication Cheat Sheet: the
counter is about failures, and the account's own counter is the lockout)."""
SIGN_IN_REQUESTS_PER_ADDRESS: Final = '300/minute'
"""Every sign-in request from one address, correct or not: a flood cap far above any household or office,
not a lockout (Credential Stuffing Prevention Cheat Sheet: an address block is never the main defence)."""
SETUP_LINK_PER_ADDRESS: Final = '10/minute'
"""Unknown, expired or used setup tokens from one address; a valid read is not counted, so a household
behind one address can redeem its links (OWASP Authentication Cheat Sheet: throttle failed guesses)."""
PASSKEY_VERIFY_PER_ADDRESS: Final = '30/minute'
STEP_UP_PER_PERSON: Final = '5/minute'
PIN_PER_PERSON: Final = '5/15 minutes'
PIN_CUMULATIVE_PER_PERSON: Final = '15/year'
"""Wrong PINs since the last right one or the last step-up (cleared by either); at 15 the PIN refuses until the
person confirms their sign-in again (NIST SP 800-63B-4 section 3.2.2)."""
FAILED_KEY_PER_ADDRESS: Final = '60/minute'
FLOW_CREATE_PER_ADDRESS: Final = '60/minute'
"""The three passkey routes that start a flow and the OIDC ``start`` and ``callback``: a flow row
is made per call, so an anonymous caller cannot grow ``auth_flows`` without bound."""
PEOPLE_SEARCH_PER_PERSON: Final = '60/minute'
"""The people search of the share dialog (chapter 15), per signed-in person."""
SHARE_PER_ADDRESS: Final = '30/minute'
"""Opens of a link and password attempts, each counted per address (chapter 15)."""
SHARE_PASSWORD_WRONG_PER_ADDRESS: Final = '10/15 minutes'
"""Wrong passwords for one link from one address: the eleventh is locked out, even with the right password."""
SHARE_PASSWORD_WRONG_PER_LINK: Final = '100/hour'
"""Wrong passwords for one link from anyone: high enough that a stranger cannot lock a custom-address link for the
person it was made for, low enough to stop a spread-out guess."""
DEVICE_TOKEN_PER_ADDRESS: Final = '30/minute'
"""Calls of the device token route (chapter 16), each counted per address."""
DEVICE_CODE_WRONG_PER_CODE: Final = '10/15 minutes'
"""Wrong verifiers for one connect code: the eleventh is refused even with the right verifier."""

RATE_LIMITS: Final[dict[str, str]] = {
    'sign_in_account': SIGN_IN_PER_ACCOUNT,
    'sign_in_failed_address': SIGN_IN_FAILED_PER_ADDRESS,
    'sign_in_requests': SIGN_IN_REQUESTS_PER_ADDRESS,
    'setup_link_address': SETUP_LINK_PER_ADDRESS,
    'passkey_verify_address': PASSKEY_VERIFY_PER_ADDRESS,
    'step_up_person': STEP_UP_PER_PERSON,
    'pin_person': PIN_PER_PERSON,
    'pin_cumulative': PIN_CUMULATIVE_PER_PERSON,
    'failed_key_address': FAILED_KEY_PER_ADDRESS,
    'flow_create_address': FLOW_CREATE_PER_ADDRESS,
    'people_search_person': PEOPLE_SEARCH_PER_PERSON,
    'share_address': SHARE_PER_ADDRESS,
    'share_password_wrong': SHARE_PASSWORD_WRONG_PER_ADDRESS,
    'share_password_link': SHARE_PASSWORD_WRONG_PER_LINK,
    'device_token_address': DEVICE_TOKEN_PER_ADDRESS,
    'device_code_wrong': DEVICE_CODE_WRONG_PER_CODE,
}
