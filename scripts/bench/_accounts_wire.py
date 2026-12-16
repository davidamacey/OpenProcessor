"""The names of the chapter 13 accounts API the evaluation kit speaks

Every route, code, scope, audit kind and public operation is read from the interface note of the accounts
chapter; every request field of a body is read from the wire models of the accounts API. The
kit never trusts this file against the served contract: ``accounts_eval.py`` checks each route and each
field name against ``contracts/openapi/*.json`` before a row runs (exit 8, naming what differs), so a name
that moved is one loud precondition and never a silent wrong verdict.
"""

from __future__ import annotations

from typing import Final


API: Final = '/curation'
AUTH: Final = f'{API}/auth'
ACCOUNT: Final = f'{API}/account'
ADMIN: Final = f'{API}/admin'

LOGIN: Final = f'{AUTH}/login'
LOGOUT: Final = f'{AUTH}/logout'
SESSION: Final = f'{AUTH}/session'
REAUTH: Final = f'{AUTH}/reauth'
SETUP: Final = f'{AUTH}/setup/{{token}}'
SETUP_PASSWORD: Final = f'{AUTH}/setup/{{token}}/password'
STATUS: Final = f'{AUTH}/status'
OIDC_START: Final = f'{AUTH}/oidc/start'
OIDC_CALLBACK: Final = f'{AUTH}/oidc/callback'
ACCOUNT_SESSIONS: Final = f'{ACCOUNT}/sessions'
ACCOUNT_KEYS: Final = f'{ACCOUNT}/api_keys'
ADMIN_USERS: Final = f'{ADMIN}/users'
ADMIN_SETTINGS: Final = f'{ADMIN}/settings'
ADMIN_SOURCE_ROOTS: Final = f'{ADMIN}/source_roots'
USER_SOURCE_ROOTS: Final = f'{ADMIN_USERS}/{{user_id}}/source_roots'
PROJECTS: Final = f'{API}/projects'
PROJECT_STATS: Final = f'{API}/projects/{{project}}/stats'
UPLOAD: Final = f'{API}/projects/{{project}}/ingest/upload'  # the front's route (front_routes.json)
LIBRARY: Final = f'{API}/projects/{{project}}/library'
TIMELINE: Final = f'{LIBRARY}/timeline/photos'
TIMELINE_BUCKET: Final = {
    'bucket': 'undated'
}  # the route needs one bucket; the kit's public photos carry no date
EVENTS: Final = f'{API}/events'

# The operations a caller with no credential may reach. The probes are the app's own.
PUBLIC_OPS: Final = frozenset(
    {
        ('GET', '/'),
        ('GET', '/live'),
        ('GET', '/ready'),
        ('GET', '/health'),
        ('GET', '/metrics'),
        ('GET', STATUS),
        ('POST', LOGIN),
        ('GET', SETUP),
        ('POST', SETUP),
        ('POST', SETUP_PASSWORD),
        ('POST', f'{SETUP}/passkey/options'),
        ('POST', f'{SETUP}/passkey/verify'),
        ('POST', f'{AUTH}/passkey/sign_in/options'),
        ('POST', f'{AUTH}/passkey/sign_in/verify'),
        ('GET', OIDC_START),
        ('GET', OIDC_CALLBACK),
        ('GET', f'{API}/maintenance'),
        ('GET', f'{API}/notifications/unsubscribe/{{token}}'),
        ('POST', f'{API}/notifications/unsubscribe/{{token}}'),
        ('POST', f'{API}/s/open'),
        ('POST', f'{API}/s/{{link_id}}/password'),
        ('POST', f'{AUTH}/device/token'),
        ('POST', f'{AUTH}/device/pairing/preview'),
        ('POST', f'{AUTH}/device/pairing/claim'),
        ('POST', f'{AUTH}/device/pairing/token'),
        ('GET', f'{API}/about'),
        ('GET', f'{API}/about/license'),
        ('GET', f'{API}/about/notices'),
    }
)
LINK_PREFIX: Final = f'{API}/s/'
SHARE_NOT_FOUND: Final = 'share_not_found'
PROBES: Final = ('/live', '/ready', '/health')
METRICS: Final = '/metrics'
NOT_SERVED_HERE: Final = 'not_served_here'
NOT_PROXIED: Final = frozenset(
    {
        'v1', 'metrics', 'health', 'clusters', 'analyze', 'detect', 'embed', 'faces', 'search', 'ocr',
        'query', 'connection_pool_info', 'jobs', 'persons', 'internal', 'ingest', 'models',
    }
)  # fmt: skip
"""The first path segments the app origin does not proxy: ``frontend/nginx.conf`` answers each with a JSON 404
``not_served_here`` (the core inference API and ``/metrics`` belong to the API port). A test holds this set to the
regular expressions of that file."""


def not_proxied(path: str) -> bool:
    """Whether the app origin answers ``path`` with 404 ``not_served_here`` (a route of the API port only)."""
    return path.lstrip('/').split('/', 1)[0].split('?', 1)[0] in NOT_PROXIED


# Refusal codes the rows look for (the body is {"detail": {"error": <code>, ...}}).
ACCOUNT_PASSWORD: Final = f'{ACCOUNT}/password'
LIMITER_DOWN: Final = 'rate_limiter_unavailable'
NOT_A_MEMBER: Final = 'not_a_member'
PASSWORD_COMMON: Final = 'password_common'
PASSWORD_SHORT: Final = 'password_too_short'
QUOTA: Final = 'quota_exceeded'
SCOPE_MISSING: Final = 'scope_missing'
SESSION_EXPIRED: Final = 'session_expired'
LOGIN_FAILED: Final = 'login_failed'
TOO_MANY: Final = 'too_many_attempts'
USER_NOT_ACTIVE: Final = 'user_not_active'
ACCOUNT_USAGE: Final = f'{ACCOUNT}/usage'
ACCOUNT_PIN: Final = f'{ACCOUNT}/pin'
ACCOUNT_UNLOCK: Final = f'{ACCOUNT}/locked/unlock'
ACCOUNT_LOCK: Final = f'{ACCOUNT}/locked/lock'
LOCKED_PHOTOS: Final = f'{LIBRARY}/locked/photos'
NOT_SIGNED_IN: Final = 'not_signed_in'
PROJECT_NOT_FOUND: Final = 'project_not_found'
CSRF: Final = 'csrf_origin_mismatch'
LOCKED: Final = 'locked_folder_locked'

COOKIE: Final = '__Host-op_session'
PERSON_SCOPES: Final = (
    'library.read', 'library.write', 'upload', 'curation.read', 'curation.write', 'inference',
)  # fmt: skip


# Body fields by wire model (the preflight checks each against the served contract).
REQUEST_FIELDS: Final[dict[str, tuple[str, ...]]] = {
    'LoginRequest': ('email', 'password'),
    'SetupPasswordRequest': ('password',),
    'ReauthRequest': ('password',),
    'PasswordChange': ('current_password', 'new_password'),
    'ApiKeyCreate': ('name', 'scopes', 'project_id'),
    'AdminUserCreate': ('email', 'display_name', 'role', 'quota_bytes'),
    'AdminUserPatch': ('state', 'role', 'quota_bytes', 'require_passkey'),
    'PinSet': ('pin',),
    'PinUnlock': ('pin',),
    'SourceRootGrant': ('root_names',),
}

# The audit kinds a person's account can show, closed (the kit counts the rows of each).
AUDIT_KINDS: Final = (
    'sign_in', 'sign_in_failed', 'sign_out', 'session_revoked', 'reauth', 'setup_link_issued',
    'setup_completed', 'password_changed', 'passkey_added', 'passkey_removed', 'api_key_created',
    'api_key_revoked', 'pin_set', 'pin_failed', 'locked_unlocked', 'locked_moved_in',
    'locked_moved_out', 'user_created', 'user_changed', 'user_disabled', 'user_enabled',
    'user_delete_scheduled', 'user_delete_cancelled', 'user_deleted', 'source_roots_changed',
    'oidc_claims_applied', 'owner_setup', 'rate_limited',
)  # fmt: skip
