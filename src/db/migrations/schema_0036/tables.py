"""The eight tables of revision 0036: people, sessions, keys, passkeys, flows, membership, source roots, audit.

Written in the form of ``schema_0010.ddl`` so every constraint gets the naming convention's name. The closed
lists are the ones frozen in ``access.py`` and ``values.py`` (``src.domain.access`` and ``src.db.models.accounts``
as v0.7.0 had them). A
table is listed after the tables it references. Row security is ``security.py``'s.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import IDENTITY, Table, ck, closed_set, pk, uq
from src.db.migrations.schema_0036 import access
from src.db.migrations.schema_0036.values import (
    API_KEY_KINDS,
    FLOW_KINDS,
    MEMBER_ROLES,
    RETURN_TO_NOT,
    RETURN_TO_PATTERN,
    SOURCE_ROOT_PATTERN,
)


_ID = 'id uuid NOT NULL DEFAULT uuidv7()'
_USER = 'user_key bigint NOT NULL -> users(user_key) CASCADE'
_SCOPE_LIST = ', '.join(f"'{s}'" for s in access.SCOPES)

USERS = Table(
    'users',
    (
        f'user_key bigint {IDENTITY}',
        _ID,
        'email text NULL',
        "display_name text NOT NULL DEFAULT ''",
        'role text NOT NULL',
        'is_owner boolean NOT NULL DEFAULT false',
        'state text NOT NULL',
        'password_hash text NULL',
        'password_changed_at timestamptz NULL',
        'pin_hash text NULL',
        'oidc_issuer text NULL',
        'oidc_subject text NULL',
        'quota_bytes bigint NULL',
        'require_passkey boolean NOT NULL DEFAULT false',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'updated_at timestamptz NOT NULL DEFAULT now()',
        'last_sign_in_at timestamptz NULL',
        'disabled_at timestamptz NULL',
        'delete_after timestamptz NULL',
        'deleted_at timestamptz NULL',
        'created_by_user_key bigint NULL -> users(user_key)',
    ),
    (
        pk('user_key'),
        uq('uq_users_id', 'id'),
        ck('role', closed_set('role', access.ROLES)),
        ck('state', closed_set('state', access.USER_STATES)),
        ck('quota', 'quota_bytes >= 0'),
        ck('owner_admin', "NOT is_owner OR (role = 'admin' AND state IN ('pending', 'active'))"),
        ck('oidc_pair', '(oidc_issuer IS NULL) = (oidc_subject IS NULL)'),
        ck(
            'deleted_clean',
            "state <> 'deleted' OR (email IS NULL AND password_hash IS NULL "
            'AND pin_hash IS NULL AND oidc_subject IS NULL)',
        ),
    ),
)

USER_SESSIONS = Table(
    'user_sessions',
    (
        f'session_key bigint {IDENTITY}',
        _ID,
        _USER,
        'token_sha256 bytea NOT NULL',
        'auth_method text NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'last_seen_at timestamptz NOT NULL DEFAULT now()',
        'idle_expires_at timestamptz NOT NULL',
        'expires_at timestamptz NOT NULL',
        'reauth_at timestamptz NULL',
        'elevated_at timestamptz NULL',
        'elevated_until timestamptz NULL',
        'revoked_at timestamptz NULL',
        'revoked_reason text NULL',
        'ip inet NULL',
        "user_agent text NOT NULL DEFAULT ''",
        'oidc_issuer text NULL',
    ),
    (
        pk('session_key'),
        uq('uq_user_sessions_id', 'id'),
        uq('uq_user_sessions_token_sha256', 'token_sha256'),
        ck('auth_method', closed_set('auth_method', access.AUTH_METHODS)),
        ck('token_len', 'length(token_sha256) = 32'),
        ck('user_agent_len', 'octet_length(user_agent) <= 512'),
        ck('revoked_reason', closed_set('revoked_reason', access.SESSION_REVOKED_REASONS)),
    ),
)

API_KEYS = Table(
    'api_keys',
    (
        f'key_key bigint {IDENTITY}',
        _ID,
        'kind text NOT NULL',
        'user_key bigint NULL -> users(user_key) CASCADE',
        'service_name text NULL',
        'job_id uuid NULL',
        'project_id uuid NULL -> projects(id) CASCADE',
        'name text NOT NULL',
        'prefix text NOT NULL',
        'secret_sha256 bytea NOT NULL',
        'scopes text[] NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'last_used_at timestamptz NULL',
        'expires_at timestamptz NULL',
        'revoked_at timestamptz NULL',
    ),
    (
        pk('key_key'),
        uq('uq_api_keys_id', 'id'),
        uq('uq_api_keys_secret_sha256', 'secret_sha256'),
        ck('kind', closed_set('kind', API_KEY_KINDS)),
        ck('service_no_user', "(kind = 'service') = (user_key IS NULL)"),
        ck('service_name', "(kind = 'service') = (service_name IS NOT NULL)"),
        ck('job_id', "(kind = 'job') = (job_id IS NOT NULL)"),
        ck('job_expires', "kind <> 'job' OR expires_at IS NOT NULL"),
        ck('prefix_len', 'length(prefix) = 8'),
        ck('scopes', f'scopes <@ ARRAY[{_SCOPE_LIST}]::text[] AND cardinality(scopes) >= 1'),
        ck('secret_len', 'length(secret_sha256) = 32'),
    ),
)

PASSKEYS = Table(
    'passkeys',
    (
        f'passkey_key bigint {IDENTITY}',
        _ID,
        _USER,
        'credential_id bytea NOT NULL',
        'public_key bytea NOT NULL',
        'sign_count bigint NOT NULL',
        "transports text[] NOT NULL DEFAULT '{}'",
        'aaguid uuid NULL',
        'backup_eligible boolean NOT NULL',
        'backed_up boolean NOT NULL',
        'name text NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'last_used_at timestamptz NULL',
    ),
    (
        pk('passkey_key'),
        uq('uq_passkeys_id', 'id'),
        uq('uq_passkeys_credential_id', 'credential_id'),
        ck('sign_count', 'sign_count >= 0'),
        ck('name_len', 'octet_length(name) BETWEEN 1 AND 100'),
    ),
)

AUTH_FLOWS = Table(
    'auth_flows',
    (
        f'flow_key bigint {IDENTITY}',
        _ID,
        'kind text NOT NULL',
        'token_sha256 bytea NULL',
        'user_key bigint NULL -> users(user_key) CASCADE',
        'session_key bigint NULL -> user_sessions(session_key) CASCADE',
        'challenge bytea NULL',
        'nonce text NULL',
        'code_verifier text NULL',
        'browser_sha256 bytea NULL',
        'return_to text NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'expires_at timestamptz NOT NULL',
        'used_at timestamptz NULL',
    ),
    (
        pk('flow_key'),
        uq('uq_auth_flows_id', 'id'),
        uq('uq_auth_flows_token_sha256', 'token_sha256'),
        ck('kind', closed_set('kind', FLOW_KINDS)),
        ck('setup_link', "kind <> 'setup' OR (token_sha256 IS NOT NULL AND user_key IS NOT NULL)"),
        ck(
            'oidc_bound',
            "kind NOT LIKE 'oidc%' OR (token_sha256 IS NOT NULL AND browser_sha256 IS NOT NULL)",
        ),
        ck(
            'return_to',
            f"return_to IS NULL OR (return_to ~ '{RETURN_TO_PATTERN}' AND return_to !~ '{RETURN_TO_NOT}')",
        ),
    ),
)

PROJECT_MEMBERS = Table(
    'project_members',
    (
        'project_id uuid NOT NULL -> projects(id) CASCADE',
        'user_key bigint NOT NULL -> users(user_key)',
        'role text NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (pk('project_id', 'user_key'), ck('role', closed_set('role', MEMBER_ROLES))),
)

USER_SOURCE_ROOTS = Table(
    'user_source_roots',
    (
        _USER,
        'root_name text NOT NULL',
        'granted_by_user_key bigint NULL -> users(user_key)',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (pk('user_key', 'root_name'), ck('root_name', f"root_name ~ '{SOURCE_ROOT_PATTERN}'")),
)

AUDIT_EVENTS = Table(
    'audit_events',
    (
        f'event_key bigint {IDENTITY}',
        _ID,
        'at timestamptz NOT NULL DEFAULT now()',
        'kind text NOT NULL',
        'outcome text NOT NULL',
        'actor_user_key bigint NULL -> users(user_key)',
        'subject_user_key bigint NULL -> users(user_key)',
        'session_id uuid NULL',
        'api_key_id uuid NULL',
        'project_id uuid NULL',
        'ip inet NULL',
        "user_agent text NOT NULL DEFAULT ''",
        "detail jsonb NOT NULL DEFAULT '{}'",
    ),
    (
        pk('event_key'),
        uq('uq_audit_events_id', 'id'),
        ck('kind', closed_set('kind', access.AUDIT_KINDS)),
        ck('outcome', closed_set('outcome', access.AUDIT_OUTCOMES)),
        ck('detail_len', 'octet_length(detail::text) <= 2048'),
        ck('user_agent_len', 'octet_length(user_agent) <= 512'),
    ),
)

TABLES = (
    USERS,
    USER_SESSIONS,
    API_KEYS,
    PASSKEYS,
    AUTH_FLOWS,
    PROJECT_MEMBERS,
    USER_SOURCE_ROOTS,
    AUDIT_EVENTS,
)
USER_POLICY_TABLES = (
    'users',
    'user_sessions',
    'api_keys',
    'passkeys',
    'auth_flows',
    'user_source_roots',
)
"""The tables whose row is one person's (``user_key``): the policy of ``security.py`` for them."""
