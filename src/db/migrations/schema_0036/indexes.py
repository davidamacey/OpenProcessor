"""The indexes of the new tables of revision 0036, each with the statement of chapter 13 INTERFACE section 4 that needs it.

Every table here is new, so each index is built in the revision's transaction (PostgreSQL 18 CREATE INDEX: only
an index on a table that already holds rows needs ``CONCURRENTLY``; the pattern of ``schema_0031/indexes.py``).
``UNIQUE_INDEXES`` are the partial unique indexes that enforce a rule of the tables; the unique keys are in
``tables.py``.
"""

from __future__ import annotations


UNIQUE_INDEXES: tuple[str, ...] = (
    # A11: a person by email, case-insensitive (the sign-in lookup)
    'CREATE UNIQUE INDEX uq_users_email ON users (lower(email)) WHERE email IS NOT NULL',
    # A11: a person by (issuer, subject): the identity is the pair, never the subject alone
    (
        'CREATE UNIQUE INDEX uq_users_oidc ON users (oidc_issuer, oidc_subject) '
        'WHERE oidc_issuer IS NOT NULL'
    ),
    # one install owner
    'CREATE UNIQUE INDEX uq_users_owner ON users (is_owner) WHERE is_owner',
    # one owner per project
    (
        'CREATE UNIQUE INDEX uq_project_members_owner ON project_members (project_id) '
        "WHERE role = 'owner'"
    ),
)

INDEXES: tuple[str, ...] = (
    # A4: the person's projects (the membership list, then projects by primary key)
    'CREATE INDEX ix_project_members_user ON project_members (user_key, project_id)',
    # A5: the person's live sessions, keyset by (last_seen_at desc, session_key desc)
    (
        'CREATE INDEX ix_user_sessions_user_seen ON user_sessions '
        '(user_key, last_seen_at DESC, session_key DESC) WHERE revoked_at IS NULL'
    ),
    # A6: the person's keys, keyset by (created_at desc, key_key desc)
    (
        'CREATE INDEX ix_api_keys_user_created ON api_keys (user_key, created_at DESC, key_key DESC) '
        "WHERE kind = 'person' AND revoked_at IS NULL"
    ),
    # A7: the live keys of a job
    (
        'CREATE INDEX ix_api_keys_job ON api_keys (job_id) '
        'WHERE job_id IS NOT NULL AND revoked_at IS NULL'
    ),
    # A7b: minting a service key revokes that service's earlier live keys by name
    (
        'CREATE INDEX ix_api_keys_service_live ON api_keys (service_name) '
        "WHERE kind = 'service' AND revoked_at IS NULL"
    ),
    # A14b: dead job keys to prune
    "CREATE INDEX ix_api_keys_job_expiry ON api_keys (expires_at) WHERE kind = 'job'",
    # A8: a person's passkeys (a passkey by credential id is the unique key)
    'CREATE INDEX ix_passkeys_user ON passkeys (user_key, created_at)',
    # A10: the admin list of people, keyset by (created_at desc, user_key desc)
    'CREATE INDEX ix_users_created ON users (created_at DESC, user_key DESC)',
    # A10 with ``state = :state``: the same list for one state, which is a few rows of many people
    'CREATE INDEX ix_users_state_created ON users (state, created_at DESC, user_key DESC)',
    # A12: the audit log, keyset by (at desc, event_key desc); by person; by kind
    'CREATE INDEX ix_audit_events_at ON audit_events (at DESC, event_key DESC)',
    (
        'CREATE INDEX ix_audit_events_subject ON audit_events '
        '(subject_user_key, at DESC, event_key DESC)'
    ),
    'CREATE INDEX ix_audit_events_kind ON audit_events (kind, at DESC, event_key DESC)',
    # A14: expired sessions and flows to prune
    'CREATE INDEX ix_user_sessions_expires ON user_sessions (expires_at)',
    'CREATE INDEX ix_auth_flows_expires ON auth_flows (expires_at)',
    # A9: a new setup link supersedes the person's earlier unused ones
    (
        'CREATE INDEX ix_auth_flows_setup_user ON auth_flows (user_key) '
        "WHERE kind = 'setup' AND used_at IS NULL"
    ),
    # A15: people due for deletion
    "CREATE INDEX ix_users_delete_after ON users (delete_after) WHERE state = 'deleting'",
)
