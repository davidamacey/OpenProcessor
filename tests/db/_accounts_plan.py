"""The objects of revision 0036_accounts (chapter 13, lane B13), written by hand from INTERFACE section 4.

Written out from the interface file, not read from the models or the migration, so a model and a migration
that drift together still fail. ``tests/storage/test_accounts_schema_offline.py`` compares the models and the
rendered revision with the same facts; ``test_schema_matches_plan.py`` merges these sets into its whole-schema
comparisons and compares the migrated database; ``test_accounts_schema.py`` proves what only a server can answer.
"""

from __future__ import annotations


TABLES = {
    'users', 'user_sessions', 'api_keys', 'passkeys', 'auth_flows', 'project_members',
    'user_source_roots', 'audit_events',
}  # fmt: skip

# every account table is closed by forced row security: none is deployment-wide reference data
UNPROTECTED: set[str] = set()

UNIQUE_CONSTRAINTS = {
    'uq_users_id', 'uq_user_sessions_id', 'uq_user_sessions_token_sha256', 'uq_api_keys_id',
    'uq_api_keys_secret_sha256', 'uq_passkeys_id', 'uq_passkeys_credential_id', 'uq_auth_flows_id',
    'uq_auth_flows_token_sha256', 'uq_audit_events_id',
}  # fmt: skip

# the user delete (a foreign key to users): the referencing rows are found by the column (schema_0036/seams.py)
USER_DELETE_INDEXES = {
    'ix_projects_created_by_user_key', 'ix_jobs_requested_by_user_key', 'ix_claims_actor_user_key',
    'ix_config_documents_updated_by_user_key', 'ix_assist_loop_runs_created_by_user_key',
    'ix_assist_loop_reviews_reviewer_user_key', 'ix_identity_text_policies_updated_by_user_key',
}  # fmt: skip
# indexes with a WHERE (the statement each serves is in schema_0036/indexes.py)
PARTIAL_INDEXES = {
    'uq_users_email',
    'uq_users_oidc',
    'uq_users_owner',
    'uq_project_members_owner',
    'ix_user_sessions_user_seen',
    'ix_api_keys_user_created',
    'ix_api_keys_job',
    'ix_users_delete_after',
    'ix_api_keys_service_live',
    'ix_api_keys_job_expiry',
    'ix_auth_flows_setup_user',  # A9: supersede a person's open setup links
    'ix_photo_state_locked',  # A13: the locked list of a library, on the timeline order
} | USER_DELETE_INDEXES
PLAIN_INDEXES = {
    'ix_project_members_user', 'ix_passkeys_user', 'ix_users_created', 'ix_users_state_created', 'ix_audit_events_at',
    'ix_audit_events_subject', 'ix_audit_events_kind', 'ix_user_sessions_expires',
    'ix_auth_flows_expires',
}  # fmt: skip

NAMED_CHECKS = {
    'ck_users_role', 'ck_users_state', 'ck_users_quota', 'ck_users_owner_admin',
    'ck_users_oidc_pair', 'ck_users_deleted_clean', 'ck_user_sessions_auth_method',
    'ck_user_sessions_token_len', 'ck_user_sessions_user_agent_len',
    'ck_user_sessions_revoked_reason', 'ck_api_keys_kind', 'ck_api_keys_service_no_user',
    'ck_api_keys_service_name', 'ck_api_keys_job_id', 'ck_api_keys_job_expires',
    'ck_api_keys_prefix_len', 'ck_api_keys_scopes', 'ck_api_keys_secret_len',
    'ck_passkeys_sign_count', 'ck_passkeys_name_len', 'ck_auth_flows_kind',
    'ck_auth_flows_setup_link', 'ck_auth_flows_oidc_bound', 'ck_auth_flows_return_to',
    'ck_project_members_role', 'ck_user_source_roots_root_name', 'ck_audit_events_kind',
    'ck_audit_events_outcome', 'ck_audit_events_detail_len', 'ck_audit_events_user_agent_len',
    'ck_photo_state_locked_hidden',
}  # fmt: skip

FUNCTIONS = {
    'op_scope_user', 'op_actor_is_system', 'op_bind_scope', 'op_updated_by', 'op_audit_prune',
    'op_audit_prune_allows', 'audit_events_append_only', 'op_user_key_by_email',
}  # fmt: skip
TRIGGERS = {
    ('config_documents', 'config_documents_updated_by'),
    ('identity_text_policies', 'identity_text_policies_updated_by'),
    ('audit_events', 'audit_events_append_only'),
    # the kind uploaded_originals counts the stored originals among the rows of photos
    *(('photos', f'size_counter_{event}') for event in ('insert', 'update', 'delete', 'truncate')),
}

POLICIES = {
    ('users', 'p_users_user'), ('user_sessions', 'p_user_sessions_user'),
    ('api_keys', 'p_api_keys_user'), ('passkeys', 'p_passkeys_user'),
    ('auth_flows', 'p_auth_flows_user'), ('user_source_roots', 'p_user_source_roots_user'),
    ('project_members', 'p_project_members_scope'), ('audit_events', 'p_audit_events_read'),
    ('audit_events', 'p_audit_events_insert'),
}  # fmt: skip

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, a no action.
# A person is never deleted (a tombstone), so a plain reference to a person needs no action.
FOREIGN_KEYS = {
    ('users', 'created_by_user_key', 'users', 'a'),
    ('user_sessions', 'user_key', 'users', 'c'),
    ('api_keys', 'user_key', 'users', 'c'),
    ('api_keys', 'project_id', 'projects', 'c'),
    ('passkeys', 'user_key', 'users', 'c'),
    ('auth_flows', 'user_key', 'users', 'c'),
    ('auth_flows', 'session_key', 'user_sessions', 'c'),
    ('project_members', 'project_id', 'projects', 'c'),
    ('project_members', 'user_key', 'users', 'a'),
    ('user_source_roots', 'user_key', 'users', 'c'),
    ('user_source_roots', 'granted_by_user_key', 'users', 'a'),
    ('audit_events', 'actor_user_key', 'users', 'a'),
    ('audit_events', 'subject_user_key', 'users', 'a'),
}  # fmt: skip

# the seven attribution columns: table -> (the uuid column the revision drops, the person key it adds). The key
# is appended, so it ends its table; every old value was NULL and nothing is moved.
SEAM_COLUMNS = {
    'projects': ('created_by_user_id', 'created_by_user_key'),
    'jobs': ('requested_by_user_id', 'requested_by_user_key'),
    'claims': ('actor_user_id', 'actor_user_key'),
    'config_documents': ('updated_by_user_id', 'updated_by_user_key'),
    'assist_loop_runs': ('created_by_user_id', 'created_by_user_key'),
    'assist_loop_reviews': ('reviewer_user_id', 'reviewer_user_key'),
    'identity_text_policies': ('updated_by_user_id', 'updated_by_user_key'),
}
FOREIGN_KEYS |= {(table, new, 'users', 'a') for table, (_, new) in SEAM_COLUMNS.items()}


# columns the revision appends to a table that exists: the lock a photo is moved into
ADDED_COLUMNS = {'photo_state': ('locked', 'locked_at')}
# the claim kind and the counted kind it seeds
CLAIM_KINDS = ('locked_set',)
COUNTED_KINDS = ('uploaded_originals',)


def seamed(table: str, columns: tuple[str, ...]) -> tuple[str, ...]:
    """``columns`` of ``table`` as they stand after 0036: the uuid column gone, the person key and the
    columns the revision appends last."""
    old, new = SEAM_COLUMNS.get(table, ('', ''))
    kept = columns if not old else (*(c for c in columns if c != old), new)
    return (*kept, *ADDED_COLUMNS.get(table, ()))
