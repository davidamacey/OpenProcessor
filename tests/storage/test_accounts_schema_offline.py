"""Revision 0036_accounts rendered to SQL with no database, against the plan of chapter 13 INTERFACE section 4.

The expectations are written here from the interface file, never read from the migration: a model and a
migration that drift together still fail. What needs a server (the checks and policies at work, the binding
as the application role, the upgrade of an install with projects) is ``tests/db/test_accounts_schema.py`` and
``tests/db/test_bind_scope.py`` (pending the wave).
"""

from __future__ import annotations

import importlib
import io
import re
from pathlib import Path

import pytest
from _released_names import as_head, as_released
from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import DefaultClause

from scripts.db import migrate
from src.db.base import Base
from src.db.models import accounts as models
from src.db.schema_check import code_head
from src.db.table_use import TABLE_USE
from src.domain.claim_kinds import KINDS, RANK_EFFECT, ClaimKind, Layer, SubjectKind
from src.domain.claim_payloads import PAYLOAD_MODELS, FlagSet


MODULE = 'src.db.migrations.versions.0036_accounts'
VERSIONS = Path('src/db/migrations/versions')
TABLES = (
    'users', 'user_sessions', 'api_keys', 'passkeys', 'auth_flows', 'project_members',
    'user_source_roots', 'audit_events',
)  # fmt: skip

COLUMNS = {
    'users': (
        'user_key', 'id', 'email', 'display_name', 'role', 'is_owner', 'state', 'password_hash',
        'password_changed_at', 'pin_hash', 'oidc_issuer', 'oidc_subject', 'quota_bytes',
        'require_passkey', 'created_at', 'updated_at', 'last_sign_in_at', 'disabled_at',
        'delete_after', 'deleted_at', 'created_by_user_key',
    ),
    'user_sessions': (
        'session_key', 'id', 'user_key', 'token_sha256', 'auth_method', 'created_at',
        'last_seen_at', 'idle_expires_at', 'expires_at', 'reauth_at', 'elevated_at',
        'elevated_until', 'revoked_at', 'revoked_reason', 'ip', 'user_agent', 'oidc_issuer',
    ),
    'api_keys': (
        'key_key', 'id', 'kind', 'user_key', 'service_name', 'job_id', 'project_id', 'name',
        'prefix', 'secret_sha256', 'scopes', 'created_at', 'last_used_at', 'expires_at',
        'revoked_at',
    ),
    'passkeys': (
        'passkey_key', 'id', 'user_key', 'credential_id', 'public_key', 'sign_count',
        'transports', 'aaguid', 'backup_eligible', 'backed_up', 'name', 'created_at',
        'last_used_at',
    ),
    'auth_flows': (
        'flow_key', 'id', 'kind', 'token_sha256', 'user_key', 'session_key', 'challenge', 'nonce',
        'code_verifier', 'browser_sha256', 'return_to', 'created_at', 'expires_at', 'used_at',
    ),
    'project_members': ('project_id', 'user_key', 'role', 'created_at'),
    'user_source_roots': ('user_key', 'root_name', 'granted_by_user_key', 'created_at'),
    'audit_events': (
        'event_key', 'id', 'at', 'kind', 'outcome', 'actor_user_key', 'subject_user_key',
        'session_id', 'api_key_id', 'project_id', 'ip', 'user_agent', 'detail',
    ),
}  # fmt: skip

CHECKS = {
    'users': {'role', 'state', 'quota', 'owner_admin', 'oidc_pair', 'deleted_clean'},
    'user_sessions': {'auth_method', 'token_len', 'user_agent_len', 'revoked_reason'},
    'api_keys': {
        'kind',
        'service_no_user',
        'service_name',
        'job_id',
        'job_expires',
        'prefix_len',
        'scopes',
        'secret_len',
    },
    'passkeys': {'sign_count', 'name_len'},
    'auth_flows': {'kind', 'setup_link', 'oidc_bound', 'return_to'},
    'project_members': {'role'},
    'user_source_roots': {'root_name'},
    'audit_events': {'kind', 'outcome', 'detail_len', 'user_agent_len'},
}

# index name -> the statement id of INTERFACE section 4 that needs it
INDEXES = {
    'uq_users_email': 'A11', 'uq_users_oidc': 'A11', 'uq_users_owner': 'owner',
    'uq_project_members_owner': 'owner', 'ix_project_members_user': 'A4',
    'ix_user_sessions_user_seen': 'A5', 'ix_api_keys_user_created': 'A6', 'ix_api_keys_job': 'A7',
    'ix_api_keys_service_live': 'A7b', 'ix_api_keys_job_expiry': 'A14b',
    'ix_passkeys_user': 'A8', 'ix_users_created': 'A10', 'ix_users_state_created': 'A10', 'ix_audit_events_at': 'A12',
    'ix_audit_events_subject': 'A12', 'ix_audit_events_kind': 'A12',
    'ix_user_sessions_expires': 'A14', 'ix_auth_flows_expires': 'A14',
    'ix_users_delete_after': 'A15', 'ix_photo_state_locked': 'A13', 'ix_auth_flows_setup_user': 'A9',
}  # fmt: skip

# columns and checks of these tables a later revision adds (the model carries them, 0036 does not build them)
LATER_COLUMNS = {'users': ('ui_preferences',)}  # 0052_ui_preferences
LATER_CHECKS = {'users': {'ui_preferences'}}

# indexes of these tables a later revision adds (the model carries them, this revision does not build them)
LATER_INDEXES = {
    'users': {'ix_users_active_name'},  # 0038_sharing, S19: the people search
    # 0055_query_indexes: the foreign keys without an index; 0097_live_keys_active_jobs: a person's live keys
    'api_keys': {'ix_api_keys_project_id', 'ix_api_keys_user_live'},
    'auth_flows': {'ix_auth_flows_session_key'},
}

POLICIES = {
    ('users', 'p_users_user'), ('user_sessions', 'p_user_sessions_user'),
    ('api_keys', 'p_api_keys_user'), ('passkeys', 'p_passkeys_user'),
    ('auth_flows', 'p_auth_flows_user'), ('user_source_roots', 'p_user_source_roots_user'),
    ('project_members', 'p_project_members_scope'), ('audit_events', 'p_audit_events_read'),
    ('audit_events', 'p_audit_events_insert'),
}  # fmt: skip


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    # Alembic's offline mode renders a plain string through text(), which doubles a percent sign for the
    # driver; the server sees one
    return buffer.getvalue().replace('%%', '%')


@pytest.fixture(scope='module')
def up() -> str:
    return _render('upgrade')


def _statement(sql: str, start: str) -> str:
    end = r'\$\$;\n' if ' FUNCTION ' in start else r';\n'
    match = re.search(rf'{re.escape(start)}.*?{end}', sql, flags=re.S)
    assert match, f'no statement starting {start!r}'
    return match.group(0)


def test_the_revision_chains_on_the_single_head_before_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0036_accounts'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision == '0035_prints_books'
    assert module.down_revision in named
    assert code_head() == HEAD  # chapters 14 and 16 chain after it
    assert ScriptDirectory.from_config(migrate.alembic_config()).get_heads() == [code_head()]


def test_the_eight_tables_are_created_in_dependency_order(up: str) -> None:
    assert re.findall(r'CREATE TABLE (\w+) \(', up) == list(TABLES)


@pytest.mark.parametrize('table', TABLES)
def test_each_table_has_its_planned_columns_and_checks(up: str, table: str) -> None:
    body = _statement(up, f'CREATE TABLE {table} (')
    names = re.findall(r'^  (?!CONSTRAINT)(\w+) ', body, flags=re.M)
    assert tuple(names) == COLUMNS[table]
    assert set(re.findall(rf'CONSTRAINT ck_{table}_(\w+) CHECK', body)) == CHECKS[table]
    assert f'CONSTRAINT pk_{table} PRIMARY KEY' in body


def test_keys_are_integers_inside_and_uuids_outside(up: str) -> None:
    for table, key in (
        ('users', 'user_key'), ('user_sessions', 'session_key'), ('api_keys', 'key_key'),
        ('passkeys', 'passkey_key'), ('auth_flows', 'flow_key'), ('audit_events', 'event_key'),
    ):  # fmt: skip
        body = _statement(up, f'CREATE TABLE {table} (')
        assert f'{key} bigint GENERATED ALWAYS AS IDENTITY' in body
        assert 'id uuid NOT NULL DEFAULT uuidv7()' in body
        assert f'CONSTRAINT uq_{table}_id UNIQUE (id)' in body


def test_the_named_rules_of_the_users_table(up: str) -> None:
    body = _statement(up, 'CREATE TABLE users (')
    assert "CHECK (NOT is_owner OR (role = 'admin' AND state IN ('pending', 'active')))" in body
    assert 'CHECK ((oidc_issuer IS NULL) = (oidc_subject IS NULL))' in body
    assert "state <> 'deleted' OR (email IS NULL AND password_hash IS NULL" in body
    assert 'CHECK (quota_bytes >= 0)' in body
    assert (
        'CONSTRAINT fk_users_created_by_user_key_users FOREIGN KEY (created_by_user_key) '
        'REFERENCES users(user_key)' in body
    )


def test_the_foreign_keys_and_their_delete_rules(up: str) -> None:
    expected = {
        ('user_sessions', 'user_key', 'users', 'CASCADE'),
        ('api_keys', 'user_key', 'users', 'CASCADE'),
        ('api_keys', 'project_id', 'projects', 'CASCADE'),
        ('passkeys', 'user_key', 'users', 'CASCADE'),
        ('auth_flows', 'user_key', 'users', 'CASCADE'),
        ('auth_flows', 'session_key', 'user_sessions', 'CASCADE'),
        ('project_members', 'project_id', 'projects', 'CASCADE'),
        ('project_members', 'user_key', 'users', ''),
        ('user_source_roots', 'user_key', 'users', 'CASCADE'),
        ('user_source_roots', 'granted_by_user_key', 'users', ''),
        ('audit_events', 'actor_user_key', 'users', ''),
        ('audit_events', 'subject_user_key', 'users', ''),
        ('users', 'created_by_user_key', 'users', ''),
    }
    for table, column, ref, action in expected:
        pattern = (
            rf'CONSTRAINT fk_{table}_{column}_{ref} FOREIGN KEY \({column}\) '
            rf'REFERENCES {ref}\(\w+\)( ON DELETE (\w+))?[,\n]'
        )
        match = re.search(pattern, up)
        assert match, f'no foreign key {table}.{column} -> {ref}'
        assert (match.group(2) or '') == action
    created = up.split('CREATE INDEX', 1)[0].split('CREATE POLICY', 1)[0]
    assert created.count('FOREIGN KEY') == len(expected)
    assert 'REFERENCES projects(id)' in up
    audit = _statement(up, 'CREATE TABLE audit_events (')
    assert 'project_id uuid NULL,' in audit
    assert 'projects' not in audit, 'no foreign key on project_id'


def test_the_api_key_rules(up: str) -> None:
    body = _statement(up, 'CREATE TABLE api_keys (')
    assert "CHECK (kind IN ('person', 'job', 'service'))" in body
    assert "CHECK ((kind = 'service') = (user_key IS NULL))" in body
    assert "CHECK ((kind = 'service') = (service_name IS NOT NULL))" in body
    assert "CHECK ((kind = 'job') = (job_id IS NOT NULL))" in body
    assert "CHECK (kind <> 'job' OR expires_at IS NOT NULL)" in body
    assert 'CHECK (length(prefix) = 8)' in body
    assert 'cardinality(scopes) >= 1' in body
    for scope in (
        'library.read', 'library.write', 'upload', 'curation.read', 'curation.write', 'inference',
        'admin', 'events.publish',
    ):  # fmt: skip
        assert f"'{scope}'" in body


def test_the_flow_checks_bind_a_provider_flow_to_the_browser(up: str) -> None:
    body = _statement(up, 'CREATE TABLE auth_flows (')
    assert (
        "kind NOT LIKE 'oidc%' OR (token_sha256 IS NOT NULL AND browser_sha256 IS NOT NULL)" in body
    )
    assert "kind <> 'setup' OR (token_sha256 IS NOT NULL AND user_key IS NOT NULL)" in body
    assert 'browser_sha256 bytea NULL' in body


def _return_to_regexes(up: str) -> tuple[re.Pattern[str], re.Pattern[str]]:
    body = _statement(up, 'CREATE TABLE auth_flows (')
    allowed = re.search(r"return_to ~ '(.*?)' AND return_to !~ '(.*?)'", body)
    assert allowed
    # the doubled quote is SQL's escape; the pattern the server sees has one
    return re.compile(allowed.group(1).replace("''", "'")), re.compile(allowed.group(2))


@pytest.mark.parametrize(
    ('value', 'accepted'),
    [
        ('/library?x=1', True),
        ('/', True),
        ('/p/trip/library#frag', False),
        ('/\\evil.test', False),
        ('//evil.test', False),
        ('https://evil.test', False),
        ('/a\\b', False),
        ('evil.test', False),
        ('/a b', False),
    ],
)
def test_return_to_is_a_relative_path_from_a_whitelist(up: str, value: str, accepted: bool) -> None:
    allow, deny = _return_to_regexes(up)
    assert bool(allow.search(value) and not deny.search(value)) is accepted


def test_the_policies_force_row_security_and_name_the_system_actor(up: str) -> None:
    for table in TABLES:
        assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;' in up
        assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY;' in up
    assert {(m[1], m[2]) for m in re.finditer(r'CREATE POLICY (p_\w+?) ON (\w+)', up)} == {
        (policy, table) for table, policy in POLICIES
    }
    own = '(SELECT op_scope_is_deployment() AND op_actor_is_system()) OR user_key = (SELECT op_scope_user())'
    for table in (
        'users',
        'user_sessions',
        'api_keys',
        'passkeys',
        'auth_flows',
        'user_source_roots',
    ):
        policy = _statement(up, f'CREATE POLICY p_{table}_user ON {table}')
        assert f'FOR ALL USING ({own}) WITH CHECK ({own})' in policy
    members = _statement(up, 'CREATE POLICY p_project_members_scope')
    assert (
        '(SELECT op_scope_is_deployment()) OR user_key = (SELECT op_scope_user()) '
        'OR project_id = (SELECT op_scope_project())' in members
    )
    read = _statement(up, 'CREATE POLICY p_audit_events_read')
    assert (
        'FOR SELECT USING ((SELECT op_scope_is_deployment() AND op_actor_is_system()) '
        'OR subject_user_key = (SELECT op_scope_user()))' in read
    )
    insert = _statement(up, 'CREATE POLICY p_audit_events_insert')
    assert 'FOR INSERT WITH CHECK' in insert
    assert 'USING' not in insert


def test_the_functions_pin_the_search_path_and_the_definer_one_is_closed_to_public(up: str) -> None:
    for name in ('op_scope_user()', 'op_actor_is_system()'):
        body = _statement(up, f'CREATE FUNCTION {name}')
        assert 'STABLE' in body
        assert 'SECURITY DEFINER' not in body
        assert 'SET search_path = public, pg_temp' in body
    bind = _statement(
        up,
        'CREATE FUNCTION op_bind_scope(scope text, pid uuid, actor_kind text, actor_user bigint)',
    )
    assert 'SECURITY DEFINER' in bind
    assert 'VOLATILE' in bind
    assert 'SET search_path = public, pg_temp' in bind
    for code in ('actor_not_set', 'user_not_active', 'not_a_member', 'scope_not_set'):
        assert f"RAISE EXCEPTION '{code}' USING ERRCODE = 'insufficient_privilege'" in bind
    for setting in ('op.scope', 'op.project_id', 'op.actor_kind', 'op.user_key'):
        assert f"set_config('{setting}'," in bind
    assert bind.count(', true)') == 4, 'every setting is transaction-local'
    assert 'REVOKE EXECUTE ON FUNCTION op_bind_scope(text, uuid, text, bigint) FROM PUBLIC;' in up
    assert 'p.reserved' in bind, 'the built-in library belongs to the install owner'
    assert 'project_members' in bind
    # the one function a caller can name is closed to PUBLIC; the counter's definer functions are trigger
    # functions, which PostgreSQL never lets a caller execute directly
    assert up.count('REVOKE EXECUTE ON FUNCTION') == 3
    assert 'REVOKE EXECUTE ON FUNCTION op_user_key_by_email(text) FROM PUBLIC;' in up
    assert 'REVOKE EXECUTE ON FUNCTION op_audit_prune(timestamptz) FROM PUBLIC;' in up


def test_every_planned_index_is_built_once(up: str) -> None:
    built = re.findall(r'CREATE (?:UNIQUE )?INDEX (\w+) ON', up)
    assert sorted(built) == sorted(INDEXES)
    assert 'CONCURRENTLY' not in up, 'the tables are new: the revision stays one transaction'
    assert (
        'CREATE UNIQUE INDEX uq_users_email ON users (lower(email)) WHERE email IS NOT NULL;' in up
    )
    assert 'CREATE UNIQUE INDEX uq_users_owner ON users (is_owner) WHERE is_owner;' in up


def test_the_owner_row_and_a_membership_of_every_project(up: str) -> None:
    assert "INSERT INTO users (role, is_owner, state) VALUES ('admin', true, 'pending')" in up
    member = _statement(up, 'INSERT INTO project_members')
    assert (
        "SELECT p.id, u.user_key, 'owner' FROM projects p CROSS JOIN users u WHERE u.is_owner"
        in member
    )
    assert 'status' not in member, 'any status, the built-in library included'
    assert 'password' not in up.split('INSERT INTO users', 1)[1], 'no default credential'


def test_the_downgrade_drops_the_tables_in_reverse_then_the_functions() -> None:
    down = _render('downgrade')
    assert re.findall(r'DROP TABLE (\w+);', down) == list(reversed(TABLES))
    assert re.findall(r'DROP FUNCTION (\w+)\(', down) == [
        'op_updated_by', 'op_users_never_deleted', 'audit_events_append_only', 'op_audit_prune',
        'op_audit_prune_allows', 'op_user_key_by_email', 'op_bind_scope', 'op_actor_is_system', 'op_scope_user',
    ]  # fmt: skip
    assert down.rindex('DROP TABLE') < down.index('DROP FUNCTION op_bind_scope')


@pytest.mark.parametrize('table', TABLES)
def test_the_model_carries_the_same_columns_constraints_and_indexes(up: str, table: str) -> None:
    model = Base.metadata.tables[table]
    assert tuple(c.name for c in model.columns) == COLUMNS[table] + LATER_COLUMNS.get(table, ())
    checks = {c.name for c in model.constraints if c.__class__.__name__ == 'CheckConstraint'}
    assert checks == {
        f'ck_{table}_{name}' for name in CHECKS[table] | LATER_CHECKS.get(table, set())
    }
    assert {i.name for i in model.indexes} == {
        name for name in INDEXES if re.search(rf'INDEX {name} ON {table} ', up)
    } | LATER_INDEXES.get(table, set())
    names = set(re.findall(r'CONSTRAINT (\w+) ', _statement(up, f'CREATE TABLE {table} (')))
    later = {f'ck_{table}_{name}' for name in LATER_CHECKS.get(table, set())}
    assert {c.name for c in model.constraints if c.name} <= names | later


def test_the_closed_lists_the_models_share_are_the_domain_catalogue() -> None:
    assert models.MEMBER_ROLES == ('owner',)
    assert models.FLOW_KINDS == (
        'setup', 'passkey_register', 'passkey_sign_in', 'passkey_reauth', 'oidc_sign_in',
        'oidc_reauth',
    )  # fmt: skip
    assert models.API_KEY_KINDS == ('person', 'job', 'service')


def test_every_new_table_states_its_writer_and_reader() -> None:
    assert set(TABLES) <= set(TABLE_USE)
    assert all(len(TABLE_USE[t]) == 3 and all(TABLE_USE[t]) for t in TABLES)


# --- the seven seam columns -----------------------------------------------------------------------

SEAMS = (
    ('projects', 'created_by_user_id', 'created_by_user_key'),
    ('jobs', 'requested_by_user_id', 'requested_by_user_key'),
    ('claims', 'actor_user_id', 'actor_user_key'),
    ('config_documents', 'updated_by_user_id', 'updated_by_user_key'),
    ('assist_loop_runs', 'created_by_user_id', 'created_by_user_key'),
    ('assist_loop_reviews', 'reviewer_user_id', 'reviewer_user_key'),
    (as_released('privacy_policies'), 'updated_by_user_id', 'updated_by_user_key'),
)  # fmt: skip


@pytest.mark.parametrize(('table', 'old', 'new'), SEAMS)
def test_each_seam_column_becomes_a_person_key_filled_from_the_bound_actor(
    up: str, table: str, old: str, new: str
) -> None:
    assert f'ALTER TABLE {table} DROP COLUMN {old};' in up
    assert f'ALTER TABLE {table} ADD COLUMN {new} bigint NULL DEFAULT op_scope_user();' in up
    constraint = f'ALTER TABLE {table} ADD CONSTRAINT fk_{table}_{new}_users FOREIGN KEY ({new})'
    assert f'{constraint} REFERENCES users(user_key)' in up
    # the old column goes before the new one is added: the two never coexist
    assert up.index(f'DROP COLUMN {old};') < up.index(f'ADD COLUMN {new} ')


def test_only_claims_adds_its_key_not_valid_and_validates_it_next(up: str) -> None:
    assert up.count('NOT VALID') == 1
    assert (
        'ALTER TABLE claims ADD CONSTRAINT fk_claims_actor_user_key_users FOREIGN KEY '
        '(actor_user_key) REFERENCES users(user_key) NOT VALID;' in up
    )
    assert up.index('NOT VALID') < up.index(
        'ALTER TABLE claims VALIDATE CONSTRAINT fk_claims_actor_user_key_users;'
    )
    assert up.count('VALIDATE CONSTRAINT') == 1


def test_no_seam_statement_rewrites_a_table(up: str) -> None:
    """A rewrite of ``claims`` would hold every writer: only a drop, an add with a stable default, a
    foreign key and its validation touch it (PostgreSQL 18 ALTER TABLE, notes)."""
    claims = re.findall(r'ALTER TABLE claims (\w+ \w+)', up)
    assert claims == ['DROP COLUMN', 'ADD COLUMN', 'ADD CONSTRAINT', 'VALIDATE CONSTRAINT']
    assert 'ALTER COLUMN' not in up
    assert 'SET DATA TYPE' not in up


def test_the_two_updated_by_tables_stamp_the_row_with_the_acting_person(up: str) -> None:
    body = _statement(up, 'CREATE FUNCTION op_updated_by()')
    assert 'RETURNS trigger' in body
    assert 'NEW.updated_by_user_key := op_scope_user();' in body
    assert 'SET search_path = public, pg_temp' in body
    triggers = re.findall(r'CREATE TRIGGER (\w+) BEFORE UPDATE ON (\w+) FOR EACH ROW', up)
    assert triggers == [
        ('config_documents_updated_by', 'config_documents'),
        (as_released('privacy_policies_updated_by'), as_released('privacy_policies')),
    ]


def test_the_downgrade_restores_the_seven_uuid_columns_empty() -> None:
    down = _render('downgrade')
    for table, old, new in SEAMS:
        assert f'ALTER TABLE {table} DROP COLUMN {new};' in down
        assert f'ALTER TABLE {table} ADD COLUMN {old} uuid NULL;' in down
        assert down.index(f'DROP COLUMN {new};') < down.index('DROP TABLE users;')
    assert 'DROP FUNCTION op_updated_by();' in down
    assert down.index('DROP TRIGGER config_documents_updated_by') < down.index(
        'DROP FUNCTION op_updated_by'
    )


@pytest.mark.parametrize(('table', 'old', 'new'), SEAMS)
def test_the_model_carries_the_person_key_and_no_uuid_attribution_column(
    table: str, old: str, new: str
) -> None:
    columns = Base.metadata.tables[as_head(table)].c
    assert old not in columns
    column = columns[new]
    assert str(column.type) == 'BIGINT'
    assert column.nullable
    default = column.server_default
    assert isinstance(default, DefaultClause)
    assert str(default.arg) == 'op_scope_user()'
    assert [fk.target_fullname for fk in column.foreign_keys] == ['users.user_key']


def test_no_model_names_a_user_id_column() -> None:
    named = [
        f'{t.name}.{c.name}'
        for t in Base.metadata.tables.values()
        for c in t.columns
        if c.name.endswith('_user_id')
    ]
    assert named == []


# --- the locked folder and the uploaded-bytes counter ------------------------------------------------


def test_photo_state_gains_the_lock_and_a_check_that_a_locked_photo_is_hidden(up: str) -> None:
    assert 'ALTER TABLE photo_state ADD COLUMN locked boolean NOT NULL DEFAULT false;' in up
    assert 'ALTER TABLE photo_state ADD COLUMN locked_at timestamptz NULL;' in up
    assert (
        'ALTER TABLE photo_state ADD CONSTRAINT ck_photo_state_locked_hidden '
        'CHECK (NOT locked OR hidden);' in up
    )
    assert (
        'CREATE INDEX ix_photo_state_locked ON photo_state '
        '(project_id, taken_local DESC NULLS LAST, photo_key DESC) WHERE locked;' in up
    )


def test_the_model_of_photo_state_carries_the_lock_the_check_and_the_index() -> None:
    table = Base.metadata.tables['photo_state']
    # 0036 appends them; 0037 (the video kind and trim) follows it, so they are the two before those
    assert [c.name for c in table.columns][-4:] == ['locked', 'locked_at', 'media_kind', 'trim']
    assert 'ck_photo_state_locked_hidden' in {c.name for c in table.constraints}
    index = next(i for i in table.indexes if i.name == 'ix_photo_state_locked')
    assert [c.name for c in index.columns] == ['project_id', 'taken_local', 'photo_key']
    assert str(index.dialect_options['postgresql']['where']) == 'locked'
    taken = next(i for i in table.indexes if i.name == 'ix_photo_state_taken')
    assert [str(e) for e in index.expressions] == [str(e) for e in taken.expressions]


def test_locked_set_is_a_photo_flag_kind_seeded_from_the_catalogue(up: str) -> None:
    assert ClaimKind.LOCKED_SET.value == 'locked_set'
    info = KINDS[ClaimKind.LOCKED_SET]
    assert (info.subject_kind, info.layer) == (SubjectKind.PHOTO, Layer.PHOTO)
    assert PAYLOAD_MODELS[ClaimKind.LOCKED_SET] is FlagSet
    assert ClaimKind.LOCKED_SET in RANK_EFFECT
    assert (
        'INSERT INTO claim_kinds (kind, subject_kind, layer, pins_geometry, asserts_object) VALUES '
        "('locked_set', 'photo', 'photo', false, false) ON CONFLICT (kind) DO NOTHING;" in up
    )


def test_the_counter_gets_a_kind_for_the_stored_originals_and_its_first_count(up: str) -> None:
    assert up.count('CREATE OR REPLACE FUNCTION project_data_sizes_apply()') == 1
    assert up.count('CREATE OR REPLACE FUNCTION project_data_sizes_truncate()') == 1
    triggers = re.findall(r'CREATE OR REPLACE TRIGGER (\w+) \w+ \w+ ON photos', up)
    assert triggers == [
        'size_counter_insert', 'size_counter_update', 'size_counter_delete', 'size_counter_truncate',
    ]  # fmt: skip
    assert "EXECUTE FUNCTION public.project_data_sizes_apply('uploaded_originals');" in up
    assert "EXECUTE FUNCTION public.project_data_sizes_truncate('uploaded_originals');" in up
    count = _statement(
        up, 'INSERT INTO project_data_sizes (project_id, kind, slot, bytes, rows) SELECT'
    )
    assert "'uploaded_originals', 0, sum(r.size_bytes), count(*) FROM photos r" in count
    assert "WHERE starts_with(r.storage_key, 'store/') GROUP BY r.project_id" in count
    # the first count runs after the triggers exist, in the same transaction: no write is missed
    assert up.index('TRIGGER size_counter_truncate AFTER TRUNCATE ON photos') < up.index(count)


def test_the_apply_function_counts_a_row_only_when_its_kind_keeps_it(up: str) -> None:
    body = _statement(up, 'CREATE OR REPLACE FUNCTION project_data_sizes_apply()')
    assert "WHEN 'uploaded_originals' THEN 'starts_with(r.storage_key, ''store/'')'" in body
    assert "WHEN 'uploaded_originals' THEN 'r.size_bytes'" in body
    assert 'CASE WHEN %s THEN %s ELSE 0 END' in body
    assert 'SECURITY DEFINER' in body


def test_the_downgrade_refuses_while_a_lock_exists_before_it_changes_anything() -> None:
    down = _render('downgrade')
    refusal = down.index("SELECT count(*) INTO n FROM claims WHERE kind = 'locked_set'")
    assert 'RAISE EXCEPTION' in down[refusal : refusal + 400]
    assert "ERRCODE = 'feature_not_supported'" in down
    first_change = min(
        down.index(f'DROP {what}') for what in ('TRIGGER', 'TABLE', 'COLUMN', 'INDEX', 'FUNCTION')
        if f'DROP {what}' in down
    )  # fmt: skip
    assert refusal < first_change
    assert "DELETE FROM claim_kinds WHERE kind = 'locked_set';" in down
    for event in ('insert', 'update', 'delete', 'truncate'):
        assert f'DROP TRIGGER size_counter_{event} ON photos;' in down
    assert "DELETE FROM project_data_sizes WHERE kind = 'uploaded_originals';" in down
    assert 'ALTER TABLE photo_state DROP COLUMN locked;' in down
    assert 'ALTER TABLE photo_state DROP COLUMN locked_at;' in down


# --- a person is never deleted ---------------------------------------------------------------------------


def test_the_users_trigger_refuses_every_row_delete(up: str) -> None:
    body = _statement(up, 'CREATE FUNCTION op_users_never_deleted()')
    assert 'RAISE EXCEPTION' in body
    assert "ERRCODE = 'restrict_violation'" in body
    assert 'op_users_never_deleted' in body
    assert 'SET search_path = public, pg_temp' in body
    assert (
        'CREATE TRIGGER users_never_deleted BEFORE DELETE ON users '
        'FOR EACH ROW EXECUTE FUNCTION op_users_never_deleted();' in up
    )
    assert up.index('CREATE TABLE users') < up.index('CREATE TRIGGER users_never_deleted')


# --- the audit log is append only -------------------------------------------------------------------


def test_the_audit_trigger_refuses_every_update_and_every_delete_outside_the_prune(up: str) -> None:
    body = _statement(up, 'CREATE FUNCTION audit_events_append_only()')
    assert "IF TG_OP = 'DELETE' AND op_audit_prune_allows() THEN" in body
    assert "ERRCODE = 'integrity_constraint_violation'" in body
    assert 'SET search_path = public, pg_temp' in body
    assert (
        'CREATE TRIGGER audit_events_append_only BEFORE UPDATE OR DELETE ON audit_events '
        'FOR EACH ROW EXECUTE FUNCTION audit_events_append_only();' in up
    )
    assert up.index('CREATE TABLE audit_events') < up.index(
        'CREATE TRIGGER audit_events_append_only'
    )


def test_the_prune_is_the_one_delete_path_and_keeps_every_row_inside_the_retention(up: str) -> None:
    body = _statement(up, 'CREATE FUNCTION op_audit_prune(before timestamptz)')
    assert 'RETURNS bigint' in body
    assert 'SECURITY DEFINER' in body
    assert 'SET search_path = public, pg_temp' in body
    assert "WHERE at < least(before, now() - interval '400 days')" in body
    assert body.index("set_config('op.audit_prune', 'on', true)") < body.index(
        'DELETE FROM audit_events'
    )
    assert body.index('DELETE FROM audit_events') < body.index(
        "set_config('op.audit_prune', '', true)"
    )


def test_a_forged_prune_setting_alone_never_opens_the_delete(up: str) -> None:
    body = _statement(up, 'CREATE FUNCTION op_audit_prune_allows()')
    assert "current_setting('op.audit_prune', true) = 'on'" in body
    assert 'current_user <> session_user' in body
