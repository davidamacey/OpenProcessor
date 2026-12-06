"""Revision 0038_sharing rendered to SQL with no database, against chapter 15 INTERFACE section 4.

The expectations are written here from the interface, never read from the migration or the models. What only a
server can answer (that the SQL runs, that a check refuses its bad value, that the policies and the binding
refuse, that the models equal the database, the plans) is in ``tests/db/test_sharing_schema.py``,
``tests/db/test_share_actor_bind.py`` and ``tests/db/test_sharing_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import importlib
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from _storage_render import _render, create_table_columns, create_tables, statements
from alembic.script import ScriptDirectory

from scripts.db import migrate
from src.db.base import Base
from src.db.schema_check import code_head


if TYPE_CHECKING:
    from types import ModuleType


MODULE = 'src.db.migrations.versions.0038_sharing'
VERSIONS = Path('src/db/migrations/versions')

COLUMNS: dict[str, tuple[str, ...]] = {
    'user_groups': ('group_key', 'group_id', 'owner_user_key', 'name', 'created_at'),
    'user_group_members': ('group_key', 'user_key'),
    'album_shares': (
        'share_key', 'project_id', 'share_id', 'album_entity_key', 'details', 'allow_download',
        'comments_enabled', 'created_by_user_key', 'created_at',
    ),
    'share_grants': (
        'grant_key', 'project_id', 'grant_id', 'share_key', 'grantee_user_key', 'grantee_group_key',
        'role', 'created_by_user_key', 'created_at',
    ),
    'share_grant_exits': ('share_key', 'user_key', 'project_id', 'created_at'),
    'share_links': (
        'link_key', 'project_id', 'link_id', 'share_key', 'target', 'key_hash', 'slug', 'title',
        'password_hash', 'password_changed_at', 'expires_at', 'details', 'allow_download',
        'allow_upload', 'upload_max_files', 'upload_max_bytes', 'uploaded_files', 'uploaded_bytes',
        'revoked_at', 'created_by_user_key', 'created_at', 'last_opened_at',
    ),
    'share_link_photos': ('link_key', 'photo_key', 'project_id', 'position'),
    'share_link_sessions': (
        'session_key', 'project_id', 'link_key', 'token_hash', 'state', 'guest_name', 'created_at',
        'expires_at',
    ),
    'share_activity': (
        'activity_key', 'project_id', 'activity_id', 'share_key', 'photo_key', 'kind',
        'author_user_key', 'body', 'created_at',
    ),
    'share_contributions': (
        'share_key', 'photo_key', 'project_id', 'contributor_user_key', 'link_key', 'guest_name',
        'created_at',
    ),
    'partner_shares': (
        'partner_key', 'project_id', 'partner_id', 'owner_user_key', 'partner_user_key', 'details',
        'allow_download', 'created_at',
    ),
    'person_links': (
        'link_key', 'link_id', 'project_id', 'person_entity_key', 'other_project_id', 'other_person_entity_id',
        'state', 'created_at', 'decided_at',
    ),
    'person_share_optouts': ('project_id', 'person_entity_key'),
    'notification_outbox': (
        'outbox_key', 'user_key', 'kind', 'payload', 'dedupe_key', 'created_at', 'send_after',
        'sent_at', 'attempts', 'last_error_code',
    ),
    'notification_prefs': ('user_key', 'kind', 'email', 'unsubscribe_hash'),
}  # fmt: skip
# 0058: a share carries no plate text unless its owner turns this on
LATER_COLUMNS: dict[str, tuple[str, ...]] = dict.fromkeys(
    ('album_shares', 'share_links', 'partner_shares'), ('include_plate_text',)
)

CREATION_ORDER = tuple(COLUMNS)
PRIMARY_KEYS = {
    'user_groups': 'group_key', 'user_group_members': 'group_key, user_key',
    'album_shares': 'share_key', 'share_grants': 'grant_key',
    'share_grant_exits': 'share_key, user_key', 'share_links': 'link_key',
    'share_link_photos': 'link_key, photo_key', 'share_link_sessions': 'session_key',
    'share_activity': 'activity_key', 'share_contributions': 'share_key, photo_key',
    'partner_shares': 'partner_key', 'person_links': 'link_key',
    'person_share_optouts': 'project_id, person_entity_key', 'notification_outbox': 'outbox_key',
    'notification_prefs': 'user_key, kind',
}  # fmt: skip
LIBRARY_TABLES = tuple(t for t, c in COLUMNS.items() if 'project_id' in c)
USER_TABLES = ('user_groups', 'user_group_members', 'notification_outbox', 'notification_prefs')
PROJECT_POLICY = '(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())'
SYSTEM = '(SELECT op_scope_is_deployment() AND op_actor_is_system())'
THIRTEEN_KINDS = (
    'share_granted', 'share_grant_changed', 'share_revoked', 'share_left', 'share_link_created',
    'share_link_changed', 'share_link_revoked', 'share_link_opened', 'share_link_password_failed',
    'partner_added', 'partner_revoked', 'person_link_accepted', 'person_link_removed',
)  # fmt: skip
EXPECTED_INDEXES = (
    'uq_user_groups_name', 'ix_user_groups_owner', 'ix_user_group_members_user', 'ix_share_grants_user',
    'ix_share_grants_group', 'ix_share_grants_share', 'ix_share_links_recent', 'ix_share_links_share',
    'ix_share_link_photos_position', 'ix_share_link_sessions_expires', 'uq_share_activity_like',
    'ix_share_activity_share', 'ix_share_activity_photo', 'ix_share_contributions_link',
    'ix_partner_shares_partner', 'ix_person_links_person', 'ix_person_links_other',
    'ix_notification_outbox_due', 'ix_users_active_name', 'ix_share_contributions_contributor',
    'ix_album_shares_created_by', 'ix_share_grants_created_by', 'ix_share_links_created_by',
    'ix_share_activity_author',
)  # fmt: skip


def _module() -> ModuleType:
    return importlib.import_module(MODULE)


@cache
def upgrade_sql() -> str:
    return _render(_module().upgrade)


@cache
def downgrade_sql() -> str:
    return _render(_module().downgrade)


def test_the_revision_chains_after_the_video_cutover_and_the_phone_revision_after_it() -> None:
    module = _module()
    assert module.revision == '0038_sharing'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0037b_library_video_cutover'
    named = {
        m.group(1): f
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    phone = importlib.import_module('src.db.migrations.versions.0039_phone_sync')
    assert phone.down_revision == module.revision
    assert ScriptDirectory.from_config(migrate.alembic_config()).get_heads() == [code_head()]


def test_the_fifteen_tables_are_created_in_order_with_the_planned_columns_and_keys() -> None:
    created = create_tables(upgrade_sql())
    assert list(created) == list(CREATION_ORDER)
    for table, columns in COLUMNS.items():
        assert create_table_columns(created[table]) == list(columns), table
        assert f'CONSTRAINT pk_{table} PRIMARY KEY ({PRIMARY_KEYS[table]})' in created[table]


def test_the_models_have_the_planned_tables_and_columns() -> None:
    for table, columns in COLUMNS.items():
        planned = [*columns, *LATER_COLUMNS.get(table, ())]
        assert [c.name for c in Base.metadata.tables[table].columns] == planned, table


@pytest.mark.parametrize(
    ('table', 'fragment'),
    [
        ('album_shares', 'CONSTRAINT uq_album_shares_share_id UNIQUE (share_id)'),
        ('album_shares', 'CONSTRAINT uq_album_shares_album UNIQUE (project_id, album_entity_key)'),
        ('album_shares', "CHECK (details IN ('keep', 'coarse', 'drop', 'strip'))"),
        ('album_shares', 'REFERENCES entities(entity_key) ON DELETE CASCADE'),
        (
            'album_shares',
            'FOREIGN KEY (created_by_user_key) REFERENCES users(user_key) ON DELETE SET NULL',
        ),
        ('share_grants', '(grantee_user_key IS NULL) <> (grantee_group_key IS NULL)'),
        ('share_grants', "CHECK (role IN ('viewer', 'contributor', 'editor'))"),
        ('share_grants', 'CONSTRAINT uq_share_grants_user UNIQUE (share_key, grantee_user_key)'),
        ('share_grants', 'CONSTRAINT uq_share_grants_group UNIQUE (share_key, grantee_group_key)'),
        (
            'share_grants',
            'FOREIGN KEY (grantee_group_key) REFERENCES user_groups(group_key) ON DELETE CASCADE',
        ),
        ('share_links', "CHECK (target IN ('album', 'photos'))"),
        ('share_links', "(target = 'album') = (share_key IS NOT NULL)"),
        ('share_links', "NOT allow_upload OR target = 'album'"),
        ('share_links', '(key_hash IS NULL) <> (slug IS NULL)'),
        ('share_links', 'slug IS NULL OR password_hash IS NOT NULL'),
        ('share_links', "slug ~ '^[a-z0-9][a-z0-9-]{6,62}[a-z0-9]$'"),
        ('share_links', 'CONSTRAINT uq_share_links_key UNIQUE (key_hash)'),
        ('share_links', 'CONSTRAINT uq_share_links_slug UNIQUE (slug)'),
        ('share_links', 'expires_at timestamptz NOT NULL'),
        ('share_link_sessions', "CHECK (state IN ('gate', 'open'))"),
        ('share_link_sessions', 'CONSTRAINT uq_share_link_sessions_token UNIQUE (token_hash)'),
        ('share_activity', "CHECK (kind IN ('comment', 'like'))"),
        ('share_activity', "(kind = 'like' AND body IS NULL)"),
        ('share_activity', 'BETWEEN 1 AND 2000'),
        (
            'share_contributions',
            'FOREIGN KEY (link_key) REFERENCES share_links(link_key) ON DELETE SET NULL',
        ),
        ('partner_shares', 'CHECK (owner_user_key <> partner_user_key)'),
        (
            'partner_shares',
            'CONSTRAINT uq_partner_shares_library UNIQUE (project_id, partner_user_key)',
        ),
        ('partner_shares', 'CONSTRAINT uq_partner_shares_partner_id UNIQUE (partner_id)'),
        ('person_links', 'CONSTRAINT uq_person_links_link_id UNIQUE (link_id)'),
        ('person_links', "CHECK (state IN ('proposed', 'accepted', 'refused'))"),
        ('user_groups', 'CHECK (char_length(name) BETWEEN 1 AND 80)'),
        (
            'notification_outbox',
            "'album_shared', 'photos_added', 'comment_added', 'partner_added', 'account_link'",
        ),
        ('notification_outbox', 'CONSTRAINT uq_notification_outbox_dedupe UNIQUE (dedupe_key)'),
        (
            'notification_prefs',
            'CONSTRAINT uq_notification_prefs_unsubscribe UNIQUE (unsubscribe_hash)',
        ),
    ],
)
def test_each_table_carries_its_checks_keys_and_references(table: str, fragment: str) -> None:
    assert fragment in create_tables(upgrade_sql())[table]


def test_a_person_reference_that_must_outlive_the_person_is_set_null_and_the_rest_cascade() -> None:
    created = create_tables(upgrade_sql())
    for table in (
        'share_links',
        'share_activity',
        'share_contributions',
        'album_shares',
        'share_grants',
    ):
        assert re.search(
            r'_user_key\) REFERENCES users\(user_key\) ON DELETE SET NULL', created[table]
        ), table
    for table in ('user_groups', 'user_group_members', 'partner_shares', 'notification_outbox'):
        assert re.search(r'REFERENCES users\(user_key\) ON DELETE CASCADE', created[table]), table


@pytest.mark.parametrize('table', LIBRARY_TABLES)
def test_each_library_table_is_closed_by_the_forced_project_policy(table: str) -> None:
    sql = upgrade_sql()
    assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;' in sql
    assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY;' in sql
    policy = re.search(
        rf'CREATE POLICY p_{table}_project ON {table} FOR ALL USING \((.*?)\) WITH CHECK \((.*?)\);',
        sql,
    )
    assert policy
    assert policy.group(1) == policy.group(2) == PROJECT_POLICY


@pytest.mark.parametrize('table', USER_TABLES)
def test_each_user_table_is_closed_by_forced_row_level_security(table: str) -> None:
    sql = upgrade_sql()
    assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;' in sql
    assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY;' in sql
    assert not re.search(rf'CREATE POLICY p_{table}_project ', sql)


def _policy(name: str) -> str:
    found = re.search(rf'CREATE POLICY {name} ON \w+ FOR (.*?);', upgrade_sql())
    assert found, name
    return found.group(1)


def test_the_groups_and_preferences_are_their_owner_s_and_the_system_s() -> None:
    assert _policy('p_user_groups_owner') == (
        f'ALL USING ({SYSTEM} OR owner_user_key = (SELECT op_scope_user())) '
        f'WITH CHECK ({SYSTEM} OR owner_user_key = (SELECT op_scope_user()))'
    )
    own = f'{SYSTEM} OR user_key = (SELECT op_scope_user())'
    assert _policy('p_notification_prefs_user') == f'ALL USING ({own}) WITH CHECK ({own})'


def test_a_person_cannot_put_themselves_into_another_person_s_group() -> None:
    read = _policy('p_user_group_members_read')
    insert = _policy('p_user_group_members_insert')
    assert read.startswith('SELECT USING (')
    assert 'user_key = (SELECT op_scope_user())' in read
    assert insert.startswith('INSERT WITH CHECK (')
    assert ' OR user_key = ' not in insert
    assert 'g.owner_user_key = (SELECT op_scope_user())' in insert
    assert _policy('p_user_group_members_delete').startswith('DELETE USING (')
    assert 'CREATE POLICY p_user_group_members_update' not in upgrade_sql()


def test_the_outbox_is_written_by_any_bound_scope_and_read_only_by_its_person() -> None:
    own = f'{SYSTEM} OR user_key = (SELECT op_scope_user())'
    assert _policy('p_notification_outbox_read') == f'SELECT USING ({own})'
    assert _policy('p_notification_outbox_delete') == f'DELETE USING ({own})'
    assert _policy('p_notification_outbox_update') == f'UPDATE USING ({own}) WITH CHECK ({own})'
    assert _policy('p_notification_outbox_insert') == (
        'INSERT WITH CHECK ((SELECT op_scope_is_deployment() OR op_scope_project() IS NOT NULL))'
    )


def test_every_index_of_the_statements_is_built_and_every_foreign_key_has_its_helper() -> None:
    sql = upgrade_sql()
    for name in EXPECTED_INDEXES:
        assert re.search(rf'CREATE (UNIQUE )?INDEX {name} ON ', sql), name
    assert (
        'CREATE UNIQUE INDEX uq_user_groups_name ON user_groups (owner_user_key, lower(name));'
        in sql
    )
    assert 'ix_share_links_recent ON share_links (project_id, link_key DESC);' in sql
    assert (
        'ix_notification_outbox_due ON notification_outbox (send_after) WHERE sent_at IS NULL;'
        in sql
    )
    assert 'CREATE INDEX ix_share_link_photos_photo_key ON share_link_photos (photo_key);' in sql
    assert (
        'CREATE INDEX ix_person_links_person_entity_key ON person_links (person_entity_key);' in sql
    )
    assert 'CONCURRENTLY' not in sql, 'new empty tables: built in the revision transaction'


def test_the_models_carry_the_same_indexes_as_the_revision() -> None:
    sql = upgrade_sql()
    made = set(re.findall(r'CREATE (?:UNIQUE )?INDEX (\w+) ON ', sql))
    modelled = {i.name for t in COLUMNS for i in Base.metadata.tables[t].indexes}
    modelled |= {
        i.name for i in Base.metadata.tables['users'].indexes if i.name == 'ix_users_active_name'
    }
    assert modelled == made


def test_the_binding_gains_a_fifth_argument_and_the_share_actor() -> None:
    sql = upgrade_sql()
    assert sql.index('DROP FUNCTION op_bind_scope(text, uuid, text, bigint);') < sql.index(
        'CREATE FUNCTION op_bind_scope(scope text, pid uuid, actor_kind text, actor_user bigint,'
    )
    assert 'share_ref text DEFAULT NULL' in sql
    assert 'SECURITY DEFINER SET search_path = public, pg_temp' in sql
    assert "share_ref !~ '^(album|link|partner):[0-9]{1,18}$'" in sql
    assert "RAISE EXCEPTION 'share_not_live' USING ERRCODE = 'insufficient_privilege'" in sql
    assert "set_config('op.share_ref', bound_ref, true)" in sql
    assert (
        'REVOKE EXECUTE ON FUNCTION op_bind_scope(text, uuid, text, bigint, text) FROM PUBLIC;'
        in sql
    )


def test_chapter_13_s_rules_for_the_user_and_system_actors_are_kept_word_for_word() -> None:
    sql = upgrade_sql()
    for line in (
        "RAISE EXCEPTION 'user_not_active' USING ERRCODE = 'insufficient_privilege';",
        "RAISE EXCEPTION 'not_a_member' USING ERRCODE = 'insufficient_privilege';",
        "RAISE EXCEPTION 'scope_not_set' USING ERRCODE = 'insufficient_privilege';",
        'AND CASE WHEN p.reserved THEN person.is_owner',
        'WHERE m.project_id = p.id AND m.user_key = actor_user) END',
    ):
        assert line in sql, line


def test_the_role_rule_is_one_stable_function_and_the_binding_calls_it() -> None:
    sql = upgrade_sql()
    assert re.search(
        r'CREATE FUNCTION op_share_role\(wanted_share bigint, wanted_user bigint\) RETURNS text\s+'
        r'LANGUAGE sql STABLE SET search_path = public, pg_temp',
        sql,
    )
    assert 'op_share_role(ref_key, actor_user) IS NOT NULL' in sql
    assert sql.count('CREATE FUNCTION op_share_role') == 1
    assert sql.count('op_library_owner_active(') >= 4


def test_the_limits_and_the_tombstone_cleanup_are_triggers() -> None:
    sql = upgrade_sql()
    assert 'CREATE TRIGGER user_group_members_limit BEFORE INSERT ON user_group_members' in sql
    assert '>= 200 THEN' in sql
    assert 'CREATE TRIGGER share_link_photos_limit BEFORE INSERT ON share_link_photos' in sql
    assert '>= 2000 THEN' in sql
    assert (
        'CREATE TRIGGER users_share_forget AFTER UPDATE OF state ON users FOR EACH ROW WHEN '
        "(NEW.state = 'deleted' AND OLD.state IS DISTINCT FROM 'deleted')"
    ) in sql


def test_the_audit_kinds_are_widened_by_the_thirteen_and_the_downgrade_restores_the_old_list() -> (
    None
):
    up = [s for s in statements(upgrade_sql()) if 'ck_audit_events_kind' in s]
    assert len(up) == 2
    for kind in THIRTEEN_KINDS:
        assert f"'{kind}'" in up[1]
    assert "'device_forgotten', 'share_granted'" in up[1]
    down = [s for s in statements(downgrade_sql()) if 'ck_audit_events_kind' in s]
    assert len(down) == 2
    assert down[1].endswith('NOT VALID;')
    assert not any(kind in down[1] for kind in THIRTEEN_KINDS)
    assert "'device_forgotten'" in down[1]


def test_the_downgrade_restores_the_old_binding_and_drops_the_tables_in_reverse_order() -> None:
    sql = downgrade_sql()
    assert (
        'CREATE FUNCTION op_bind_scope(scope text, pid uuid, actor_kind text, actor_user bigint)'
        in sql
    )
    assert 'DROP FUNCTION op_bind_scope(text, uuid, text, bigint, text);' in sql
    assert 'REVOKE EXECUTE ON FUNCTION op_bind_scope(text, uuid, text, bigint) FROM PUBLIC;' in sql
    dropped = re.findall(r'^DROP TABLE (\w+);', sql, flags=re.M)
    assert dropped == list(reversed(CREATION_ORDER))
    assert sql.rindex('DROP FUNCTION') < sql.index('DROP TABLE')
    assert sql.index('DROP TRIGGER users_share_forget') < sql.index(
        'DROP FUNCTION op_share_forget_user()'
    )
