"""Revision 0091_phone_uploads with no database (plan ``docs/design/phone_async_ingest_plan.md`` section 5.1): the
chain, the table with its columns in order, the policy, the checks, the indexes, the downgrade, and the model and
registries that must match.

The expectations are written in ``tests/db/_phone_uploads_plan.py`` from the plan, never read from the revision. What
needs a server (the SQL running, the policy refusing, the models equal to the migrated schema, the plans of the
statements) is ``tests/db/test_migration_0091.py``, ``tests/db/test_schema_matches_plan.py`` and
``tests/db/test_phone_uploads_plans.py``, pending the wave run.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

import _phone_uploads_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from _schema_head import HEAD
from _storage_render import create_table_columns, create_tables
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.config.queue import TaskQueues
from src.db.base import Base
from src.db.migrations.schema_0049 import changes as changes_0049
from src.db.migrations.schema_0091 import changes
from src.db.models.phone import PhoneUpload
from src.db.schema_check import code_head
from src.db.table_use import TABLE_USE
from src.domain import phone_processing, photo_refresh
from src.services.erasure import catalogue
from src.services.phone import upload_facts


MODULE = 'src.db.migrations.versions.0091_phone_uploads'
VERSIONS = Path('src/db/migrations/versions')


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


@cache
def upgrade_sql() -> str:
    return _render('upgrade')


@cache
def downgrade_sql() -> str:
    return _render('downgrade')


def _flat(sql: str) -> str:
    return ' '.join(sql.split())


def test_the_revision_chains_on_0090_and_a_later_one_may_follow() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0091_phone_uploads'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0090_export_template_kind'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD


def test_the_table_is_created_once_with_the_columns_of_the_plan_in_order() -> None:
    created = create_tables(upgrade_sql())
    assert set(created) == plan.TABLES
    assert create_table_columns(created['phone_uploads']) == list(plan.COLUMNS['phone_uploads'])


def test_the_table_is_project_scoped_with_the_forced_policy() -> None:
    up = upgrade_sql()
    for table, policy in plan.POLICIES:
        assert f'ALTER TABLE {table} ENABLE ROW LEVEL SECURITY' in up
        assert f'ALTER TABLE {table} FORCE ROW LEVEL SECURITY' in up
        assert f'CREATE POLICY {policy} ON {table} FOR ALL' in up
        assert 'project_id uuid NOT NULL' in create_tables(up)[table]


def test_the_identity_key_and_the_content_key_are_what_the_plan_says() -> None:
    up = _flat(upgrade_sql())
    assert 'upload_key bigint GENERATED ALWAYS AS IDENTITY' in up
    assert 'CONSTRAINT pk_phone_uploads PRIMARY KEY (upload_key)' in up
    assert 'CONSTRAINT uq_phone_uploads_content UNIQUE (project_id, content_sha256, role)' in up
    assert (
        'CONSTRAINT fk_phone_uploads_device_key_phone_devices FOREIGN KEY (device_key) '
        'REFERENCES phone_devices(device_key) ON DELETE SET NULL' in up
    )
    assert (
        'CONSTRAINT fk_phone_uploads_project_id_projects FOREIGN KEY (project_id) '
        'REFERENCES projects(id) ON DELETE CASCADE' in up
    )


def test_the_checks_are_named_and_their_lists_are_the_plans() -> None:
    up = _flat(upgrade_sql())
    for name in plan.NAMED_CHECKS:
        assert re.search(rf'CONSTRAINT {name} CHECK', up), name

    def listed(check: str) -> tuple[str, ...]:
        found = re.search(rf'{check} CHECK \([^;]*?IN \(([^)]*)\)', up)
        assert found, check
        return tuple(re.findall(r"'([^']*)'", found.group(1)))

    assert listed('ck_phone_uploads_role') == plan.ROLES
    assert listed('ck_phone_uploads_state') == plan.STATES
    assert 'ck_phone_uploads_content_sha256 CHECK (octet_length(content_sha256) = 32)' in up
    assert "(role = 'original') = (image_id IS NOT NULL)" in up
    assert "(role <> 'original') = (of_image_id IS NOT NULL)" in up
    assert "state <> 'waiting' OR role <> 'original'" in up
    assert "state <> 'failed' OR last_error_code IS NOT NULL" in up
    assert 'crashes >= 0 AND crashes <= 3' in up


def test_the_indexes_are_the_plans_and_each_partial_one_has_its_predicate() -> None:
    up = _flat(upgrade_sql())
    for name in (plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES) - {'uq_phone_uploads_original_id'}:
        assert re.search(rf'CREATE INDEX IF NOT EXISTS {name} ON phone_uploads', up), name
    assert (
        'CREATE UNIQUE INDEX IF NOT EXISTS uq_phone_uploads_original_id ON phone_uploads '
        "(project_id, image_id) WHERE role = 'original'"
    ) in up
    assert (
        'ix_phone_uploads_due ON phone_uploads (project_id, due_at, upload_key) '
        "WHERE state = 'queued'"
    ) in up
    assert (
        "ix_phone_uploads_waiting ON phone_uploads (project_id, of_image_id) WHERE state = 'waiting'"
    ) in up
    assert (
        'ix_phone_uploads_device ON phone_uploads (project_id, device_key, state, updated_at DESC)'
    ) in up
    assert (
        "ix_phone_uploads_processing ON phone_uploads (project_id, job_id) WHERE state = 'processing'"
    ) in up
    assert (
        'ix_phone_uploads_device_key ON phone_uploads (device_key) WHERE device_key IS NOT NULL'
    ) in up


def test_the_table_is_made_only_when_missing_so_the_installed_catch_up_may_replay_it() -> None:
    # offline the catalogue cannot be asked, so the statements are all there; the guard is the source's
    source = Path('src/db/migrations/schema_0091/apply.py').read_text()
    assert 'to_regclass' in source
    assert upgrade_sql().count('CREATE TABLE phone_uploads (') == 1


def test_the_downgrade_drops_the_table_with_its_indexes_and_policy() -> None:
    assert 'DROP TABLE IF EXISTS phone_uploads' in downgrade_sql()


def test_the_model_has_the_same_columns_checks_and_indexes() -> None:
    table = Base.metadata.tables['phone_uploads']
    assert [c.name for c in table.columns] == list(plan.COLUMNS['phone_uploads'])
    assert table.c.upload_key.identity is not None
    assert table.c.upload_key.identity.always
    names = {c.name for c in table.constraints}
    assert names >= plan.NAMED_CHECKS
    assert names >= plan.UNIQUE_CONSTRAINTS
    assert {i.name for i in table.indexes} == plan.PARTIAL_INDEXES | plan.PLAIN_INDEXES
    assert {c.name for c in table.columns if not c.nullable} >= {
        'project_id',
        'role',
        'content_sha256',
        'imohash',
        'size_bytes',
        'kept_key',
        'state',
    }
    assert PhoneUpload.__tablename__ in plan.TABLES


def test_the_roles_and_states_of_the_model_are_the_plans_and_the_uploads_own() -> None:
    assert phone_processing.UPLOAD_ROLES == plan.ROLES == upload_facts.ROLES
    assert phone_processing.UPLOAD_STATES == plan.STATES


def test_the_registries_know_the_table() -> None:
    assert 'phone_uploads' in TABLE_USE
    assert 'phone_uploads' in catalogue.tables()
    assert 'phone_uploads' in photo_refresh.REFRESH_POLICY


def _queue_list(sql: str) -> tuple[str, ...]:
    found = re.search(
        r'ADD CONSTRAINT ck_queue_controls_queue CHECK \(queue IN \(([^)]*)\)\)', _flat(sql)
    )
    assert found, sql
    return tuple(re.findall(r"'([a-z_]+)'", found.group(1)))


def test_the_queue_list_gains_phone_ingest_and_nothing_else_and_is_validated() -> None:
    up = upgrade_sql()
    assert _queue_list(up)[-1] == 'phone_ingest'
    assert _queue_list(up)[:-1] == changes_0049.QUEUE_NAMES_0049
    assert _queue_list(up) == changes.QUEUE_NAMES_0091 == TaskQueues.ALL
    assert 'VALIDATE CONSTRAINT ck_queue_controls_queue' in up


def test_the_downgrade_deletes_a_row_of_the_queue_restores_the_list_then_drops_the_table() -> None:
    down = _flat(downgrade_sql())
    delete = down.index("DELETE FROM queue_controls WHERE queue = 'phone_ingest'")
    assert delete < down.index('DROP CONSTRAINT ck_queue_controls_queue')
    assert down.index('VALIDATE CONSTRAINT ck_queue_controls_queue') < down.index(
        'DROP TABLE IF EXISTS phone_uploads'
    )
    assert _queue_list(downgrade_sql()) == changes_0049.QUEUE_NAMES_0049
