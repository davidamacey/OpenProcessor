"""Revision 0058_identity_text_library rendered to SQL with no database (plate reading plan, lane L18-B1): the
three closed lists, the deletion keys of the text copies, the share switch, and the models that carry the same
lists and columns. What only a server can answer is in ``tests/db/test_identity_text_library_migration.py``."""

from __future__ import annotations

import importlib
import io
import re
from typing import TYPE_CHECKING, cast

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.schema import DefaultClause

from src.db.migrations.schema_0058 import changes
from src.db.migrations.schema_0058.put_box_text_0057 import PUT_BOX_TEXT_0057
from src.db.migrations.schema_0076 import changes as renamed
from src.db.models.analysis import ANALYSER_KINDS
from src.db.models.boxes import READERS
from src.db.models.region_text import RUN_TRIGGERS
from src.db.models.sharing import AlbumShare, PartnerShare, ShareLink


if TYPE_CHECKING:
    from sqlalchemy import Table

MODULE = 'src.db.migrations.versions.0058_identity_text_library'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return buffer.getvalue()


def _flat(sql: str) -> str:
    return ' '.join(sql.split())


def test_the_revision_follows_the_vector_key_cover_and_is_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0058_identity_text_library'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0057_vector_key_cover'
    following = importlib.import_module('src.db.migrations.versions.0059_identity_text_count')
    assert following.down_revision == module.revision


def test_the_models_hold_exactly_the_lists_the_revision_makes() -> None:
    # revision 0076 renamed the two analyser kinds; the revision's own list is the 0076 old side
    assert changes.ANALYSER_KINDS_0058 == renamed.ANALYSER_KINDS_OLD
    assert tuple(ANALYSER_KINDS[:-4]) == renamed.renamed(
        changes.ANALYSER_KINDS_0058, renamed.KIND_RENAMES
    )
    assert tuple(READERS) == changes.READERS_0058
    assert tuple(RUN_TRIGGERS) == changes.RUN_TRIGGERS_0058


@pytest.mark.parametrize(
    ('table', 'constraint', 'value'),
    [
        ('analysers', 'ck_analysers_kind', 'identity_text_boxes'),
        ('analysers', 'ck_analysers_kind', 'identity_text_read'),
        ('box_texts', 'ck_box_texts_reader', 'line_reader'),
        ('region_text_runs', 'ck_region_text_runs_trigger', 'library_pass'),
    ],
)
def test_each_new_value_is_accepted_by_the_upgraded_check_and_refused_by_the_old_one(
    table: str, constraint: str, value: str
) -> None:
    up = _flat(_render('upgrade'))
    down = _flat(_render('downgrade'))
    added = re.search(
        rf'ALTER TABLE {table} ADD CONSTRAINT {constraint} CHECK \(([^;]*?)\) NOT VALID', up
    )
    assert added
    assert f"'{value}'" in added.group(1)
    assert f'ALTER TABLE {table} VALIDATE CONSTRAINT {constraint}' in up
    returned = re.search(
        rf'ALTER TABLE {table} ADD CONSTRAINT {constraint} CHECK \(([^;]*?)\) NOT VALID', down
    )
    assert returned
    assert f"'{value}'" not in returned.group(1)


def test_the_upgrade_orders_the_check_the_lists_the_columns_the_functions_then_outside_a_transaction() -> (
    None
):
    up = _render('upgrade')
    order = [
        up.index("extname = 'fuzzystrmatch'"),
        up.index('ALTER TABLE analysers DROP CONSTRAINT ck_analysers_kind'),
        up.index('ALTER TABLE album_shares ADD COLUMN IF NOT EXISTS include_plate_text'),
        up.index('ALTER TABLE txt.item_box_text ADD COLUMN IF NOT EXISTS del_keys text[]'),
        up.index('CREATE OR REPLACE FUNCTION txt.deletion_keys'),
        up.index('CREATE OR REPLACE FUNCTION txt.near_folds'),
        up.index(
            'COMMIT'
        ),  # the autocommit block starts here: nothing after it needs a transaction
        up.index('UPDATE txt.item_box_text AS t SET del_keys'),
        up.index('DROP INDEX CONCURRENTLY IF EXISTS txt.ix_item_box_text_del_keys'),
        up.index('CREATE INDEX CONCURRENTLY ix_item_box_text_del_keys'),
    ]
    assert order == sorted(order)


def test_the_keys_are_filled_by_primary_key_chunks_that_commit_and_are_counted_first() -> None:
    sql = _flat(changes.backfill_sql(changes.BACKFILL_CHUNK))
    assert 'ceil(count(*) / 5000.0)::integer + 1 INTO v_rounds' in sql, 'the loop is bounded'
    assert 'WHERE i.item_key > v_last ORDER BY i.item_key LIMIT 5000' in sql, (
        'a read of the key in order'
    )
    assert 'AND t.del_keys IS NULL RETURNING' in sql, 'rows that have keys are left as they are'
    assert 'EXIT WHEN v_seen = 0; COMMIT;' in sql
    assert 'txt.deletion_keys(t.folds, 2)' in sql


def test_the_chunk_of_the_backfill_is_the_one_asked_for() -> None:
    sql = _flat(changes.backfill_sql(7))
    assert 'ceil(count(*) / 7.0)::integer + 1 INTO v_rounds' in sql
    assert 'ORDER BY i.item_key LIMIT 7' in sql


def test_the_migration_backfills_in_the_chunk_the_module_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(changes, 'BACKFILL_CHUNK', 7)
    assert 'LIMIT 7' in _flat(_render('upgrade'))


def test_the_index_is_built_after_the_backfill_as_the_owner_of_the_copies() -> None:
    up = _render('upgrade')
    tail = up[up.index('COMMIT') :]
    assert tail.index('SET ROLE op_text_owner') < tail.index('UPDATE txt.item_box_text')
    assert tail.index('RESET ROLE') > tail.index('CREATE INDEX CONCURRENTLY')
    assert "SET lock_timeout = '60s'" in tail
    assert tail.index('SET jit = off') < tail.index('UPDATE txt.item_box_text'), (
        'a call per row, no JIT'
    )
    assert tail.index('RESET jit') > tail.index('CREATE INDEX CONCURRENTLY')
    assert 'USING gin (project_id, del_keys)' in tail


def test_the_share_switch_is_a_false_default_on_the_three_share_tables() -> None:
    up = _flat(_render('upgrade'))
    for table in ('album_shares', 'share_links', 'partner_shares'):
        assert (
            f'ALTER TABLE {table} ADD COLUMN IF NOT EXISTS include_plate_text boolean NOT NULL DEFAULT false'
        ) in up
    for model in (AlbumShare, ShareLink, PartnerShare):
        column = cast('Table', model.__table__).columns['include_plate_text']
        assert not column.nullable
        assert isinstance(column.server_default, DefaultClause)
        assert str(column.server_default.arg) == 'false'


def test_the_downgrade_drops_what_the_upgrade_made_and_puts_the_first_writer_back() -> None:
    down = _flat(_render('downgrade'))
    assert 'DROP FUNCTION IF EXISTS txt.near_folds(text, integer, integer)' in down
    assert 'DROP FUNCTION IF EXISTS txt.deletion_keys(text, integer)' in down
    assert 'ALTER TABLE txt.item_box_text DROP COLUMN IF EXISTS del_keys' in down
    assert 'ALTER TABLE partner_shares DROP COLUMN IF EXISTS include_plate_text' in down
    assert _flat(PUT_BOX_TEXT_0057) in down
    assert 'del_keys' not in _flat(PUT_BOX_TEXT_0057), 'the old writer knows no key column'


def test_the_extension_check_names_the_way_out() -> None:
    sql = changes.EXTENSION_CHECK_SQL
    assert "extname = 'fuzzystrmatch'" in sql
    assert 'db-migrate' in sql


def test_only_the_changed_functions_are_made_again() -> None:
    """``fuzzy_items`` sets a ``pg_trgm`` parameter, which a session that has not loaded the extension may not do
    without the superuser's right, so the revision makes again only what it changed."""
    up = _render('upgrade')
    made = set(re.findall(r'CREATE OR REPLACE FUNCTION txt\.(\w+)\(', up))
    assert made == {'deletion_keys', 'near_folds', 'put_box_text'}
