"""Revision 0063_phone_chain_floor rendered to SQL with no database (lane c-pruneck): the column that keeps the floor a
device's chain of acks began under, the model with the same column, and the ack statement that reads it (offline)."""

from __future__ import annotations

import importlib
import io
from typing import TYPE_CHECKING, cast

import _phone_chain_floor_plan as plan  # tests/db is put on the path by tests/storage/conftest.py
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.schema import DefaultClause

from src.db.models.phone import PhoneSyncCheckpoint
from src.db.repos import phone_sync


if TYPE_CHECKING:
    from sqlalchemy import Table

MODULE = 'src.db.migrations.versions.0063_phone_chain_floor'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_the_relist_index_and_the_phone_pairing_follows_it() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0063_phone_chain_floor'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0062_reindex_relist_index'
    following = importlib.import_module('src.db.migrations.versions.0064_phone_pairing')
    assert following.down_revision == module.revision


def test_the_upgrade_adds_a_constant_default_so_no_row_is_rewritten() -> None:
    sql = _render('upgrade')
    assert (
        "ALTER TABLE phone_sync_checkpoints ADD COLUMN IF NOT EXISTS chain_floor xid8 NOT NULL DEFAULT '0'::xid8"
        in sql
    )


def test_the_downgrade_drops_the_column() -> None:
    assert 'ALTER TABLE phone_sync_checkpoints DROP COLUMN chain_floor' in _render('downgrade')


def test_the_model_carries_the_column_last_with_the_same_default() -> None:
    table = cast('Table', PhoneSyncCheckpoint.__table__)
    assert [c.name for c in table.columns][-1:] == list(
        plan.ADDED_COLUMNS['phone_sync_checkpoints']
    )
    column = table.columns['chain_floor']
    assert not column.nullable
    assert isinstance(column.server_default, DefaultClause)
    assert str(column.server_default.arg) == "'0'::xid8"


def test_the_ack_remembers_the_floor_it_read_and_moves_a_checkpoint_under_the_floor_only_for_a_chain_begun_at_it() -> (
    None
):
    sql = phone_sync.S5_UPSERT
    assert sql.count('phone_sync_floors') == 1, 'the floor is read once, as the new row'
    assert 'COALESCE((SELECT f.pruned_below FROM phone_sync_floors f' in sql
    assert 'AND (c.ack_xid >= EXCLUDED.chain_floor OR c.chain_floor >= EXCLUDED.chain_floor)' in sql
    assert 'chain_floor' not in sql.split('DO UPDATE SET')[1].split('WHERE')[0], (
        'an update never moves the chain: it began where it began'
    )


def test_the_restore_settle_clears_the_chain_with_the_ack() -> None:
    assert "chain_floor = '0'::xid8" in phone_sync.SETTLE_CHECKPOINTS
