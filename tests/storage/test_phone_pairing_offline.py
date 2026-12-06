"""Revision 0064_phone_pairing rendered to SQL with no database (lane c-pwsignin): the pairing columns of the phone
connect codes, their two checks, the audit kinds, and the model with the same facts. That the checks accept and
refuse the right rows is in ``tests/phone/test_device_pairing.py`` (``-m db``, pending the wave run)."""

from __future__ import annotations

import importlib
import io
from typing import TYPE_CHECKING, cast

import _phone_pairing_plan as plan
from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.models.phone import PhoneConnectCode
from src.domain import access


if TYPE_CHECKING:
    from sqlalchemy import Table

MODULE = 'src.db.migrations.versions.0064_phone_pairing'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_the_chain_floor_and_is_the_head() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0064_phone_pairing'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0063_phone_chain_floor'
    following = importlib.import_module('src.db.migrations.versions.0065_near_folds_key_probe')
    assert following.down_revision == module.revision


def test_the_upgrade_adds_the_pairing_columns_and_frees_the_device_columns() -> None:
    sql = _render('upgrade')
    for column in plan.ADDED_COLUMNS['phone_connect_codes']:
        kind = 'uuid' if column == 'pairing_id' else 'timestamptz'
        assert f'ADD COLUMN IF NOT EXISTS {column} {kind} NULL' in sql, column
    for column in plan.NOW_NULLABLE['phone_connect_codes']:
        assert f'ALTER COLUMN {column} DROP NOT NULL' in sql, column
    assert 'ADD CONSTRAINT uq_phone_connect_codes_pairing_id UNIQUE (pairing_id)' in sql
    for check in plan.NAMED_CHECKS:
        assert f'ADD CONSTRAINT {check} CHECK' in sql, check
    assert 'DEFAULT' not in sql


def test_a_browser_path_code_must_stay_whole_and_a_pairing_gets_its_device_with_its_claim() -> None:
    sql = _render('upgrade')
    assert (
        '(pairing_id IS NULL AND device_name IS NOT NULL AND platform IS NOT NULL AND challenge IS NOT NULL '
        'AND state IS NOT NULL AND claimed_at IS NULL'
    ) in sql
    for column in ('device_name', 'platform', 'challenge'):
        assert f'(claimed_at IS NULL) = ({column} IS NULL)' in sql
    assert '(approved_at IS NULL OR denied_at IS NULL)' in sql
    assert '(claimed_at IS NOT NULL OR (approved_at IS NULL AND denied_at IS NULL))' in sql


def test_the_audit_list_gains_the_two_pairing_kinds_and_the_downgrade_drops_them() -> None:
    assert set(plan.AUDIT_KINDS) <= set(access.AUDIT_KINDS)
    up = _render('upgrade')
    down = _render('downgrade')
    for kind in plan.AUDIT_KINDS:
        assert f"'{kind}'" in up
        assert f"'{kind}'" not in down
    assert 'NOT VALID' in down


def test_the_downgrade_deletes_pairings_before_it_restores_not_null() -> None:
    down = _render('downgrade')
    delete = down.index('DELETE FROM phone_connect_codes WHERE pairing_id IS NOT NULL')
    assert delete < down.index('ALTER COLUMN device_name SET NOT NULL')
    for column in plan.ADDED_COLUMNS['phone_connect_codes']:
        assert f'DROP COLUMN {column}' in down


def test_the_model_carries_the_columns_and_constraints() -> None:
    table = cast('Table', PhoneConnectCode.__table__)
    for column in (
        *plan.ADDED_COLUMNS['phone_connect_codes'],
        *plan.NOW_NULLABLE['phone_connect_codes'],
    ):
        assert table.columns[column].nullable, column
    names = {c.name for c in table.constraints}
    assert names >= plan.NAMED_CHECKS
    assert table.columns['pairing_id'].unique
