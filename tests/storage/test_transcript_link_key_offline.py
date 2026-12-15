"""Revision 0070_transcript_link_key rendered to SQL with no database: ``deployment_settings`` accepts the key of the
OpenTranscribe link, the model and the schema snapshot hold the same list, and the downgrade puts the 0060 list back
after deleting the derived row. A server's answer is in ``tests/db/test_transcript_link_key_migration.py`` (pending
the wave run)."""

from __future__ import annotations

import importlib
import io
import re
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.operations import Operations

from src.db.migrations.schema_0060 import apply as apply_0060
from src.db.migrations.schema_0070 import apply
from src.db.models.projects import DEPLOYMENT_SETTING_KEYS
from src.services.library.video.transcript_link import LINK_KEY


MODULE = 'src.db.migrations.versions.0070_transcript_link_key'
HEAD_SQL = Path(__file__).resolve().parents[2] / 'engine/crates/op_db/schema/head.sql'


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


def test_the_revision_follows_the_fenced_near_folds_body() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0070_transcript_link_key'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0069_near_folds_fence'


def test_the_key_is_the_one_the_sweep_writes() -> None:
    assert apply.KEY_0070 == LINK_KEY


def test_the_model_holds_exactly_the_list_the_revision_makes() -> None:
    assert tuple(DEPLOYMENT_SETTING_KEYS) == apply.KEYS_0070
    assert (*apply_0060.KEYS_0060, 'opentranscribe_link') == apply.KEYS_0070


def test_the_schema_snapshot_holds_the_same_list() -> None:
    text = HEAD_SQL.read_text(encoding='utf-8')
    (found,) = re.findall(
        r'CONSTRAINT ck_deployment_settings_key CHECK \(\(key = ANY \(ARRAY\[(.*?)\]\)\)\)', text
    )
    assert re.findall(r"'([a-z_]+)'::text", found) == list(apply.KEYS_0070)
    # The snapshot follows the head, so it holds 0070 once its revision is 0070 or later.
    (revision,) = re.findall(r'\A-- alembic revision: (\d{4})_', text)
    assert int(revision) >= 70


def test_the_upgrade_swaps_the_check_for_the_wider_list_and_validates_it() -> None:
    up = _render('upgrade')
    assert up.startswith(
        'ALTER TABLE deployment_settings DROP CONSTRAINT ck_deployment_settings_key'
    )
    assert "'opentranscribe_link'" in up
    assert 'NOT VALID' in up
    assert up.rstrip(' ;').endswith('VALIDATE CONSTRAINT ck_deployment_settings_key')


def test_the_downgrade_deletes_the_derived_row_before_the_old_list_comes_back() -> None:
    down = _render('downgrade')
    delete = "DELETE FROM deployment_settings WHERE key = 'opentranscribe_link'"
    assert down.startswith(delete)
    assert down.index(delete) < down.index('ADD CONSTRAINT ck_deployment_settings_key')
    assert "'opentranscribe_link'" not in down.split('ADD CONSTRAINT', 1)[1]
    assert "'triton_model_residency'" in down.split('ADD CONSTRAINT', 1)[1]
