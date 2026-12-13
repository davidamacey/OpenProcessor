"""Revision 0093_outbound_fallback_check with no database: the check of a burned copy's fallback is made again so a
missing method no longer passes it, the downgrade puts the old expression back, and the model carries the new one.

Pending the wave run: ``tests/db/test_migration_0082.py`` (a copy with a fallback and no method is refused) and
``tests/db/test_migrations.py`` (one head, upgrade, downgrade) on a PostgreSQL 18.
"""

from __future__ import annotations

import importlib
import io
import re
from functools import cache
from pathlib import Path

from _schema_head import HEAD  # tests/db is put on the path by tests/storage/conftest.py
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import CheckConstraint

from src.db.base import Base
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0093_outbound_fallback_check'
VERSIONS = Path('src/db/migrations/versions')
FALLBACKS = (
    "'codec_not_h264', 'profile_unsupported', 'interlaced', 'variable_frame_rate', 'rotated', 'edit_list', "
    "'parameter_change', 'open_gop', 'dirty_majority', 'join_check_failed'"
)


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    return ' '.join(buffer.getvalue().split())


@cache
def upgrade_sql() -> str:
    return _render('upgrade')


@cache
def downgrade_sql() -> str:
    return _render('downgrade')


def test_the_revision_chains_on_0092_and_a_later_one_may_follow() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0093_outbound_fallback_check' != HEAD
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0092_box_state_text_key'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    assert code_head() == HEAD


def test_the_check_is_made_again_and_validated_with_a_method_that_may_be_missing() -> None:
    up = upgrade_sql()
    assert 'ALTER TABLE outbound_copies DROP CONSTRAINT IF EXISTS ck_outbound_copies_fallback' in up
    assert (
        'ALTER TABLE outbound_copies ADD CONSTRAINT ck_outbound_copies_fallback CHECK '
        f"(fallback IS NULL OR (method IS NOT DISTINCT FROM 'full' AND fallback IN ({FALLBACKS}))) NOT VALID"
    ) in up
    assert up.index('ADD CONSTRAINT') < up.index('VALIDATE CONSTRAINT ck_outbound_copies_fallback')


def test_the_downgrade_puts_the_revision_0082_expression_back() -> None:
    assert (
        f"CHECK (fallback IS NULL OR (method = 'full' AND fallback IN ({FALLBACKS})))"
        in downgrade_sql()
    )


def test_the_model_check_is_the_new_expression() -> None:
    checks = {
        c.name: str(c.sqltext)
        for c in Base.metadata.tables['outbound_copies'].constraints
        if isinstance(c, CheckConstraint) and c.name == 'ck_outbound_copies_fallback'
    }
    assert checks == {
        'ck_outbound_copies_fallback': (
            f"fallback IS NULL OR (method IS NOT DISTINCT FROM 'full' AND fallback IN ({FALLBACKS}))"
        )
    }
