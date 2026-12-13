"""Revision 0081_plate_lookalike_keys rendered to SQL with no database (plan 15 section 4.6): the function and its
twin of ``lookalike_key``, the migration role's grants, the expression index, the refresh of the copies and the
downgrade that rebuilds them from the strict folds.

What only a server can answer (the twin equal to ``lookalike_key`` on every input, the refresh leaving ``box_state``
untouched, the index in the plan as the application role, the downgrade exact) is
``tests/db/test_migration_0081.py``, pending the wave run.
"""

from __future__ import annotations

import importlib
import io
import re
from pathlib import Path

from _live_txt_sql import live_statements
from _schema_head import HEAD
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from scripts.db import migrate
from src.config.library_plates import PLATE_LOOKALIKES
from src.db import roles
from src.db.schema_check import code_head


MODULE = 'src.db.migrations.versions.0081_plate_lookalike_keys'
VERSIONS = Path('src/db/migrations/versions')


def _render(name: str) -> str:
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': buffer}
    )
    with Operations.context(context):
        getattr(importlib.import_module(MODULE), name)()
    # the script renderer doubles a percent sign for the DBAPI
    return ' '.join(buffer.getvalue().replace('%%', '%').split())


def test_the_revision_chains_on_0080_and_the_head_is_its_descendant() -> None:
    module = importlib.import_module(MODULE)
    assert module.revision == '0081_plate_lookalike_keys'
    assert len(module.revision) <= 32, 'alembic_version.version_num is VARCHAR(32)'
    assert module.down_revision == '0080_video_track_vectors'
    named = {
        m.group(1)
        for f in VERSIONS.glob('*.py')
        if (m := re.search(r"^revision = '(\w+)'", f.read_text(), flags=re.M))
    }
    assert module.down_revision in named
    script = ScriptDirectory.from_config(migrate.alembic_config())
    assert module.revision in {r.revision for r in script.walk_revisions()}
    assert code_head() == HEAD
    assert script.get_heads() == [HEAD]


def test_the_file_holds_the_function_and_its_map_is_the_python_map() -> None:
    body = next(
        s
        for s in live_statements('functions')
        if s.startswith('CREATE OR REPLACE FUNCTION txt.lookalike_key(')
    )
    assert 'IMMUTABLE' in body
    assert 'STRICT' in body
    assert 'PARALLEL SAFE' in body
    assert 'SECURITY DEFINER' not in body
    found = re.search(r"translate\(\w+, '(\w+)', '(\w+)'\)", body)
    assert found, body
    source, target = found.groups()
    assert len(source) == len(target)
    assert dict(zip(source, target, strict=True)) == PLATE_LOOKALIKES


def test_the_revision_runs_the_text_of_the_live_file() -> None:
    """0081 carries the function as a literal (a revision reads no live file); the live file must say the same."""
    from src.db.migrations.schema_0081 import changes

    wanted = changes.FUNCTION_STATEMENTS
    in_file = [
        s
        for s in live_statements('functions')
        if s.startswith(('SET ROLE', 'RESET ROLE'))
        or s.split('\n', 1)[0].startswith(
            (
                'CREATE OR REPLACE FUNCTION txt.lookalike_key(',
                'REVOKE ALL ON FUNCTION txt.lookalike_key(',
            )
        )
    ]
    assert list(wanted) == in_file


def test_the_function_is_in_the_role_list_and_revoked_from_public() -> None:
    assert 'lookalike_key(text)' in roles.TEXT_FUNCTIONS
    assert any(
        s.startswith('REVOKE ALL ON FUNCTION txt.lookalike_key(text) FROM PUBLIC')
        for s in live_statements('functions')
    )


def test_the_upgrade_makes_the_function_as_the_owner_of_the_copies_and_grants_the_migration_role() -> (
    None
):
    up = _render('upgrade')
    assert up.startswith("SET LOCAL lock_timeout = '60s'; SET ROLE op_text_owner")
    assert up.count('CREATE OR REPLACE FUNCTION') == 1
    assert 'CREATE OR REPLACE FUNCTION txt.lookalike_key(q_text text)' in up
    grant = up.index(
        'GRANT EXECUTE ON FUNCTION txt.lookalike_key(text), txt.deletion_keys(text, integer)'
    )
    assert up.index('SET ROLE op_text_owner') < up.index('CREATE OR REPLACE FUNCTION') < grant
    assert 'TO %I' in up[grant : grant + 200]
    assert 'session_user' in up[grant : grant + 300]
    assert up.index('RESET ROLE') > grant


def test_the_expression_index_is_built_without_blocking_writes_and_leads_with_the_project() -> None:
    up = _render('upgrade')
    assert (
        'CREATE INDEX CONCURRENTLY ix_box_state_text_key ON box_state '
        '(project_id, txt.lookalike_key(text_fold)) WHERE text_fold IS NOT NULL'
    ) in up
    assert 'DROP INDEX CONCURRENTLY IF EXISTS ix_box_state_text_key' in up


def test_the_refresh_turns_the_copies_into_keys_in_chunks_and_never_reads_box_state() -> None:
    up = _render('upgrade')
    refresh = up[up.index('DO $$ DECLARE v_rounds') :]
    assert 'UPDATE txt.item_box_text AS t SET folds = txt.lookalike_key(t.folds)' in refresh
    assert 'del_keys = txt.deletion_keys(txt.lookalike_key(t.folds), 2)' in refresh
    assert 'WHERE i.item_key > v_last ORDER BY i.item_key LIMIT 5000' in refresh
    assert 'COMMIT' in refresh
    assert 'IS DISTINCT FROM txt.lookalike_key(t.folds)' in refresh
    assert 'box_state' not in refresh.replace('ix_box_state', '')
    started = up.index('DO $$ DECLARE v_rounds')
    assert up.rfind('SET ROLE op_text_owner', 0, started) > up.index('CREATE INDEX CONCURRENTLY')


def test_the_downgrade_rebuilds_the_copies_from_the_strict_folds_then_drops_the_index_and_the_function() -> (
    None
):
    down = _render('downgrade')
    assert 'GRANT UPDATE ON txt.item_box_text TO %I' in down
    assert "string_agg(b.text_fold, ' ' ORDER BY b.box_id)" in down
    assert 'FROM box_state AS b' in down
    assert 'REVOKE UPDATE ON txt.item_box_text FROM %I' in down
    rebuild = down.index('FROM box_state AS b')
    assert (
        down.index('GRANT UPDATE ON txt.item_box_text')
        < rebuild
        < down.index('REVOKE UPDATE ON txt.item_box_text')
        < down.index('DROP INDEX CONCURRENTLY IF EXISTS ix_box_state_text_key')
        < down.index('DROP FUNCTION IF EXISTS txt.lookalike_key(text)')
    )
    assert 'UPDATE box_state' not in down
