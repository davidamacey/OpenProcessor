"""check_migration_safety.py: an unreleased migration that locks a live table or drops something needs a reason."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_migration_safety as guard
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo

TIMEOUT = '    op.execute("SET LOCAL lock_timeout = \'5s\'")\n'


def revision(body: str, *, before: str = '', timeout: str = TIMEOUT) -> str:
    return (
        f'from alembic import op\n\n{before}\ndef upgrade() -> None:\n{timeout}    {body}\n\n\n'
        "def downgrade() -> None:\n    op.execute('DROP TABLE items')\n"
    )


def found(repo: ScratchRepo, source: str, released: str = '0001_a abc\n') -> dict[str, int]:
    repo.write('src/db/migrations/released_revisions.txt', released)
    repo.write('src/db/migrations/versions/0002_b.py', source)
    findings, broken = guard.scan(repo.root)
    assert not broken
    return {key.removeprefix('0002_b::'): count for key, count in findings.items()}


@pytest.mark.parametrize(
    ('body', 'rule'),
    [
        ("op.execute('CREATE INDEX ix_a ON items (a)')", 'index'),
        ("op.execute(f'CREATE UNIQUE INDEX ix_a ON {TABLE} (a)')", 'index'),
        ("op.create_index('ix_a', 'items', ['a'])", 'index'),
        ("op.execute('ALTER TABLE items DROP COLUMN a')", 'drop'),
        ("op.execute('DROP TABLE IF EXISTS items')", 'drop'),
        ("op.drop_column('items', 'a')", 'drop'),
        ("op.execute('ALTER TABLE items RENAME COLUMN a TO b')", 'rename'),
        ("op.execute('ALTER TABLE items ADD COLUMN a int NOT NULL')", 'not-null'),
        ("op.execute('ALTER TABLE items ALTER COLUMN a SET NOT NULL')", 'not-null'),
        ("op.execute('ALTER TABLE items ALTER COLUMN a TYPE bigint')", 'not-null'),
        ("op.execute('ALTER TABLE items ADD CONSTRAINT ck CHECK (a > 0)')", 'constraint'),
    ],
)
def test_a_risky_operation_is_found(scratch_repo: ScratchRepo, body: str, rule: str) -> None:
    assert found(scratch_repo, revision(body)) == {rule: 1}


@pytest.mark.parametrize(
    'body',
    [
        "op.execute('CREATE INDEX CONCURRENTLY ix_a ON items (a)')",
        "op.create_index('ix_a', 'items', ['a'], postgresql_concurrently=True)",
        "op.execute('ALTER TABLE items ADD COLUMN a int NOT NULL DEFAULT 0, ADD COLUMN b text')",
        "op.execute('ALTER TABLE items ADD CONSTRAINT ck CHECK (a > 0) NOT VALID')",
        "op.execute('CREATE TABLE made (a int); CREATE INDEX ix_a ON made (a)')",
        '"""Says DROP TABLE items, runs nothing."""',
    ],
)
def test_a_safe_form_and_the_downgrade_pass(scratch_repo: ScratchRepo, body: str) -> None:
    assert found(scratch_repo, revision(body)) == {}


def test_altering_a_live_table_without_a_lock_timeout_is_found(scratch_repo: ScratchRepo) -> None:
    source = revision("op.execute('ALTER TABLE items ADD COLUMN a int')", timeout='')
    assert found(scratch_repo, source) == {'no-lock-timeout': 1}


def test_the_package_of_a_revision_is_read_without_what_only_its_downgrade_uses(
    scratch_repo: ScratchRepo,
) -> None:
    scratch_repo.write(
        'src/db/migrations/schema_0002/changes.py',
        "UP = 'ALTER TABLE items DROP COLUMN a'\nBACK = 'ALTER TABLE items DROP COLUMN b'\n",
    )
    source = (
        'from src.db.migrations.schema_0002 import changes\n\ndef upgrade():\n'
        f'{TIMEOUT}    op.execute(changes.UP)\n\ndef downgrade():\n    op.execute(changes.BACK)\n'
    )
    assert found(scratch_repo, source) == {'drop': 1}


def test_a_released_revision_is_frozen_and_not_judged(scratch_repo: ScratchRepo) -> None:
    source = revision("op.drop_table('items')")
    assert found(scratch_repo, source, released='# list\n0002_b abc\n') == {}


def test_a_new_finding_fails_and_a_recorded_one_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    found(scratch_repo, revision("op.drop_table('items')"))
    args = ['--root', str(scratch_repo.root), '--baseline']
    assert guard.main([*args, str(baseline_file(''))]) == 1
    assert guard.main([*args, str(baseline_file('0002_b::drop\t1\tnothing reads it\n'))]) == 0


def test_no_revision_at_all_fails(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('src/db/migrations/released_revisions.txt', '')
    assert guard.scan(scratch_repo.root)[1] == ['src/db/migrations/versions']
