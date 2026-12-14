"""The Rust database tests load ``head.sql`` and nothing else, so the dump must be at the schema head.

Offline: reads the dump's first line only. A migration without a regenerated dump fails here at once,
not as a Rust test that ran against an older schema.
"""

from __future__ import annotations

import sys
from pathlib import Path

import dump_schema
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _schema_head import HEAD


REGENERATE = (
    'regenerate the dump from a migrated database: '
    'python3 scripts/codegen/dump_schema.py --compose-project <harness project>'
)


def dump_problem(dump: Path, head: str) -> str | None:
    """Why the dump is not at ``head``, or None when it is."""
    if not dump.is_file():
        return f'{dump} is missing; {REGENERATE}'
    with dump.open(encoding='utf-8') as handle:
        first = handle.readline().rstrip('\n')
    want = f'{dump_schema.REVISION_PREFIX}{head}'
    if first != want:
        return f'{dump} starts with {first!r}, the schema head is {head!r}; {REGENERATE}'
    return None


def test_the_dump_file_exists() -> None:
    assert dump_schema.DEFAULT_OUT.is_file(), REGENERATE


def test_the_dump_is_at_the_schema_head() -> None:
    assert dump_problem(dump_schema.DEFAULT_OUT, HEAD) is None


def test_a_newer_head_than_the_dump_is_refused() -> None:
    problem = dump_problem(dump_schema.DEFAULT_OUT, '9999_a_future_migration')
    assert problem is not None
    assert 'dump_schema.py' in problem


def test_a_missing_dump_is_refused(tmp_path: Path) -> None:
    problem = dump_problem(tmp_path / 'head.sql', HEAD)
    assert problem is not None
    assert 'missing' in problem


@pytest.mark.parametrize('first', ['', '-- alembic revision: ', 'SET x = 1;'])
def test_a_dump_without_a_revision_line_is_refused(tmp_path: Path, first: str) -> None:
    dump = tmp_path / 'head.sql'
    dump.write_text(first + '\nSELECT 1;\n', encoding='utf-8')
    assert dump_problem(dump, HEAD) is not None
