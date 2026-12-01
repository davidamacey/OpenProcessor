"""Only ``op_bind_scope`` sets the four settings row security reads (chapter 13 INTERFACE section 7, guard).

``op.scope``, ``op.project_id``, ``op.actor_kind`` and ``op.user_key`` decide which rows a transaction
sees and as whom. The database function checks the actor before it sets them; code that set one itself
would skip that check. So no file of ``src/`` outside the migrations names one in a ``set_config`` call
or a ``SET`` statement. The other guards' settings (``op.project_delete``, ``op.erasure_job``) are not
these and stay.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


# Every module under tests/db is in the db tier (tests/fixtures/db_marker_policy.py); this one needs no
# database and also runs with ``-m db`` alone.
pytestmark = pytest.mark.db

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
MIGRATIONS = SRC / 'db' / 'migrations'

_SETTINGS = r'op\.(?:scope|project_id|actor_kind|user_key)\b'
_FORBIDDEN = re.compile(
    rf"set_config\s*\(\s*['\"]{_SETTINGS}|\bSET\s+(?:LOCAL\s+|SESSION\s+)?{_SETTINGS}",
    re.IGNORECASE,
)


def offending_lines(root: Path, skip: Path | None = None) -> list[str]:
    found = []
    for path in sorted(root.rglob('*.py')):
        if skip is not None and path.is_relative_to(skip):
            continue
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            if _FORBIDDEN.search(line):
                found.append(f'{path.relative_to(root.parent)}:{number}: {line.strip()}')
    return found


def test_no_code_outside_the_migrations_sets_a_scope_setting() -> None:
    assert offending_lines(SRC, skip=MIGRATIONS) == []


def test_the_guard_sees_each_form_and_lets_the_other_guards_pass(tmp_path: Path) -> None:
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'bad.py').write_text(
        'A = "SELECT set_config(\'op.scope\', :s, true)"\n'
        'B = "SELECT set_config( \'op.user_key\', :u, true)"\n'
        'C = "SET LOCAL op.actor_kind = \'system\'"\n'
        'D = "set op.project_id = \'x\'"\n'
        'E = "SELECT set_config(\'op.project_delete\', :pid, true)"\n'
        'F = "SELECT set_config(\'op.erasure_job\', :row, true)"\n'
        'G = "SELECT current_setting(\'op.scope\', true)"\n',
        encoding='utf-8',
    )
    lines = offending_lines(src)
    assert [line.split(':')[1] for line in lines] == ['1', '2', '3', '4']
