"""The db tier's runner (``scripts/test/db_tier.sh``) with a stub in place of Python: its commands and exit code."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'test' / 'db_tier.sh'

# `tiers.py marker NAME` prints NAME; a pytest run logs its arguments and exits with $DB_RC or $EVENTS_RC.
PYTHON = """#!/bin/bash
if [[ $1 == scripts/test/tiers.py ]]; then echo "$3"; exit 0; fi
if [[ " $* " == *" py-db-events "* ]]; then part=events rc=$EVENTS_RC; else part=db rc=$DB_RC; fi
printf '%s\\n' "$@" >"$PWD/$part.args"
echo "$part ran"
exit "$rc"
"""


def _run(
    tmp_path: Path, *args: str, db: int = 0, events: int = 0
) -> tuple[subprocess.CompletedProcess[str], Path]:
    root = tmp_path / 'repo'
    (root / 'scripts/test').mkdir(parents=True)
    shutil.copy2(SCRIPT, root / 'scripts/test/db_tier.sh')
    python = root / '.venv/bin/python'
    python.parent.mkdir(parents=True)
    python.write_text(PYTHON)
    python.chmod(0o755)
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    done = subprocess.run(
        ['bash', str(root / 'scripts/test/db_tier.sh'), *args],
        cwd=tmp_path,
        env={
            'PATH': '/usr/bin:/bin',
            'DB_RC': str(db),
            'EVENTS_RC': str(events),
            'OP_TEST_SEED_SERVER_URL': 'postgresql://none',
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return done, root


def test_both_parts_run_and_no_option_value_reads_as_a_path_to_run(tmp_path: Path) -> None:
    listed = tmp_path / 'list.txt'
    listed.write_text('tests/db/test_x.py\n')
    done, root = _run(tmp_path, '--workers', '3', '--files', str(listed))
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ['db ran', 'events ran']
    for part in ('db', 'events'):
        args = (root / f'{part}.args').read_text().splitlines()
        assert f'--db-files={listed}' in args
        assert f'--rootdir={root}' in args
        # pytest takes a separate path for a place to run and moves its root folder to the common parent
        assert [arg for arg in args if '/' in arg and not arg.startswith('-')] == ['tests/']


@pytest.mark.parametrize(
    ('db', 'events', 'listed', 'expected'),
    [
        (1, 0, False, 1),
        (0, 1, False, 1),
        (5, 0, False, 5),
        (0, 5, False, 5),
        (0, 5, True, 0),
        (5, 0, True, 0),
        (5, 5, True, 5),
        (5, 1, True, 1),
        (1, 5, True, 1),
    ],
)
def test_a_red_part_is_red_and_an_empty_part_is_green_only_for_a_list(
    tmp_path: Path, db: int, events: int, listed: bool, expected: int
) -> None:
    (tmp_path / 'list.txt').write_text('tests/db/test_x.py\n')
    args = ('--files', str(tmp_path / 'list.txt')) if listed else ()
    done, _ = _run(tmp_path, *args, db=db, events=events)
    assert done.returncode == expected, done.stdout + done.stderr
