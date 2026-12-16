"""Plan 28, card I1 follow-up: the .env value lookups start no process.

``read_env_var`` and ``_read_env_file`` replaced one ``awk`` per read. Each test runs the helper next to the awk
program it replaced, on the same input, so it proves equality and not a hand-written expectation.
"""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING

import pytest
from test_shell_builtin_helpers import bash, counting_path


if TYPE_CHECKING:
    from pathlib import Path

AWK_LAST = (
    """awk -v k="$k" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k """
    """{ v = substr($0, i + 1); f = 1 } END { if (f) print v; exit !f }'"""
)
KEYS = ['A', 'AB', 'A_B', 'EMPTY', 'EQ', 'DUP', 'CR', 'TAIL', 'MISSING', 'COMMENTED', 'Z']
FIRST = 'A=1\nAB=2\nA_B=3\nEMPTY=\nEQ=x=y=z\nDUP=old\n# COMMENTED=no\nCR=win\r\nDUP=new\n=novalue\nNOEQ\nTAIL=last'
SECOND = 'Z=from-second\nDUP=second-wins\n'


@pytest.mark.parametrize(
    ('first', 'second'),
    [(FIRST, None), (FIRST, SECOND), ('', SECOND), (FIRST, ''), ('A=1', 'A=2\n')],
)
def test_env_last_value_answers_like_the_awk_lookup(
    tmp_path: Path, first: str, second: str | None
) -> None:
    one = tmp_path / 'one.env'
    one.write_bytes(first.encode())
    files = [one]
    if second is not None:
        two = tmp_path / 'two.env'
        two.write_bytes(second.encode())
        files.append(two)
    quoted = ' '.join(shlex.quote(str(f)) for f in files)
    script = f"""
        for k in {' '.join(KEYS)}; do
            old="$({AWK_LAST} {quoted})"; old_rc=$?
            new="$(_env_last_value "$k" {quoted})"; new_rc=$?
            printf '%s|%s|%s|%s|%s\\n' "$k" "$old_rc" "${{old//$'\\r'/<CR>}}" "$new_rc" "${{new//$'\\r'/<CR>}}"
        done
    """
    out = bash(script, tmp_path)
    assert out.returncode == 0, out.stderr
    rows = [r.split('|') for r in out.stdout.rstrip('\n').split('\n')]
    assert len(rows) == len(KEYS)
    for key, old_rc, old, new_rc, new in rows:
        assert (new_rc, new) == (old_rc, old), f'{key}: awk {old!r}, built-in {new!r}'


def test_read_env_var_reads_managed_env_under_env(tmp_path: Path) -> None:
    inst = tmp_path / 'inst'
    (inst / '.install').mkdir(parents=True)
    (inst / '.env').write_text('A=person\nB=only-env\n')
    (inst / '.install' / 'managed.env').write_text('A=computed\nC=only-managed')
    script = f"""
        for k in A B C D; do
            printf '%s=' "$k"; read_env_var {shlex.quote(str(inst / '.env'))} "$k" || echo "rc$?"
        done
    """
    out = bash(script, tmp_path)
    assert out.stdout.split() == ['A=person', 'B=only-env', 'C=only-managed', 'D=rc1'], out.stderr


def test_reading_env_values_starts_no_awk(tmp_path: Path) -> None:
    inst = tmp_path / 'inst'
    (inst / '.install').mkdir(parents=True)
    (inst / '.env').write_text(FIRST)
    (inst / '.install' / 'managed.env').write_text(SECOND)
    path, log = counting_path(tmp_path, 'awk')
    script = f"""
        for k in A DUP Z MISSING; do
            read_env_var {shlex.quote(str(inst / '.env'))} "$k" > /dev/null || true
            _read_env_file {shlex.quote(str(inst / '.env'))} "$k" > /dev/null || true
        done
    """
    out = bash(script, tmp_path, path=path)
    assert out.returncode == 0, out.stderr
    assert log.read_text() == ''
