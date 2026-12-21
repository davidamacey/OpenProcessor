"""The guards parse on a process pool (``_ast_scan.map_files``): a tree large enough to use it still
fails on the planted violation and on the file that cannot be parsed."""

from __future__ import annotations

import functools
import operator
import subprocess
import sys
from typing import TYPE_CHECKING

import check_file_locks
import check_layering
import check_parity_ledger
import check_process_ids
import check_process_state
import check_sql_layer
import check_test_assertions
import check_unreferenced_files
import check_vulture
import pytest


if TYPE_CHECKING:
    from types import ModuleType

    from conftest import ScratchRepo


# the helper sits beside the guards, not in a shared test folder, so it is read through one of them
_ast_scan = check_file_locks._ast_scan


def _fill(repo: ScratchRepo, folder: str) -> None:
    """More files than the pool's threshold, so the scan of ``folder`` runs on workers."""
    for i in range(_ast_scan.MIN_PARALLEL + 8):
        repo.write(f'{folder}/filler_{i:03d}.py', f'VALUE_{i} = {i}\n')


def test_map_files_keeps_the_order_and_the_results_of_a_plain_loop() -> None:
    items = list(range(_ast_scan.MIN_PARALLEL * 3))
    assert _ast_scan.map_files(functools.partial(operator.mul, 3), items) == [3 * i for i in items]


def test_map_files_raises_what_a_worker_raises() -> None:
    items = [1] * _ast_scan.MIN_PARALLEL + [0]
    with pytest.raises(ZeroDivisionError):
        _ast_scan.map_files(functools.partial(operator.floordiv, 1), items)


@pytest.mark.parametrize(
    'source',
    [
        'import fcntl\nfcntl.flock(1, 2)\n',
        # the parser NFKC-normalises identifiers: this ligature spells `flock` to it, so the text
        # prefilter must find it too
        'import fcntl\nfcntl.\ufb02ock(1, 2)\n',
    ],
)
def test_the_text_prefilter_keeps_every_spelling_the_parser_accepts(
    scratch_repo: ScratchRepo, source: str
) -> None:
    scratch_repo.write('src/a.py', source)
    assert check_file_locks.scan(scratch_repo.root) == ({'src/a.py': 1}, [])


@pytest.mark.parametrize(
    ('guard', 'source', 'key'),
    [
        (check_file_locks, 'import filelock\n', 'src/bad.py'),
        (check_layering, 'from src.routers import x\n', 'src/bad.py -> src.routers'),
        (
            check_process_state,
            'import asyncio\nLOCK = asyncio.Lock()\n',
            'src/bad.py (module lock)',
        ),
        (check_sql_layer, 'from sqlalchemy import text\ntext("x")\n', 'src/bad.py (text)'),
    ],
)
def test_a_pooled_scan_reports_the_violation_and_the_unparsable_file(
    scratch_repo: ScratchRepo, guard: ModuleType, source: str, key: str
) -> None:
    folder = 'src/services' if guard is check_layering else 'src/pkg'
    _fill(scratch_repo, folder)
    scratch_repo.write('src/bad.py', source)
    scratch_repo.write('src/broken.py', 'def broken(:\n')
    if guard is check_layering:
        scratch_repo.write('src/services/bad.py', source)
        key = 'src/services/bad.py -> src.routers'
    found, broken = guard.scan(scratch_repo.root)
    assert found == {key: 1}
    assert broken == ['src/broken.py']


def test_a_pooled_process_id_scan_reports_the_hit_and_the_unparsable_file(
    scratch_repo: ScratchRepo,
) -> None:
    _fill(scratch_repo, 'src/pkg')
    scratch_repo.write('src/bad.py', '# W8.2: planted\n')
    scratch_repo.write('src/broken.py', 'def broken(:\n')
    assert check_process_ids.scan(scratch_repo.root) == ({'src/bad.py': 1}, ['src/broken.py'])


def test_a_pooled_resource_scan_reports_the_file_nothing_reaches(scratch_repo: ScratchRepo) -> None:
    _fill(scratch_repo, 'src/pkg')
    scratch_repo.write('scripts/orphan.sh', 'echo hi\n')
    scratch_repo.write('scripts/tool.sh', 'echo hi\n')
    scratch_repo.write('Makefile', 'all:\n\tscripts/tool.sh\n')
    errors = check_unreferenced_files.check(scratch_repo.root, scratch_repo.root / 'none.txt')
    assert [e.partition(':')[0] for e in errors] == ['scripts/orphan.sh']


def test_a_pooled_dead_code_scan_reports_both_passes(scratch_repo: ScratchRepo) -> None:
    _fill(scratch_repo, 'src/pkg')
    for i in range(_ast_scan.MIN_PARALLEL + 8):
        scratch_repo.write(
            f'src/use/use_{i:03d}.py',
            f'from src.pkg.filler_{i:03d} import VALUE_{i}\n\nprint(VALUE_{i})\n',
        )
    scratch_repo.write('src/bad.py', 'def never_called():\n    return 1\n')
    scratch_repo.write(
        'src/facade.py', '__all__ = ["only_listed"]\n\n\ndef only_listed():\n    return 1\n'
    )
    found = check_vulture.findings(scratch_repo.root)
    assert found == {
        'src/bad.py::function never_called': 1,
        'src/facade.py::unreferenced only_listed': 1,
    }


def test_a_pooled_ledger_check_finds_a_replacement_that_is_not_there(
    scratch_repo: ScratchRepo,
) -> None:
    rows = []
    for i in range(_ast_scan.MIN_PARALLEL + 8):
        scratch_repo.write(f'tests/test_{i:03d}.py', 'def test_kept():\n    assert True\n')
        rows.append(f'tests/test_{i:03d}.py::test_gone\tpython: tests/test_{i:03d}.py::test_kept')
    rows.append('tests/test_old.py::test_x\tpython: tests/test_000.py::test_absent')
    scratch_repo.write('tests/parity/ledger/a.tsv', '\n'.join(rows) + '\n')
    _, problems = check_parity_ledger.ledger_problems(scratch_repo.root)
    assert len(problems) == 1
    assert 'no Python test tests/test_000.py::test_absent' in problems[0]


_KINDS = """import os
import sys as unused_alias


class Holder:
    def unused_method(self):
        self.unused_attribute = 1

    @property
    def unused_property(self):
        return os.sep


def unused_function():
    unused_variable = 1
    return 2
    print('unreachable')
"""


def test_the_pooled_vulture_scan_reports_what_the_command_line_reports(
    scratch_repo: ScratchRepo,
) -> None:
    _fill(scratch_repo, 'src/pkg')
    scratch_repo.write('src/kinds.py', _KINDS)
    options = ['src', '--min-confidence', '60']
    command = subprocess.run(
        [sys.executable, '-m', 'vulture', *options],
        cwd=scratch_repo.root,
        capture_output=True,
        text=True,
        check=False,
    )
    pooled = check_vulture._vulture_pool.report(
        scratch_repo.root, [*options, '--config', str(scratch_repo.root / 'pyproject.toml')]
    )
    assert len(pooled) > _ast_scan.MIN_PARALLEL
    assert pooled == command.stdout.splitlines()


def test_the_pooled_vulture_scan_refuses_a_file_it_cannot_parse(scratch_repo: ScratchRepo) -> None:
    _fill(scratch_repo, 'src/pkg')
    scratch_repo.write('src/broken.py', 'def broken(:\n')
    with pytest.raises(RuntimeError, match=r'src/broken\.py'):
        check_vulture.findings(scratch_repo.root)


def test_a_vulture_that_keeps_more_state_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = check_vulture._vulture_pool
    monkeypatch.setattr(pool, '_JOINED', pool._JOINED[:-1])
    with pytest.raises(RuntimeError, match='used_names'):
        pool._new([], [])


def test_a_pooled_assertion_scan_reports_the_test_and_the_unparsable_helper(
    scratch_repo: ScratchRepo,
) -> None:
    for i in range(_ast_scan.MIN_PARALLEL + 8):
        scratch_repo.write(f'tests/test_{i:03d}.py', 'def test_ok():\n    assert True\n')
    scratch_repo.write('tests/helper_broken.py', 'def broken(:\n')
    scratch_repo.write(
        'tests/test_bad.py', 'from helper_broken import check\n\n\ndef test_bad():\n    check()\n'
    )
    found, broken = check_test_assertions.scan(scratch_repo.root)
    assert found == {'tests/test_bad.py::test_bad#no-assertion': 1}
    assert broken == ['tests/helper_broken.py']
    scratch_repo.write('tests/helper_broken.py', 'def check():\n    assert True\n')
    assert check_test_assertions.scan(scratch_repo.root) == ({}, [])
