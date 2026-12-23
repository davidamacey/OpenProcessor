"""One build per run (``tests/_run_shared.py``): the second process reads, a failed build is built again."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import _run_shared
import pytest


if TYPE_CHECKING:
    from collections.abc import Iterator

_CHILD = """
import sys
from pathlib import Path
import _run_shared

def build():
    with (Path(sys.argv[1]) / 'builds').open('a') as log:
        log.write('x')
    return 'the result\u00e9'

_run_shared.share_in(Path(sys.argv[1]) / 'shared')
assert _run_shared.once('k', build) == 'the result\u00e9'
"""


@pytest.fixture(autouse=True)
def _own_folder() -> Iterator[None]:
    folder, held = list(_run_shared._FOLDER), dict(_run_shared._HELD)
    yield
    _run_shared.share_in(folder[0] if folder else None)
    _run_shared._HELD.update(held)


def test_processes_that_ask_at_once_build_once(tmp_path: Path) -> None:
    env = {'PYTHONPATH': str(Path(__file__).parent), 'PATH': '/usr/bin'}
    children = [
        subprocess.Popen([sys.executable, '-c', _CHILD, str(tmp_path)], env=env) for _ in range(4)
    ]
    assert [child.wait() for child in children] == [0] * 4
    assert (tmp_path / 'builds').read_text() == 'x'


def test_a_failed_build_leaves_nothing_and_is_built_again(tmp_path: Path) -> None:
    _run_shared.share_in(tmp_path)

    def broken() -> str:
        raise RuntimeError('no result')

    with pytest.raises(RuntimeError, match='no result'):
        _run_shared.once('k', broken)
    assert _run_shared.once('k', lambda: 'good') == 'good'


def test_another_key_is_another_result_and_with_no_folder_a_process_keeps_its_own() -> None:
    _run_shared.share_in(None)
    assert _run_shared.once('a', lambda: '1') == '1'
    assert _run_shared.once('b', lambda: '2') == '2'
    assert _run_shared.once('a', lambda: 'never built') == '1'
