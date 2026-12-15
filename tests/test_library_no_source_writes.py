"""The library never changes the user's files: no module of ``src/services/library/`` writes, renames or deletes.

A library reads its photos where they are (a source root is mounted read-only in compose too); what it
makes lives in the store through the storage seam. The scan reads the syntax tree of every module and
fails on a file write, rename or delete by any of the usual spellings, so a lane cannot add one by
accident. It cannot tell which path a call touches, so it refuses the call itself.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from _scan import sources, text


ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / 'src' / 'services' / 'library'

# method names of ``pathlib.Path`` that change the file system
PATH_WRITES = frozenset(
    {
        'unlink', 'rename', 'replace', 'rmdir', 'touch', 'mkdir', 'write_text', 'write_bytes',
        'symlink_to', 'hardlink_to', 'chmod', 'lchmod',
    }
)  # fmt: skip
OS_WRITES = frozenset(
    {
        'remove', 'unlink', 'rename', 'renames', 'replace', 'rmdir', 'removedirs', 'mkdir',
        'makedirs', 'symlink', 'link', 'truncate', 'chmod', 'chown', 'utime',
    }
)  # fmt: skip
SHUTIL_WRITES = frozenset(
    {'move', 'rmtree', 'copy', 'copy2', 'copyfile', 'copytree', 'copymode', 'copystat', 'chown'}
)  # fmt: skip
WRITE_MODES = frozenset('wax+')


def _mode(call: ast.Call, *, first: int) -> str | None:
    """The literal mode of an ``open(...)`` call, if it gives one: positional ``first`` (1 for the
    builtin ``open(path, mode)``, 0 for ``Path.open(mode)``) or the ``mode`` keyword."""
    for argument in [
        *call.args[first : first + 1],
        *(k.value for k in call.keywords if k.arg == 'mode'),
    ]:
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            return argument.value
    return None


def _renames_a_path(call: ast.Call) -> bool:
    """Whether a ``.replace(...)`` call has the shape of ``Path.replace(target)``: one argument, the
    target. ``str.replace(old, new)``, ``datetime.replace(tzinfo=...)`` and
    ``dataclasses.replace(obj, field=...)`` never fit it."""
    if not call.keywords:
        return len(call.args) == 1
    return not call.args and [k.arg for k in call.keywords] == ['target']


def file_writes(source: str) -> list[tuple[int, str]]:
    """``(line, call)`` of every call in ``source`` that writes, renames or deletes a file."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            owner = func.value.id if isinstance(func.value, ast.Name) else ''
            if owner == 'os' and func.attr in OS_WRITES:
                found.append((node.lineno, f'os.{func.attr}'))
            elif owner == 'shutil' and func.attr in SHUTIL_WRITES:
                found.append((node.lineno, f'shutil.{func.attr}'))
            elif (
                func.attr in PATH_WRITES
                and owner not in ('os', 'shutil')
                and (func.attr != 'replace' or _renames_a_path(node))
            ):
                found.append((node.lineno, f'.{func.attr}'))
            elif func.attr == 'open' and WRITE_MODES & set(_mode(node, first=0) or ''):
                found.append((node.lineno, '.open(write mode)'))
        elif (
            isinstance(func, ast.Name)
            and func.id == 'open'
            and WRITE_MODES & set(_mode(node, first=1) or '')
        ):
            found.append((node.lineno, 'open(write mode)'))
    return found


def _modules() -> list[Path]:
    return list(sources(LIBRARY))


def test_the_scan_has_modules_to_read() -> None:
    assert _modules(), 'src/services/library/ holds no module: the scan would pass on nothing'


@pytest.mark.parametrize('path', _modules(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_no_library_module_writes_renames_or_deletes_a_file(path: Path) -> None:
    assert file_writes(text(path)) == []


@pytest.mark.parametrize(
    ('source', 'call'),
    [
        ('from pathlib import Path\nPath(p).unlink()\n', '.unlink'),
        ('import os\nos.remove(p)\n', 'os.remove'),
        ('import os\nos.rename(a, b)\n', 'os.rename'),
        ('import shutil\nshutil.move(a, b)\n', 'shutil.move'),
        ("with open(p, 'w') as f:\n    f.write('x')\n", 'open(write mode)'),
        ("with open(p, mode='ab') as f:\n    pass\n", 'open(write mode)'),
        ("with path.open('r+') as f:\n    pass\n", '.open(write mode)'),
        ('path.write_bytes(b"x")\n', '.write_bytes'),
        ('path.parent.mkdir(parents=True)\n', '.mkdir'),
        ('path.replace(target)\n', '.replace'),
        ('path.replace(target=other)\n', '.replace'),
    ],
)
def test_the_scan_catches_each_spelling_of_a_write(source: str, call: str) -> None:
    assert [name for _, name in file_writes(source)] == [call]


def test_the_scan_catches_a_planted_unlink_in_a_module_of_the_package(tmp_path: Path) -> None:
    planted = tmp_path / 'sneaky.py'
    planted.write_text('from pathlib import Path\n\n\ndef tidy(p):\n    Path(p).unlink()\n')
    assert file_writes(planted.read_text()) == [(5, '.unlink')]


def test_reading_is_not_a_write() -> None:
    source = (
        "import os\nfrom pathlib import Path\n\nPath(p).read_text()\nos.stat(p)\nopen(p)\nopen(p, 'rb')\n"
        'Path(p).exists()\n'
    )
    assert file_writes(source) == []


def test_the_replace_of_a_string_a_datetime_and_a_dataclass_is_not_a_rename() -> None:
    source = (
        "import dataclasses\n\nstamp.isoformat().replace('+00:00', 'Z')\nmoment.replace(tzinfo=None)\n"
        'dataclasses.replace(scope, exclusion_rules=())\n'
    )
    assert file_writes(source) == []
