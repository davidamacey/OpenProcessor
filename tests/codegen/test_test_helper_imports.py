"""Every helper module a test imports by bare name resolves without depending on collection order.

pytest's default 'prepend' import mode puts on ``sys.path`` only the folder of each collected test file
and conftest (the first ancestor without an ``__init__.py``). A test that imports a helper from another
folder therefore passed in the whole suite and failed when run alone. The shared helper folders go on
the path once, in ``tests/conftest.py``; this check keeps every bare ``_name`` import inside that set.
"""

from __future__ import annotations

import ast
import re
from functools import cache
from importlib.metadata import packages_distributions
from pathlib import Path


TESTS = Path(__file__).resolve().parents[1]
SHARED = (TESTS, TESTS / 'db', TESTS / 'library', TESTS / 'storage')


@cache
def _installed() -> frozenset[str]:
    """Top-level names an installed package provides (``_pytest`` is pytest's own): not a test helper.

    Read when the test runs, not when the module is collected: scanning every distribution's metadata
    took seconds in each xdist worker."""
    return frozenset(packages_distributions())


def _base_folder(path: Path) -> Path:
    folder = path.parent
    while (folder / '__init__.py').exists() and folder != TESTS:
        folder = folder.parent
    return folder


UNDERSCORE_IMPORT = re.compile(r'^\s*(?:from|import)\b[^\n]*\b_', re.MULTILINE)


def _bare_helper_imports(path: Path) -> set[str]:
    text = path.read_text(encoding='utf-8')
    # No import line spells a name that starts with an underscore: nothing to parse.
    if not UNDERSCORE_IMPORT.search(text):
        return set()
    names: set[str] = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split('.')[0])
        elif isinstance(node, ast.Import):
            names.update(alias.name.split('.')[0] for alias in node.names)
    installed = _installed()
    return {
        name
        for name in names
        if name.startswith('_') and not name.startswith('__') and name not in installed
    }


def _resolves(name: str, folders: tuple[Path, ...]) -> bool:
    return any((folder / f'{name}.py').is_file() or (folder / name).is_dir() for folder in folders)


def test_every_bare_helper_import_resolves_when_the_file_runs_alone() -> None:
    unresolved = []
    for path in sorted(TESTS.rglob('*.py')):
        folders = (_base_folder(path), *SHARED)
        unresolved += [
            f'{path.relative_to(TESTS)}: {name}'
            for name in sorted(_bare_helper_imports(path))
            if not _resolves(name, folders)
        ]
    assert not unresolved, 'helpers outside the shared folders (tests/conftest.py):\n' + '\n'.join(
        unresolved
    )


def test_no_helper_module_name_is_in_two_shared_folders() -> None:
    """Every shared folder is on ``sys.path`` at once, so two ``_name.py`` files in them shadow each other:
    the first folder on the path wins and every importer of the other module fails to import."""
    owners: dict[str, list[str]] = {}
    for folder in SHARED:
        for path in folder.glob('_*.py'):
            if path.stem.startswith('__'):
                continue
            owners.setdefault(path.stem, []).append(str(path.relative_to(TESTS)))
    shadowed = {name: paths for name, paths in owners.items() if len(paths) > 1}
    assert not shadowed, f'helper modules with one name in two shared folders: {shadowed}'
