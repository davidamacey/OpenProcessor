"""check_dependency_licenses.py: a package whose license AGPL software may not use, or that has none, fails."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import check_dependency_licenses as guard
import pytest


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ('expression', 'passes'),
    [
        ('MIT', True),
        ('Apache Software License', True),
        ('GPL-2.0-only OR MIT', True),
        ('MIT AND (Apache-2.0 OR GPL-2.0-only)', True),
        ('Apache-2.0 WITH LLVM-exception', True),
        ('GPL-2.0-only', False),
        ('MIT AND GPL-2.0-only', False),
        ('MIT OR Apache-2.0 AND BUSL-1.1', True),
        ('(MIT OR Apache-2.0) AND BUSL-1.1', False),
        ('CC-BY-NC-4.0', False),
        ('SSPL-1.0', False),
        ('LicenseRef-NVIDIA-Proprietary', False),
        ('SEE LICENSE IN LICENSE.md', False),
        ('NONE', False),
        ('', False),
        ('(MIT', False),
    ],
)
def test_the_policy(expression: str, passes: bool) -> None:
    assert guard.allowed(expression) is passes


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A repository with one npm package and one Python pin, both MIT."""
    for lock in guard.NPM_LOCKS:
        write_lock(tmp_path, lock, 'MIT')
    for file in guard.PYTHON_FILES:
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).write_text('# a comment\nMy_Pack[extra]==1.2  # why\n')
    (tmp_path / 'licenses').mkdir()
    (tmp_path / guard.PYTHON_LICENSES).write_text('# head\nmy-pack\t1.2\tMIT\n')
    (tmp_path / guard.EXCEPTIONS).write_text('# head\n')
    return tmp_path


def write_lock(root: Path, lock: str, license_: str | None) -> None:
    entry = {'version': '1.0.0', **({'license': license_} if license_ else {})}
    (root / lock).parent.mkdir(parents=True, exist_ok=True)
    (root / lock).write_text(
        json.dumps({'packages': {'': {'name': 'own'}, 'node_modules/a/node_modules/@s/b': entry}})
    )


def test_a_clean_tree_passes(tree: Path) -> None:
    assert guard.main(['--root', str(tree)]) == 0


@pytest.mark.parametrize('license_', ['BUSL-1.1', None])
def test_an_npm_package_with_a_refused_or_no_license_fails(
    tree: Path, license_: str | None
) -> None:
    write_lock(tree, guard.NPM_LOCKS[0], license_)
    assert guard.problems(tree) == [
        f'npm:@s/b 1.0.0: license {license_ or "NONE"!r} is not allowed'
    ]


def test_a_pin_without_its_recorded_license_fails(tree: Path) -> None:
    (tree / guard.PYTHON_FILES[0]).write_text('my-pack==1.3\n')
    errors = guard.problems(tree)
    assert len(errors) == 1
    assert 'my-pack==1.3: no license recorded' in errors[0]


def test_an_exception_holds_for_exactly_its_license_and_must_be_needed(tree: Path) -> None:
    (tree / guard.PYTHON_LICENSES).write_text('my-pack\t1.2\tVendor terms\n')
    exceptions = tree / guard.EXCEPTIONS
    exceptions.write_text('pypi:my-pack\tVendor terms\tthe owner agreed\n')
    assert guard.problems(tree) == []
    exceptions.write_text('pypi:my-pack\tOther terms\tthe owner agreed\n')
    errors = guard.problems(tree)
    assert any('is not allowed' in e for e in errors)
    assert any('no package needs the line' in e for e in errors)


def test_the_dependencies_of_this_repository_pass() -> None:
    assert len(guard.npm_packages(guard.REPO_ROOT)) > 1000
    assert guard.problems(guard.REPO_ROOT) == []
