"""check_plan_coverage.py: every SQL site of src/db is named by a test under tests/db."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_plan_coverage as guard
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo

REPO = 'from sqlalchemy import text\n\n\ndef page(s):\n    return text("SELECT 1 FROM t")\n'


def run(repo: ScratchRepo, baseline: Path, *extra: str) -> int:
    return guard.main(['--root', str(repo.root), '--baseline', str(baseline), *extra])


def test_a_site_no_test_names_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/items.py', REPO)
    scratch_repo.write('tests/db/test_other.py', 'def test_x() -> None:\n    pass\n')
    assert run(scratch_repo, baseline_file('')) == 1


@pytest.mark.parametrize(
    'test_source',
    [
        'from src.db.repos.items import page\n\n\ndef test_x() -> None:\n    page(None)\n',
        'from src.db.repos import items\n\n\ndef test_x() -> None:\n    items.page(None)\n',
        'import src.db.repos.items as it\n\n\ndef test_x() -> None:\n    it.page(None)\n',
    ],
)
def test_a_named_site_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path], test_source: str
) -> None:
    scratch_repo.write('src/db/repos/__init__.py', '')
    scratch_repo.write('src/db/repos/items.py', REPO)
    scratch_repo.write('tests/db/test_items.py', test_source)
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_site_reached_through_a_re_export_passes(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/items.py', REPO)
    scratch_repo.write('src/db/repos/__init__.py', 'from .items import page\n')
    scratch_repo.write(
        'tests/db/test_items.py',
        'from src.db.repos import page\n\n\ndef test_x() -> None:\n    page(None)\n',
    )
    assert run(scratch_repo, baseline_file('')) == 0


def test_private_and_sql_free_names_are_not_sites(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write(
        'src/db/repos/items.py',
        'from sqlalchemy import text\n\n_Q = text("SELECT 1")\n\n\ndef helper(x):\n    return x + 1\n',
    )
    assert run(scratch_repo, baseline_file('')) == 0


def test_a_baselined_site_passes_and_a_second_one_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/items.py', REPO)
    baseline = baseline_file('src/db/repos/items.py\t1\tno plan test yet\n')
    assert run(scratch_repo, baseline) == 0
    scratch_repo.write('src/db/repos/items.py', REPO + '\n\nQ = "SELECT 2"\n')
    assert run(scratch_repo, baseline) == 1


def test_an_unreadable_baseline_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('src/db/repos/items.py', REPO)
    with pytest.raises(ValueError, match='expected'):
        run(scratch_repo, baseline_file('src/db/repos/items.py\tmany\n'))
