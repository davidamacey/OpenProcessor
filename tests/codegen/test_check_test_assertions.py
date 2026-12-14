"""check_test_assertions.py: a planted test that cannot fail is caught, one that can is not."""

from __future__ import annotations

from typing import TYPE_CHECKING

import check_test_assertions as guard
import pytest


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import ScratchRepo


def run(repo: ScratchRepo, baseline: Path, *extra: str) -> int:
    return guard.main(['--root', str(repo.root), '--baseline', str(baseline), *extra])


def found(repo: ScratchRepo) -> set[str]:
    return {f.key for f in guard.find_violations(repo.root)[0]}


def test_a_test_without_any_assertion_is_caught(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('tests/test_a.py', 'def test_x():\n    x = 1 + 1\n')
    assert found(scratch_repo) == {'tests/test_a.py::test_x#no-assertion'}


@pytest.mark.parametrize(
    'body',
    [
        'assert 1',
        'with pytest.raises(ValueError):\n        int("x")',
        'pytest.fail("never")',
        'expect(page).to_have_title("t")',
        'self_mock.assert_called_once()',
        'np.testing.assert_allclose(1, 1)',
        'raise AssertionError("no")',
        'subprocess.run(["true"], check=True)',
        'page.get_by_test_id("a").wait_for(timeout=1)',
        'page.wait_for_url("x")',
    ],
)
def test_every_kind_of_assertion_counts(scratch_repo: ScratchRepo, body: str) -> None:
    scratch_repo.write('tests/test_a.py', f'import pytest\n\n\ndef test_x():\n    {body}\n')
    assert found(scratch_repo) == set()


def test_the_smoke_pragma_with_a_claim_stands_in_for_an_assertion(
    scratch_repo: ScratchRepo,
) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'def test_x():  # smoke: the probe passes when the broker answers\n    probe()\n\n\n'
        'def test_y():  # smoke:\n    probe()\n',
    )
    assert found(scratch_repo) == {'tests/test_a.py::test_y#no-assertion'}


def test_a_pragma_on_a_wrapped_signature_counts(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'def test_x(\n    a,\n):  # smoke: it returns without raising\n    probe(a)\n',
    )
    assert found(scratch_repo) == set()


def test_a_helper_of_the_module_that_asserts_counts(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'def check(v):\n    assert v\n\n\ndef test_x():\n    check(1)\n\n\ndef test_y():\n    other(1)\n',
    )
    assert found(scratch_repo) == {'tests/test_a.py::test_y#no-assertion'}


def test_a_helper_of_another_module_resolved_through_the_import_counts(
    scratch_repo: ScratchRepo,
) -> None:
    scratch_repo.write('tests/_helpers.py', 'def check(v):\n    assert v\n')
    scratch_repo.write(
        'tests/test_a.py',
        'from _helpers import check\nimport _helpers\n\n\ndef test_x():\n    check(1)\n\n\n'
        'def test_y():\n    _helpers.check(1)\n',
    )
    assert found(scratch_repo) == set()


def test_a_method_of_the_class_that_asserts_counts(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'class TestA:\n    def _check(self):\n        assert 1\n\n    def test_x(self):\n        self._check()\n\n'
        '    def test_y(self):\n        pass\n',
    )
    assert found(scratch_repo) == {'tests/test_a.py::TestA::test_y#no-assertion'}


def test_a_helper_two_levels_down_counts_and_three_do_not(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'def a():\n    assert 1\n\n\ndef b():\n    a()\n\n\ndef c():\n    b()\n\n\n'
        'def test_two():\n    b()\n\n\ndef test_three():\n    c()\n',
    )
    assert found(scratch_repo) == {'tests/test_a.py::test_three#no-assertion'}


def test_a_test_that_returns_before_its_first_assertion_is_caught(
    scratch_repo: ScratchRepo,
) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'def test_x(kind):\n    if kind == "runner":\n        return\n    assert kind\n\n\n'
        'def test_late(kind):\n    assert kind\n    if kind:\n        return\n',
    )
    assert found(scratch_repo) == {'tests/test_a.py::test_x#early-return'}


def test_a_return_inside_a_nested_function_is_not_an_early_return(
    scratch_repo: ScratchRepo,
) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'def test_x():\n    def pick(v):\n        return v\n\n    assert pick(1)\n',
    )
    assert found(scratch_repo) == set()


SCAN = (
    'from pathlib import Path\n\nROOT = Path(__file__).resolve().parents[1]\n\n\n'
    'def test_x():\n    files = list(ROOT.glob("src/**/*.py"))\n    for f in files:\n        assert f.read_text()\n'
)


def test_a_scan_of_the_repository_tree_that_checks_nothing_on_its_size_is_caught(
    scratch_repo: ScratchRepo,
) -> None:
    scratch_repo.write('tests/test_a.py', SCAN)
    assert found(scratch_repo) == {'tests/test_a.py::test_x#unchecked-scan'}


@pytest.mark.parametrize(
    'tail',
    [
        '    assert files\n',
        '    assert len(files) > 3\n',
        '    assert len([1 for _ in files]) == 2\n',
    ],
)
def test_an_assertion_on_what_the_scan_found_clears_it(
    scratch_repo: ScratchRepo, tail: str
) -> None:
    scratch_repo.write('tests/test_a.py', SCAN + tail)
    assert found(scratch_repo) == set()


def test_a_loop_that_counts_what_it_scanned_and_asserts_the_count_is_fine(
    scratch_repo: ScratchRepo,
) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'from pathlib import Path\n\nROOT = Path(__file__).parent\n\n\n'
        'def test_x():\n    seen = 0\n    for f in ROOT.rglob("*.py"):\n        assert f.stat\n        seen += 1\n'
        '    assert seen\n',
    )
    assert found(scratch_repo) == set()


def test_a_scan_through_scanned_or_inside_an_assert_is_fine(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'from pathlib import Path\nfrom _scan import scanned\n\nROOT = Path(__file__).parent\n\n\n'
        'def test_x():\n    for f in scanned(ROOT, "*.py"):\n        assert f\n\n\n'
        'def test_y():\n    assert {p.name for p in ROOT.iterdir()} == {"a"}\n',
    )
    assert found(scratch_repo) == set()


def test_a_scan_of_a_temporary_tree_is_not_a_repository_scan(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'def test_x(tmp_path):\n    for f in tmp_path.rglob("*"):\n        assert f\n',
    )
    assert found(scratch_repo) == set()


def test_a_git_ls_files_scan_without_a_size_check_is_caught(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write(
        'tests/test_a.py',
        'import subprocess\n\n\ndef test_x():\n    names = subprocess.run(["git", "ls-files"], text=True).stdout\n'
        '    for n in names.split():\n        assert n\n',
    )
    assert found(scratch_repo) == {'tests/test_a.py::test_x#unchecked-scan'}


def test_only_test_files_are_read(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('tests/helpers.py', 'def test_x():\n    pass\n')
    scratch_repo.write('src/mod.py', 'def test_x():\n    pass\n')
    assert found(scratch_repo) == set()


def test_the_baseline_holds_a_violation_and_a_second_one_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('tests/test_a.py', 'def test_x():\n    pass\n')
    baseline = baseline_file(
        'tests/test_a.py::test_x#no-assertion\t1\tdoes not raise: claim of x\n'
    )
    assert run(scratch_repo, baseline) == 0
    scratch_repo.write('tests/test_a.py', 'def test_x():\n    pass\n\n\ndef test_y():\n    pass\n')
    assert run(scratch_repo, baseline) == 1


def test_a_fixed_test_leaves_a_stale_baseline_line_that_fails(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('tests/test_a.py', 'def test_x():\n    assert 1\n')
    baseline = baseline_file(
        'tests/test_a.py::test_x#no-assertion\t1\tdoes not raise: claim of x\n'
    )
    assert run(scratch_repo, baseline) == 1
    assert run(scratch_repo, baseline, '--tighten') == 0
    assert baseline.read_text() == ''


def test_two_baseline_lines_may_not_share_a_reason(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('tests/test_a.py', 'def test_x():\n    pass\n\n\ndef test_y():\n    pass\n')
    shared = (
        'tests/test_a.py::test_x#no-assertion\t1\tdoes not raise\n'
        'tests/test_a.py::test_y#no-assertion\t1\tdoes not raise\n'
    )
    assert run(scratch_repo, baseline_file(shared)) == 1


def test_staged_files_narrow_the_scan_and_the_baseline(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('tests/test_a.py', 'def test_x():\n    pass\n')
    scratch_repo.write('tests/test_b.py', 'def test_y():\n    assert 1\n')
    baseline = baseline_file(
        'tests/test_a.py::test_x#no-assertion\t1\tdoes not raise: claim of x\n'
    )
    assert run(scratch_repo, baseline, 'tests/test_b.py') == 0
    scratch_repo.write('tests/test_b.py', 'def test_y():\n    pass\n')
    assert run(scratch_repo, baseline, 'tests/test_b.py') == 1


def test_a_staged_file_that_is_not_a_test_means_a_full_scan(
    scratch_repo: ScratchRepo, baseline_file: Callable[[str], Path]
) -> None:
    scratch_repo.write('tests/test_a.py', 'def test_x():\n    pass\n')
    assert (
        run(scratch_repo, baseline_file(''), 'scripts/codegen/baselines/test_assertions.txt') == 1
    )


def test_the_tree_is_clean_against_its_baseline() -> None:
    assert guard.main([]) == 0
