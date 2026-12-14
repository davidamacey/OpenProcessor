"""check_tier_matrix.py: a test that belongs to no tier, a tier nothing runs and a feature no tier enables are caught."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import check_tier_matrix as guard
import pytest


if TYPE_CHECKING:
    from conftest import ScratchRepo

ROOT = Path(__file__).resolve().parents[2]

PYPROJECT = """\
[tool.pytest.ini_options]
addopts = ["-m", "not db"]
markers = [
  "db: needs the seed server",
  "slow: waits out real time",
]
"""
ROUND_SH = 'declare -A PHASE_TRACKS=(\n    [1]="cpu-a gpu0"\n)\n'
WORKFLOW = 'name: ci\njobs:\n  pytest:\n    runs-on: x\n  pre-commit:\n    runs-on: x\n'
NEXTEST = '[profile.host.junit]\nreport-skipped = "all"\n'
CRATE = '[package]\nname = "op_a"\n\n[features]\ndb = []\n'
TIERS = """\
[[tier]]
name = "py-offline"
kind = "pytest"
select = "pyproject"
paths = ["tests/"]
round = "cpu-a"
ci = "ci.yml#pytest"
junit = "py-offline.xml"

[[tier]]
name = "py-db"
kind = "pytest"
select = "db"
paths = ["tests/"]
round = "cpu-a"
ci = "none: the seed server"
junit = "py-db.xml"

[[tier]]
name = "rust-host"
kind = "nextest"
select = "profile=host"
paths = ["engine/"]
round = "cpu-a"
ci = "none: the round runs it"
junit = "rust-host.xml"
"""


def tiers_with(extra: str) -> str:
    return TIERS + '\n' + extra


@pytest.fixture
def tree(scratch_repo: ScratchRepo) -> ScratchRepo:
    """The smallest tree the matrix is happy with."""
    scratch_repo.write('pyproject.toml', PYPROJECT)
    scratch_repo.write('scripts/test/tiers.toml', TIERS)
    scratch_repo.write('scripts/test/round.sh', ROUND_SH)
    scratch_repo.write('.pre-commit-config.yaml', 'repos:\n- hooks:\n  - id: ruff\n')
    scratch_repo.write('.github/workflows/ci.yml', WORKFLOW)
    scratch_repo.write('engine/.config/nextest.toml', NEXTEST)
    scratch_repo.write('engine/crates/op_a/Cargo.toml', CRATE)
    scratch_repo.write('engine/crates/op_a/tests/basic.rs', '#[test]\nfn a() { assert!(true); }\n')
    scratch_repo.write('tests/test_a.py', 'def test_a():\n    assert True\n')
    return scratch_repo


def errors(repo: ScratchRepo) -> list[str]:
    return guard.static_errors(repo.root)


def test_the_smallest_valid_tree_is_clean(tree: ScratchRepo) -> None:
    assert errors(tree) == []


def test_a_marker_no_tier_selects_is_caught(tree: ScratchRepo) -> None:
    tree.write(
        'pyproject.toml',
        PYPROJECT.replace('"slow: waits out real time",', '"slow: waits", "newmark: brand new",'),
    )
    assert [e for e in errors(tree) if 'newmark' in e], errors(tree)


def test_a_marker_added_in_a_conftest_is_caught(tree: ScratchRepo) -> None:
    tree.write(
        'tests/conftest.py',
        "def pytest_configure(config):\n    config.addinivalue_line('markers', 'fresh: new')\n",
    )
    assert any("'fresh'" in e for e in errors(tree))


def test_a_marker_a_tier_selects_is_clean(tree: ScratchRepo) -> None:
    tree.write('pyproject.toml', PYPROJECT.replace('"slow', '"db2: x", "slow'))
    tree.write(
        'scripts/test/tiers.toml',
        tiers_with(
            '[[tier]]\nname = "py-db2"\nkind = "pytest"\nselect = "db2"\npaths = ["tests/"]\n'
            'round = "cpu-a"\nci = "none: x"\njunit = "py-db2.xml"\n'
        ),
    )
    assert errors(tree) == []


def test_a_new_feature_gated_test_target_is_caught(tree: ScratchRepo) -> None:
    tree.write(
        'engine/crates/op_a/Cargo.toml',
        CRATE.replace('db = []', 'db = []\nnew = []')
        + '\n[[test]]\nname = "gated"\nrequired-features = ["new"]\n',
    )
    tree.write('engine/crates/op_a/tests/gated.rs', '#[test]\nfn g() { assert!(true); }\n')
    found = errors(tree)
    assert any("feature 'new'" in e and 'gated' in e for e in found), found


def test_a_cfg_feature_test_that_a_tier_enables_is_clean(tree: ScratchRepo) -> None:
    tree.write(
        'scripts/test/tiers.toml',
        TIERS.replace('profile=host"', 'profile=host features=op_a/db"'),
    )
    tree.write(
        'engine/crates/op_a/tests/db_only.rs',
        '#![cfg(feature = "db")]\n#[test]\nfn d() { assert!(true); }\n',
    )
    assert errors(tree) == []


def test_a_cfg_feature_test_that_no_tier_enables_is_caught(tree: ScratchRepo) -> None:
    tree.write(
        'engine/crates/op_a/tests/db_only.rs',
        '#![cfg(feature = "db")]\n#[test]\nfn d() { assert!(true); }\n',
    )
    assert any("feature 'db'" in e for e in errors(tree))


def test_a_directory_of_e2e_tests_no_tier_lists_is_caught(tree: ScratchRepo) -> None:
    tree.write(
        'scripts/test/tiers.toml',
        tiers_with(
            '[[tier]]\nname = "fe-e2e"\nkind = "playwright"\nselect = "all"\n'
            'paths = ["frontend/e2e/stubbed/"]\nround = "cpu-a"\nci = "none: x"\njunit = "e.xml"\n'
        ),
    )
    tree.write('frontend/e2e/stubbed/test_ok.py', 'def test_ok():\n    assert True\n')
    assert errors(tree) == []
    tree.write('frontend/e2e/newdir/test_new.py', 'def test_new():\n    assert True\n')
    assert any('frontend/e2e/newdir/' in e for e in errors(tree))


def test_a_nextest_profile_without_report_skipped_is_caught(tree: ScratchRepo) -> None:
    tree.write('engine/.config/nextest.toml', '[profile.host.junit]\npath = "x.xml"\n')
    assert any('report-skipped' in e for e in errors(tree))


def test_a_nextest_profile_that_does_not_exist_is_caught(tree: ScratchRepo) -> None:
    tree.write('scripts/test/tiers.toml', TIERS.replace('profile=host"', 'profile=nope"'))
    assert any("'nope'" in e for e in errors(tree))


def test_a_tier_that_no_round_track_and_no_ci_job_runs_is_caught(tree: ScratchRepo) -> None:
    tree.write(
        'scripts/test/tiers.toml',
        TIERS.replace(
            'round = "cpu-a"\nci = "none: the seed server"', 'round = "none: x"\nci = "none: y"'
        ),
    )
    assert any('neither a round track nor a CI job' in e for e in errors(tree))


def test_a_round_track_round_sh_does_not_have_is_caught(tree: ScratchRepo) -> None:
    tree.write(
        'scripts/test/tiers.toml',
        TIERS.replace(
            'round = "cpu-a"\nci = "none: the seed', 'round = "cpu-z"\nci = "none: the seed'
        ),
    )
    assert any("'cpu-z'" in e for e in errors(tree))


def test_a_ci_job_the_workflow_does_not_have_is_caught(tree: ScratchRepo) -> None:
    tree.write('scripts/test/tiers.toml', TIERS.replace('ci.yml#pytest', 'ci.yml#missing'))
    assert any("'missing'" in e for e in errors(tree))


def test_a_junit_file_two_tiers_write_is_caught(tree: ScratchRepo) -> None:
    tree.write('scripts/test/tiers.toml', TIERS.replace('py-db.xml', 'py-offline.xml'))
    assert any('py-offline.xml' in e and 'more than one tier' in e for e in errors(tree))


def test_a_covered_hook_that_does_not_exist_is_caught(tree: ScratchRepo) -> None:
    tree.write(
        'scripts/test/tiers.toml',
        TIERS.replace('junit = "py-db.xml"', 'junit = "py-db.xml"\ncovers_hooks = ["ghost"]'),
    )
    assert any("'ghost'" in e for e in errors(tree))


def test_an_id_in_two_tiers_and_an_id_in_none_are_caught(tree: ScratchRepo) -> None:
    tiers = guard.tier_list.load(tree.root / 'scripts' / 'test' / 'tiers.toml')
    # py-offline is "not db", py-db is "db": a test with the db marker is in py-db only; a test with
    # neither marker is in py-offline only. Widen py-db to "db or slow" and a slow db test sits in both.
    marks = {'tests/test_a.py::one': [], 'tests/test_a.py::two': ['db']}
    orphans, doubles = guard.assign_ids(tree.root, tiers, marks)
    assert (orphans, doubles) == ([], {})
    tree.write('scripts/test/tiers.toml', TIERS.replace('select = "db"', 'select = "db or slow"'))
    tiers = guard.tier_list.load(tree.root / 'scripts' / 'test' / 'tiers.toml')
    orphans, doubles = guard.assign_ids(
        tree.root, tiers, {'tests/test_a.py::both': ['slow'], 'other/test_b.py::none': []}
    )
    assert doubles == {'py-offline+py-db': ['tests/test_a.py::both']}
    assert orphans == ['other/test_b.py::none']


def test_a_test_with_a_deselecting_marker_runs_only_where_the_expression_asks(
    tree: ScratchRepo,
) -> None:
    tree.write(
        'tests/conftest.py',
        'def pytest_collection_modifyitems(config, items):\n'
        "    deselect_unless_asked(config, items, 'slow')\n",
    )
    tiers = guard.tier_list.load(tree.root / 'scripts' / 'test' / 'tiers.toml')
    orphans, doubles = guard.assign_ids(tree.root, tiers, {'tests/test_a.py::s': ['slow']})
    assert orphans == ['tests/test_a.py::s']
    assert doubles == {}


def test_the_pytest_expression_class_the_matrix_relies_on_still_exists() -> None:
    """The ``--ids`` mode evaluates a tier's ``-m`` expression with pytest's own parser, a private import: an upgrade
    that moves it must fail here and not in a test round."""
    expression = guard.expression_class()
    compiled = expression.compile('db and not slow')
    assert compiled.evaluate(lambda name, /, **_kw: name == 'db') is True
    assert compiled.evaluate(lambda name, /, **_kw: name in {'db', 'slow'}) is False


def test_the_universe_expression_selects_a_test_of_every_tier(tree: ScratchRepo) -> None:
    tiers = guard.tier_list.load(tree.root / 'scripts' / 'test' / 'tiers.toml')
    expression = guard.expression_class().compile(guard.universe_expression(tree.root, tiers))
    assert expression.evaluate(lambda name, /, **_kw: name == 'db') is True
    assert expression.evaluate(lambda _name, /, **_kw: False) is True


def test_a_test_two_profiles_select_is_caught(tmp_path: Path) -> None:
    def listing(*matches: str) -> Path:
        cases = {name: {'filter-match': {'status': 'matches'}} for name in matches}
        path = tmp_path / f'{len(matches)}{matches[0]}.json'
        path.write_text(
            json.dumps({'rust-suites': {'s': {'binary-id': 'crate::t', 'testcases': cases}}}),
            encoding='utf-8',
        )
        return path

    assert guard.nextest_errors({'a': listing('x'), 'b': listing('y')}) == []
    found = guard.nextest_errors({'a': listing('x', 'y'), 'b': listing('x')})
    assert found == ['crate::t x: selected by the profiles a, b']


def test_the_real_tree_is_clean() -> None:
    done = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'codegen' / 'check_tier_matrix.py')],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_help_is_offered() -> None:
    done = subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / 'codegen' / 'check_tier_matrix.py'), '--help'],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0
    assert '--ids' in done.stdout


def test_the_collection_run_finds_a_test_in_two_tiers(tree: ScratchRepo) -> None:
    """One real pytest collection of a small tree, through the plugin hook of the guard."""
    tree.write(
        'tests/test_slow.py',
        'import pytest\n\n\n@pytest.mark.slow\ndef test_slow():\n    assert True\n',
    )
    assert guard.ids_errors(tree.root, sys.executable) == []
    tree.write(
        'scripts/test/tiers.toml',
        tiers_with(
            '[[tier]]\nname = "py-slow"\nkind = "pytest"\nselect = "slow"\npaths = ["tests/"]\n'
            'round = "cpu-a"\nci = "none: x"\njunit = "py-slow.xml"\n'
        ),
    )
    found = guard.ids_errors(tree.root, sys.executable)
    assert found == [
        '1 test(s) are in the tiers py-offline+py-slow, for example tests/test_slow.py::test_slow'
    ]
