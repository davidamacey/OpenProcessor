"""check_parity_ledger.py: a deleted Python test needs a row saying what replaces it."""

from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING

import check_parity_ledger as guard
import pytest


if TYPE_CHECKING:
    from conftest import ScratchRepo

OLD = 'def test_a():\n    pass\n\n\ndef test_b():\n    pass\n\n\nclass TestK:\n    def test_m(self):\n        pass\n'
LEDGER = 'tests/parity/ledger/r5.tsv'


def git(repo: ScratchRepo, *args: str) -> None:
    subprocess.run(
        ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', *args],
        cwd=repo.root,
        check=True,
        capture_output=True,
    )


def committed(repo: ScratchRepo, files: dict[str, str]) -> None:
    for rel, text in files.items():
        repo.write(rel, text)
    git(repo, 'commit', '-q', '-m', 'base')


def run(repo: ScratchRepo, *extra: str) -> int:
    return guard.main(['--root', str(repo.root), *extra])


def test_deleting_a_test_file_without_rows_fails_and_prints_the_rows_to_fill(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    committed(scratch_repo, {'tests/test_old.py': OLD})
    git(scratch_repo, 'rm', '-q', 'tests/test_old.py')

    assert run(scratch_repo) == 1

    out = capsys.readouterr().out
    for test_id in (
        'tests/test_old.py::test_a',
        'tests/test_old.py::test_b',
        'tests/test_old.py::TestK::test_m',
    ):
        assert test_id in out


def test_every_deleted_test_with_a_row_passes(scratch_repo: ScratchRepo) -> None:
    committed(scratch_repo, {'tests/test_old.py': OLD})
    git(scratch_repo, 'rm', '-q', 'tests/test_old.py')
    scratch_repo.write(
        LEDGER,
        'tests/test_old.py::test_a\tgone: the route is removed on purpose\n'
        'tests/test_old.py::test_b\tcontract: contracts/openapi/curation.json the shape of the answer\n'
        'tests/test_old.py::TestK::test_m\tgone: covered by the schema\n',
    )
    scratch_repo.write('contracts/openapi/curation.json', '{"paths": {}}')

    assert run(scratch_repo) == 0


def test_removing_one_function_from_a_file_needs_only_that_row(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    committed(scratch_repo, {'tests/test_old.py': OLD})
    scratch_repo.write('tests/test_old.py', 'def test_a():\n    pass\n')

    assert run(scratch_repo) == 1

    out = capsys.readouterr().out
    assert 'test_old.py::test_b' in out
    assert 'test_old.py::TestK::test_m' in out
    assert 'test_old.py::test_a\t' not in out


def test_a_file_move_that_keeps_the_names_needs_no_row(scratch_repo: ScratchRepo) -> None:
    committed(scratch_repo, {'tests/test_old.py': OLD})
    git(scratch_repo, 'mv', 'tests/test_old.py', 'tests/test_new.py')

    assert run(scratch_repo) == 0


def test_a_renamed_function_needs_a_row(scratch_repo: ScratchRepo) -> None:
    committed(scratch_repo, {'tests/test_old.py': OLD})
    scratch_repo.write('tests/test_old.py', OLD.replace('def test_b', 'def test_b_renamed'))

    assert run(scratch_repo) == 1


def test_a_commit_that_deletes_no_test_passes(scratch_repo: ScratchRepo) -> None:
    committed(scratch_repo, {'tests/test_old.py': OLD, 'tests/helpers.py': 'X = 1\n'})
    scratch_repo.write('tests/test_old.py', OLD + '\n\ndef test_c():\n    pass\n')
    git(scratch_repo, 'rm', '-q', 'tests/helpers.py')

    assert run(scratch_repo) == 0


def test_a_commit_with_no_head_yet_passes(scratch_repo: ScratchRepo) -> None:
    scratch_repo.write('tests/test_old.py', OLD)

    assert run(scratch_repo) == 0


@pytest.mark.parametrize(
    'row',
    [
        'tests/test_old.py::test_a',
        'tests/test_old.py::test_a\t',
        'tests/test_old.py::test_a\tsomething else entirely',
        'tests/test_old.py::test_a\tgone:',
        'tests/test_old.py::test_a\tgone:   ',
        'tests/test_old.py::test_a\trust: engine/crates/x/tests/none.rs::test_a',
        'tests/test_old.py::test_a\tcontract: contracts/openapi/none.json nothing here',
        'tests/test_old.py::test_a\tdiff: nofamily/some_operation_id',
        'tests/test_old.py::test_a\tdiff: projects/matches_no_operation_*',
        'tests/test_old.py::test_a\tpython: tests/test_other.py::test_not_there',
        'tests/test_old.py::test_a\tpython: tests/test_missing.py::test_z',
        'tests/test_old.py::test_a\tpython: tests/test_other.py',
    ],
)
def test_a_malformed_or_unverifiable_row_fails(scratch_repo: ScratchRepo, row: str) -> None:
    committed(scratch_repo, {'tests/test_other.py': 'def test_z():\n    pass\n'})
    scratch_repo.write(LEDGER, row + '\n')
    scratch_repo.write(
        'contracts/openapi/curation.json', '{"paths": {"/x": {"get": {"operationId": "op_x"}}}}'
    )
    scratch_repo.write(
        'tests/differential/families.toml',
        '[[family]]\nname = "projects"\ncontract = "curation"\nslice = "R11a"\npaths = ["/x"]\n',
    )

    assert run(scratch_repo) == 1


def test_rows_that_point_at_something_real_pass(scratch_repo: ScratchRepo) -> None:
    committed(scratch_repo, {'tests/test_old.py': OLD})
    git(scratch_repo, 'rm', '-q', 'tests/test_old.py')
    scratch_repo.write('engine/crates/op_domain/tests/fold.rs', '#[test]\nfn folds_a_claim() {}\n')
    scratch_repo.write(
        'contracts/openapi/curation.json',
        json.dumps({'paths': {'/x': {'get': {'operationId': 'list_x_get'}}}}),
    )
    scratch_repo.write(
        'tests/differential/families.toml',
        '[[family]]\nname = "projects"\ncontract = "curation"\nslice = "R11a"\npaths = ["/x"]\n',
    )
    scratch_repo.write(
        LEDGER,
        'tests/test_old.py::test_a\trust: engine/crates/op_domain/tests/fold.rs::folds_a_claim\n'
        'tests/test_old.py::test_b\tdiff: projects/list_x_*\n'
        'tests/test_old.py::TestK::test_m\tgone: removed with the route\n',
    )

    assert run(scratch_repo) == 0


def test_a_renamed_test_passes_with_a_row_naming_the_python_test_it_became(
    scratch_repo: ScratchRepo,
) -> None:
    committed(scratch_repo, {'tests/test_old.py': 'def test_a():\n    pass\n'})
    scratch_repo.write('tests/test_old.py', 'def test_a_by_name():\n    pass\n')
    git(scratch_repo, 'add', 'tests/test_old.py')
    assert run(scratch_repo) == 1

    scratch_repo.write(
        LEDGER, 'tests/test_old.py::test_a\tpython: tests/test_old.py::test_a_by_name\n'
    )
    assert run(scratch_repo) == 0


def test_a_row_for_a_test_that_still_exists_fails(scratch_repo: ScratchRepo) -> None:
    committed(scratch_repo, {'tests/test_old.py': OLD})
    scratch_repo.write(LEDGER, 'tests/test_old.py::test_a\tgone: but it is still here\n')

    assert run(scratch_repo) == 1


def test_the_same_test_in_two_ledger_files_fails(scratch_repo: ScratchRepo) -> None:
    committed(scratch_repo, {'tests/test_other.py': 'def test_z():\n    pass\n'})
    scratch_repo.write('tests/parity/ledger/r4.tsv', 'tests/test_gone.py::test_q\tgone: one\n')
    scratch_repo.write('tests/parity/ledger/r5.tsv', 'tests/test_gone.py::test_q\tgone: two\n')

    assert run(scratch_repo) == 1


def test_comments_and_blank_lines_in_a_ledger_are_skipped(scratch_repo: ScratchRepo) -> None:
    committed(scratch_repo, {'tests/test_other.py': 'def test_z():\n    pass\n'})
    scratch_repo.write(LEDGER, '# slice R5\n\ntests/test_gone.py::test_q\tgone: removed\n')

    assert run(scratch_repo) == 0


def test_between_two_commits_finds_what_a_range_deleted(scratch_repo: ScratchRepo) -> None:
    committed(scratch_repo, {'tests/test_old.py': OLD})
    git(scratch_repo, 'rm', '-q', 'tests/test_old.py')
    git(scratch_repo, 'commit', '-q', '-m', 'delete')

    assert run(scratch_repo, '--between', 'HEAD~1', 'HEAD') == 1
    assert run(scratch_repo) == 0


def test_deleting_an_e2e_test_without_a_row_fails(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    committed(scratch_repo, {'frontend/e2e/stubbed/test_page.py': OLD})
    git(scratch_repo, 'rm', '-q', 'frontend/e2e/stubbed/test_page.py')

    assert run(scratch_repo) == 1

    assert 'frontend/e2e/stubbed/test_page.py::test_a' in capsys.readouterr().out


def test_an_e2e_test_removed_with_a_row_passes(scratch_repo: ScratchRepo) -> None:
    committed(scratch_repo, {'frontend/e2e/stubbed/test_page.py': 'def test_a():\n    pass\n'})
    git(scratch_repo, 'rm', '-q', 'frontend/e2e/stubbed/test_page.py')
    scratch_repo.write(LEDGER, 'frontend/e2e/stubbed/test_page.py::test_a\tgone: the page went\n')

    assert run(scratch_repo) == 0


def history_with_an_old_deletion(repo: ScratchRepo) -> None:
    committed(repo, {'tests/test_old.py': OLD})
    git(repo, 'rm', '-q', 'tests/test_old.py')
    git(repo, 'commit', '-q', '-m', 'delete')
    repo.write('README.md', 'later\n')
    git(repo, 'commit', '-q', '-m', 'unrelated')


def test_whole_repo_finds_a_deletion_made_commits_ago(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    history_with_an_old_deletion(scratch_repo)

    assert run(scratch_repo) == 0  # the index holds nothing: only the history shows it
    assert run(scratch_repo, '--whole-repo') == 1
    assert 'tests/test_old.py::TestK::test_m' in capsys.readouterr().out


def test_whole_repo_passes_once_every_removed_test_has_a_row(scratch_repo: ScratchRepo) -> None:
    history_with_an_old_deletion(scratch_repo)
    rows = ''.join(
        f'tests/test_old.py::{name}\tgone: x\n' for name in ('test_a', 'test_b', 'TestK::test_m')
    )
    scratch_repo.write(LEDGER, rows)

    assert run(scratch_repo, '--whole-repo') == 0


def test_whole_repo_ignores_a_test_that_was_removed_and_came_back(
    scratch_repo: ScratchRepo,
) -> None:
    history_with_an_old_deletion(scratch_repo)
    scratch_repo.write('tests/test_old.py', OLD)
    git(scratch_repo, 'commit', '-q', '-m', 'restore')

    assert run(scratch_repo, '--whole-repo') == 0


def test_whole_repo_since_skips_older_deletions(scratch_repo: ScratchRepo) -> None:
    history_with_an_old_deletion(scratch_repo)

    assert run(scratch_repo, '--whole-repo', '--since', 'HEAD') == 0


def test_whole_repo_counts_a_function_dropped_from_a_file_that_stays(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    committed(scratch_repo, {'tests/test_old.py': OLD})
    scratch_repo.write('tests/test_old.py', 'def test_a():\n    pass\n')
    git(scratch_repo, 'commit', '-q', '-m', 'trim')

    assert run(scratch_repo, '--whole-repo') == 1
    out = capsys.readouterr().out
    assert 'tests/test_old.py::test_b' in out
    assert 'tests/test_old.py::test_a\t' not in out


TIERS = """\
[[tier]]
name = "py-offline"
kind = "pytest"
select = "not db"
paths = ["tests/"]
round = "cpu-a"
ci = "none: x"
junit = "a.xml"

[[tier]]
name = "py-db"
kind = "pytest"
select = "db"
paths = ["tests/"]
round = "cpu-a"
ci = "none: x"
junit = "b.xml"

[[tier]]
name = "fe-e2e"
kind = "playwright"
select = "all"
paths = ["frontend/e2e/stubbed/"]
round = "cpu-d"
ci = "none: x"
junit = "d.xml"

[[tier]]
name = "rust-host"
kind = "nextest"
select = "profile=host features=op_a/on"
paths = ["engine/"]
round = "cpu-a"
ci = "none: x"
junit = "c.xml"
"""


def tiered(repo: ScratchRepo) -> None:
    """A tree with a tier list, so the rows that name a test are checked against what the tiers run."""
    repo.write('pyproject.toml', '[tool.pytest.ini_options]\naddopts = ["-m", "not db"]\n')
    repo.write('scripts/test/tiers.toml', TIERS)
    repo.write('frontend/e2e/pytest.ini', '[pytest]\naddopts = -m "not live and not writes"\n')
    repo.write(
        'engine/crates/op_a/Cargo.toml',
        '[package]\nname = "op_a"\n\n[features]\non = []\noff = []\n\n'
        '[[test]]\nname = "gated"\nrequired-features = ["off"]\n',
    )


def ledger_problem(repo: ScratchRepo, row: str, capsys: pytest.CaptureFixture[str]) -> str:
    repo.write(LEDGER, row + '\n')
    capsys.readouterr()
    assert run(repo, '--ledger-only') in {0, 1}
    return capsys.readouterr().out


def test_a_row_naming_an_e2e_test_the_playwright_tier_runs_passes(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    tiered(scratch_repo)
    scratch_repo.write('frontend/e2e/stubbed/test_page.py', 'def test_page():\n    pass\n')
    row = 'tests/test_gone.py::test_a\tpython: frontend/e2e/stubbed/test_page.py::test_page'
    assert ledger_problem(scratch_repo, row, capsys) == ''


def test_a_row_naming_an_e2e_test_the_e2e_options_deselect_fails(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    tiered(scratch_repo)
    scratch_repo.write(
        'frontend/e2e/stubbed/test_page.py',
        'import pytest\n\n\n@pytest.mark.live\ndef test_page():\n    pass\n',
    )
    row = 'tests/test_gone.py::test_a\tpython: frontend/e2e/stubbed/test_page.py::test_page'
    assert 'which no tier' in ledger_problem(scratch_repo, row, capsys)


def test_a_row_naming_a_rust_test_that_is_ignored_outside_a_card_file_fails(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    tiered(scratch_repo)
    scratch_repo.write(
        'engine/crates/op_a/tests/real.rs',
        '#[test]\n#[ignore = "needs the real files"]\nfn proves() {}\n\n#[test]\nfn runs() {}\n',
    )
    row = 'tests/test_gone.py::test_a\trust: engine/crates/op_a/tests/real.rs::{}'
    assert 'is #[ignore]d' in ledger_problem(scratch_repo, row.format('proves'), capsys)
    assert ledger_problem(scratch_repo, row.format('runs'), capsys) == ''


def test_a_row_naming_a_rust_test_ignored_in_a_card_device_file_passes(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    tiered(scratch_repo)
    scratch_repo.write(
        'engine/crates/op_a/tests/dev_device.rs',
        'use x::card;\n#[test]\n#[ignore = "needs a card"]\nfn on_card() { let c = card(); }\n',
    )
    row = 'tests/test_gone.py::test_a\trust: engine/crates/op_a/tests/dev_device.rs::on_card'
    assert ledger_problem(scratch_repo, row, capsys) == ''


def test_a_row_naming_a_rust_test_whose_feature_no_tier_enables_fails(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    tiered(scratch_repo)
    scratch_repo.write('engine/crates/op_a/tests/gated.rs', '#[test]\nfn gated_proof() {}\n')
    scratch_repo.write(
        'engine/crates/op_a/tests/enabled.rs',
        '#![cfg(feature = "on")]\n#[test]\nfn enabled_proof() {}\n',
    )
    row = 'tests/test_gone.py::test_a\trust: engine/crates/op_a/tests/{}.rs::{}'
    out = ledger_problem(scratch_repo, row.format('gated', 'gated_proof'), capsys)
    assert 'feature(s) off of op_a' in out
    assert 'no tier' in out
    assert ledger_problem(scratch_repo, row.format('enabled', 'enabled_proof'), capsys) == ''


def test_a_row_naming_a_python_test_that_no_tier_selects_fails(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    tiered(scratch_repo)
    scratch_repo.write(
        'tests/test_now.py',
        'import pytest\n\n\ndef test_plain():\n    pass\n\n\n@pytest.mark.db\ndef test_db():\n    pass\n\n\n'
        '@pytest.mark.orphan\ndef test_orphan():\n    pass\n\n\npytestmark = pytest.mark.slow\n',
    )
    row = 'tests/test_gone.py::test_a\tpython: {}'
    assert ledger_problem(scratch_repo, row.format('tests/test_now.py::test_plain'), capsys) == ''
    assert ledger_problem(scratch_repo, row.format('tests/test_now.py::test_db'), capsys) == ''
    scratch_repo.write(
        'scripts/test/tiers.toml',
        TIERS.replace('select = "not db"', 'select = "not db and not orphan"'),
    )
    out = ledger_problem(scratch_repo, row.format('tests/test_now.py::test_orphan'), capsys)
    assert 'no tier' in out
    assert 'orphan' in out


HOOKS = """\
repos:
  - repo: local
    hooks:
      - id: check-a
        entry: x
      - id: check-manual
        entry: x
        stages: [manual]
      - id: check-push
        entry: x
        stages: [pre-push]
      - id: check-covered
        entry: x
"""
PRECOMMIT_TIER = (
    '\n[[tier]]\nname = "precommit"\nkind = "script"\nselect = "all"\npaths = [".pre-commit-config.yaml"]\n'
    'round = "cpu-c"\nci = "none: x"\njunit = "p.xml"\ncovers_hooks = []\n'
)


def hooked(repo: ScratchRepo, tiers: str = TIERS + PRECOMMIT_TIER) -> None:
    tiered(repo)
    repo.write('.pre-commit-config.yaml', HOOKS)
    repo.write('scripts/test/tiers.toml', tiers)


def test_a_row_naming_a_hook_that_the_precommit_tier_runs_passes(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    hooked(scratch_repo)
    row = 'tests/test_gone.py::test_a\thook: {}'
    assert ledger_problem(scratch_repo, row.format('check-a'), capsys) == ''
    assert ledger_problem(scratch_repo, row.format('check-push'), capsys) == ''


def test_a_row_naming_an_unknown_hook_fails(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    hooked(scratch_repo)
    out = ledger_problem(scratch_repo, 'tests/test_gone.py::test_a\thook: check-nope', capsys)
    assert 'not a hook id' in out


def test_a_row_naming_a_manual_stage_hook_fails(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    hooked(scratch_repo)
    out = ledger_problem(scratch_repo, 'tests/test_gone.py::test_a\thook: check-manual', capsys)
    assert 'runs only in manual' in out


def test_a_row_naming_a_hook_the_round_skips_fails(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    hooked(
        scratch_repo,
        (TIERS + PRECOMMIT_TIER).replace(
            'junit = "a.xml"', 'junit = "a.xml"\ncovers_hooks = ["check-covered"]'
        ),
    )
    out = ledger_problem(scratch_repo, 'tests/test_gone.py::test_a\thook: check-covered', capsys)
    assert 'skipped by the round' in out


def test_a_row_naming_a_hook_needs_a_precommit_tier(
    scratch_repo: ScratchRepo, capsys: pytest.CaptureFixture[str]
) -> None:
    hooked(scratch_repo, TIERS)
    out = ledger_problem(scratch_repo, 'tests/test_gone.py::test_a\thook: check-a', capsys)
    assert 'no tier "precommit"' in out
