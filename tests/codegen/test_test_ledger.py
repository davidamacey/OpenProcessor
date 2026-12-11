"""test_ledger.py: a green suite is not re-run on unchanged inputs (plan 11 section 2.3)."""

from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING

import pytest
import test_ledger as ledger


if TYPE_CHECKING:
    from pathlib import Path


def git(root: Path, *args: str) -> None:
    subprocess.run(['git', *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, 'init', '-q')
    (tmp_path / 'engine/crates/leaf').mkdir(parents=True)
    (tmp_path / 'engine/crates/leaf/lib.rs').write_text('v1\n')
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/a_test.py').write_text('v1\n')
    (tmp_path / 'engine/Cargo.lock').write_text('lock\n')
    git(tmp_path, 'add', '-A')
    return tmp_path


def main(repo: Path, *args: str) -> int:
    return ledger.main(
        ['--repo-root', str(repo), '--ledger', str(repo / 'work/ledger.json'), *args]
    )


def test_a_suite_without_an_entry_is_not_unchanged(repo: Path) -> None:
    assert main(repo, 'check', 's', '--input', 'tests') == 1


def test_recording_then_checking_with_the_same_inputs_is_unchanged(repo: Path) -> None:
    assert main(repo, 'record', 's', '--input', 'tests') == 0
    assert main(repo, 'check', 's', '--input', 'tests') == 0


@pytest.mark.parametrize('edit', ['tests/a_test.py', 'tests/new_test.py'])
def test_an_edit_or_an_untracked_new_file_in_the_input_changes_it(repo: Path, edit: str) -> None:
    main(repo, 'record', 's', '--input', 'tests')
    (repo / edit).write_text('v2\n')
    assert main(repo, 'check', 's', '--input', 'tests') == 1


def test_an_edit_outside_the_inputs_leaves_it_unchanged(repo: Path) -> None:
    main(repo, 'record', 's', '--input', 'tests')
    (repo / 'engine/crates/leaf/lib.rs').write_text('v2\n')
    assert main(repo, 'check', 's', '--input', 'tests') == 0


def test_a_deleted_file_changes_the_input(repo: Path) -> None:
    main(repo, 'record', 's', '--input', 'tests')
    (repo / 'tests/a_test.py').unlink()
    assert main(repo, 'check', 's', '--input', 'tests') == 1


def test_an_extra_value_such_as_an_image_digest_is_part_of_the_key(repo: Path) -> None:
    main(repo, 'record', 's', '--input', 'tests', '--value', 'image=sha256:aaa')
    assert main(repo, 'check', 's', '--input', 'tests', '--value', 'image=sha256:aaa') == 0
    assert main(repo, 'check', 's', '--input', 'tests', '--value', 'image=sha256:bbb') == 1


def test_run_skips_a_green_suite_and_runs_a_changed_one(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    marker = repo / 'ran.txt'
    cmd = ['--', 'bash', '-c', f'echo x >> {marker}']
    assert main(repo, 'run', 's', '--input', 'tests', *cmd) == 0
    assert main(repo, 'run', 's', '--input', 'tests', *cmd) == 0
    assert marker.read_text() == 'x\n'
    assert 'skipped' in capsys.readouterr().out
    (repo / 'tests/a_test.py').write_text('v2\n')
    assert main(repo, 'run', 's', '--input', 'tests', *cmd) == 0
    assert marker.read_text() == 'x\nx\n'


def test_a_red_run_writes_no_entry_and_runs_again(repo: Path) -> None:
    assert main(repo, 'run', 's', '--input', 'tests', '--', 'bash', '-c', 'exit 3') == 3
    assert main(repo, 'check', 's', '--input', 'tests') == 1
    assert main(repo, 'run', 's', '--input', 'tests', '--', 'bash', '-c', 'exit 0') == 0
    assert main(repo, 'check', 's', '--input', 'tests') == 0


def test_a_red_run_after_green_keeps_the_old_entry_but_the_inputs_still_differ(repo: Path) -> None:
    main(repo, 'record', 's', '--input', 'tests')
    (repo / 'tests/a_test.py').write_text('v2\n')
    assert main(repo, 'run', 's', '--input', 'tests', '--', 'bash', '-c', 'exit 1') == 1
    assert main(repo, 'check', 's', '--input', 'tests') == 1


def test_the_report_names_what_changed(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(repo, 'record', 's', '--input', 'tests', '--input', 'engine/Cargo.lock')
    (repo / 'engine/Cargo.lock').write_text('lock2\n')
    main(repo, 'check', 's', '--input', 'tests', '--input', 'engine/Cargo.lock')
    out = capsys.readouterr().out
    assert 'path:engine/Cargo.lock' in out
    assert 'path:tests' not in out.split('changed since green')[1]


def test_crate_inputs_follow_dependencies_and_add_the_lock_file(repo: Path) -> None:
    meta = {
        'packages': [
            {
                'name': 'leaf',
                'manifest_path': str(repo / 'engine/crates/leaf/Cargo.toml'),
                'dependencies': [],
            },
            {
                'name': 'top',
                'manifest_path': str(repo / 'engine/crates/top/Cargo.toml'),
                'dependencies': [{'name': 'leaf', 'kind': None}],
            },
            {
                'name': 'other',
                'manifest_path': str(repo / 'engine/crates/other/Cargo.toml'),
                'dependencies': [],
            },
        ]
    }
    got = ledger.crate_inputs(repo, ['top'], meta)
    assert got == ['engine/crates/leaf', 'engine/crates/top', 'engine/Cargo.lock']
    with pytest.raises(SystemExit):
        ledger.crate_inputs(repo, ['nope'], meta)


def test_a_suite_needs_some_input(repo: Path) -> None:
    with pytest.raises(SystemExit):
        main(repo, 'check', 's')


def test_the_ledger_file_is_valid_json_with_the_inputs_per_suite(repo: Path) -> None:
    main(repo, 'record', 's', '--input', 'tests', '--value', 'gpu=A6000')
    data = json.loads((repo / 'work/ledger.json').read_text())
    assert set(data['suites']['s']['inputs']) == {'path:tests', 'value:gpu'}
    assert main(repo, 'list') == 0
