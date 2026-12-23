"""The merged-tree gate (``scripts/test/gate.sh``) in a small repository whose checks are stubs."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / 'scripts' / 'test' / 'gate.sh'

# Each stub appends its arguments to calls.log beside the repository and fails when its name is in $RED.
STUB = '#!/bin/bash\necho "{name} $PWD $*" >>"$CALLS"\n[[ " $RED " != *" {name} "* ]]\n'
MAKEFILE = """\
test:
\t@echo "offline $(TEST_WORKERS)" >>"$$CALLS"; echo "FAILED tests/test_x.py::test_y"; [ "$$RED" != offline ]
test-db:
\t@echo "db $(DB_WORKERS)" >>"$$CALLS"; [ "$$RED" != db ]
test-db-affected:
\t@echo "db-affected $(DB_WORKERS) $(DB_BASE)" >>"$$CALLS"
contracts-check:
\t@echo contracts >>"$$CALLS"; [ "$$RED" != contracts ]
"""


class Sandbox:
    def __init__(self, root: Path) -> None:
        self.root = root / 'repo'
        self.calls = root / 'calls.log'
        self.bin = root / 'bin'
        (self.root / 'scripts/test').mkdir(parents=True)
        shutil.copy2(GATE, self.root / 'scripts/test/gate.sh')
        (self.root / 'Makefile').write_text(MAKEFILE)
        (self.root / '.gitignore').write_text('.claude/\n.venv\nnode_modules\n')
        for folder in ('frontend', 'docs-site', 'engine'):
            (self.root / folder / 'node_modules').mkdir(parents=True)
            (self.root / folder / 'a.txt').write_text('1\n')
        for path in (
            self.root / '.venv/bin/python',
            self.root / '.venv/bin/prek',
            self.bin / 'npm',
            self.bin / 'npx',
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(STUB.replace('{name}', path.name))
            path.chmod(0o755)
        self.git('init', '-q', '-b', 'main')
        self.commit('start')
        self.base = self.git('rev-parse', 'HEAD').strip()

    def git(self, *args: str) -> str:
        return subprocess.run(
            ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    def commit(self, message: str) -> None:
        self.git('add', '-A')
        self.git('commit', '-q', '-m', message)

    def change(self, rel: str) -> None:
        (self.root / rel).write_text('2\n')
        self.commit(f'change {rel}')

    def gate(self, *args: str, red: str = '') -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ['bash', str(self.root / 'scripts/test/gate.sh'), *args],
            cwd=self.root,
            env={'PATH': f'{self.bin}:/usr/bin:/bin', 'CALLS': str(self.calls), 'RED': red},
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )

    def called(self) -> str:
        return self.calls.read_text() if self.calls.exists() else ''


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path)


def _row(output: str, track: str) -> str:
    return next(line for line in output.splitlines() if line.startswith(f'{track} '))


def test_a_green_gate_runs_every_track_and_becomes_the_next_base(sandbox: Sandbox) -> None:
    sandbox.change('frontend/a.txt')
    sandbox.change('engine/a.txt')
    done = sandbox.gate('--base', sandbox.base, '--cores', '20')
    assert done.returncode == 0, done.stdout + done.stderr
    for track in ('offline', 'db', 'rust', 'frontend', 'contracts', 'precommit'):
        assert ' ok ' in _row(done.stdout, track)
    called = sandbox.called()
    assert re.search(r'^offline 8$', called, re.M)
    assert re.search(r'^db 6$', called, re.M)
    assert re.search(r'^prek .*cargo-test .*--files engine/a\.txt$', called, re.M)
    # the hooks that may rewrite files ran in a tree of their own, which is gone again
    assert re.search(r'^prek \S*/\.claude/worktrees/gate-hooks-\d+ run --all-files', called, re.M)
    assert len(sandbox.git('worktree', 'list').splitlines()) == 1

    again = sandbox.gate()
    assert again.returncode == 0, again.stdout + again.stderr
    assert 'not run' in _row(again.stdout, 'rust')
    assert 'not run' in _row(again.stdout, 'frontend')


@pytest.mark.parametrize(
    ('red', 'track'),
    [('offline', 'offline'), ('db', 'db'), ('contracts', 'contracts'), ('prek', 'precommit')],
)
def test_one_red_track_makes_the_gate_red_and_the_others_still_run(
    sandbox: Sandbox, red: str, track: str
) -> None:
    done = sandbox.gate('--base', sandbox.base, red=red)
    assert done.returncode == 1, done.stdout + done.stderr
    assert ' RED ' in _row(done.stdout, track)
    for other in {'offline', 'db', 'contracts', 'precommit'} - {track}:
        assert ' ok ' in _row(done.stdout, other)
    assert 'tests/test_x.py::test_y' in done.stdout
    assert not list((sandbox.root / '.claude/cache/gate').glob('*.green'))


def test_a_first_red_step_of_a_track_is_not_hidden_by_a_later_green_one(sandbox: Sandbox) -> None:
    sandbox.change('frontend/a.txt')
    done = sandbox.gate('--base', sandbox.base, '--only', 'frontend', red='npm')
    assert done.returncode == 1
    assert 'npx' in sandbox.called()


def test_uncommitted_changes_and_unknown_tracks_are_refused(sandbox: Sandbox) -> None:
    assert sandbox.gate('--base', sandbox.base, '--only', 'nothing').returncode == 2
    (sandbox.root / 'Makefile').write_text('test:\n')
    refused = sandbox.gate('--base', sandbox.base)
    assert refused.returncode == 2
    assert 'commit first' in refused.stderr
    assert sandbox.called() == ''


def test_the_fast_loop_narrows_the_tests_and_the_hooks_and_is_no_green_gate(
    sandbox: Sandbox,
) -> None:
    sandbox.change('engine/a.txt')
    done = sandbox.gate('--changed', '--base', sandbox.base, '--cores', '20')
    assert done.returncode == 0, done.stdout + done.stderr
    called = sandbox.called()
    assert f'affected_offline_tests.py --base {sandbox.base}' in called
    assert re.search(rf'^db-affected 6 {sandbox.base}$', called, re.M)
    assert re.search(
        rf'^prek \S*/gate-hooks-\d+ run --from-ref {sandbox.base} --to-ref', called, re.M
    )
    assert not re.search(r'^(offline|db) ', called, re.M)
    assert not list((sandbox.root / '.claude/cache/gate').glob('*.green'))


def test_the_fast_loop_runs_every_hook_when_a_file_was_deleted(sandbox: Sandbox) -> None:
    sandbox.git('rm', '-q', 'engine/a.txt')
    sandbox.commit('delete')
    done = sandbox.gate('--changed', '--base', sandbox.base, '--only', 'precommit')
    assert done.returncode == 0, done.stdout + done.stderr
    assert re.search(r'^prek \S*/gate-hooks-\d+ run --all-files', sandbox.called(), re.M)


def test_the_hooks_it_moves_to_other_tracks_exist() -> None:
    """A renamed hook would run twice, or in no track."""
    config = yaml.safe_load((ROOT / '.pre-commit-config.yaml').read_text())
    ids = {hook['id'] for repo in config['repos'] for hook in repo['hooks']}
    listed = re.search(r'^CARGO_HOOKS=\((.*)\)$', GATE.read_text(), re.M)
    assert listed is not None
    assert {*listed.group(1).split(), 'api-contracts-drift'} <= ids
