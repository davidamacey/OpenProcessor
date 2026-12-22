"""The push-stage secret scan reads only what a push publishes, and the whole history whenever it cannot be sure."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'dev' / 'gitleaks_history.sh'
CONFIG = 'repos:\n  - repo: https://github.com/gitleaks/gitleaks\n    rev: v{}\n'


class Repo:
    """A repository whose `origin` has the first commit, and a `gitleaks` that prints the commits it would read."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.bin = root.parent / 'bin'
        self.bin.mkdir()
        fake = self.bin / 'gitleaks'
        fake.write_text(
            '#!/bin/bash\n'
            'opts=--all\n'
            'for a; do [[ $a != --log-opts=* ]] || opts=${a#--log-opts=}; done\n'
            '# shellcheck disable=SC2086\n'
            'git log --format=%s $opts\n'
        )
        fake.chmod(0o755)
        root.mkdir()
        self.git('init', '-q', '-b', 'main')
        self.base = self.commit('published', '1.0')
        self.git('update-ref', 'refs/remotes/origin/main', self.base)

    def git(self, *args: str) -> str:
        env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        identity = ['-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false']
        return subprocess.run(
            ['git', *identity, *args],
            cwd=self.root,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(self, subject: str, version: str, ignored: str = '') -> str:
        (self.root / '.pre-commit-config.yaml').write_text(CONFIG.format(version))
        (self.root / '.gitleaksignore').write_text(ignored)
        self.git('add', '-A')
        self.git('commit', '-q', '--allow-empty', '-m', subject)
        return self.git('rev-parse', 'HEAD')

    def scanned(self, **refs: str) -> set[str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith(('GIT_', 'PRE_COMMIT_'))} | {
            'PATH': f'{self.bin}:{os.environ["PATH"]}',
            **refs,
        }
        done = subprocess.run(
            ['bash', str(SCRIPT)],
            cwd=self.root,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return set(done.stdout.split())


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path / 'repo')


def test_a_push_scans_every_commit_the_remote_lacks_and_no_other(repo: Repo) -> None:
    repo.commit('one', '1.0')
    head = repo.commit('two', '1.0')
    refs = {'PRE_COMMIT_FROM_REF': repo.base, 'PRE_COMMIT_TO_REF': head}
    assert repo.scanned(**refs, PRE_COMMIT_REMOTE_NAME='origin') == {'one', 'two'}
    assert repo.scanned(**refs) == {'one', 'two'}
    # another remote has none of them
    assert repo.scanned(**refs, PRE_COMMIT_REMOTE_NAME='mirror') == {'published', 'one', 'two'}


def test_a_run_over_all_files_scans_the_whole_history(repo: Repo) -> None:
    repo.commit('one', '1.0')
    assert repo.scanned() == {'published', 'one'}


@pytest.mark.parametrize(('version', 'ignored'), [('1.1', ''), ('1.0', 'a:b:1\n')])
def test_changed_rules_scan_the_whole_history(repo: Repo, version: str, ignored: str) -> None:
    head = repo.commit('one', version, ignored)
    assert repo.scanned(
        PRE_COMMIT_FROM_REF=repo.base, PRE_COMMIT_TO_REF=head, PRE_COMMIT_REMOTE_NAME='origin'
    ) == {'published', 'one'}


def test_an_unknown_base_scans_the_whole_history(repo: Repo) -> None:
    head = repo.commit('one', '1.0')
    assert repo.scanned(PRE_COMMIT_FROM_REF='0' * 40, PRE_COMMIT_TO_REF=head) == {
        'published',
        'one',
    }
