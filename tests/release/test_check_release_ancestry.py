"""``scripts/release/check_release_ancestry.py`` against small throwaway git repositories.

The shape it guards is the one that broke the 0.7.0 to 0.8.0 upgrade: a release tagged on ``main``
after an integration branch forked, and the branch never merged it.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[2] / 'scripts' / 'release' / 'check_release_ancestry.py'
)
_spec = importlib.util.spec_from_file_location('check_release_ancestry', MODULE_PATH)
assert _spec is not None
assert _spec.loader is not None
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


GIT_ENV = {
    'GIT_AUTHOR_NAME': 'test',
    'GIT_AUTHOR_EMAIL': 'test@example.invalid',
    'GIT_COMMITTER_NAME': 'test',
    'GIT_COMMITTER_EMAIL': 'test@example.invalid',
    'GIT_CONFIG_GLOBAL': os.devnull,
    'GIT_CONFIG_NOSYSTEM': '1',
}


def _git(repo: Path, *args: str) -> str:
    # A hook that runs this test inherits GIT_DIR and GIT_INDEX_FILE; drop them so git acts on `repo`.
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    done = subprocess.run(  # nosec B603 B607  fixed argv in a temp repo
        ['git', *args], cwd=repo, env={**env, **GIT_ENV}, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _commit(repo: Path, name: str, changelog: str | None = None) -> None:
    (repo / name).write_text(name, encoding='utf-8')
    if changelog is not None:
        (repo / 'CHANGELOG.md').write_text(changelog, encoding='utf-8')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-q', '-m', name)


CHANGELOG_070 = (
    '# Changelog\n\n## [Unreleased]\n\n## [0.7.0] - 2026-12-08\n\n## [0.6.0] - 2026-10-16\n'
)
CHANGELOG_060 = '# Changelog\n\n## [Unreleased]\n\n## [0.6.0] - 2026-10-16\n'


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """main: 0.6.0 tagged, then the integration branch forks, then 0.7.0 is tagged on main."""
    r = tmp_path / 'repo'
    r.mkdir()
    _git(r, 'init', '-q', '-b', 'main')
    _commit(r, 'a', CHANGELOG_060)
    _git(r, 'tag', '-a', 'v0.6.0', '-m', 'v0.6.0')
    _git(r, 'branch', 'int/next')
    _commit(r, 'b', CHANGELOG_070)
    _git(r, 'tag', '-a', 'v0.7.0', '-m', 'v0.7.0')
    _git(r, 'checkout', '-q', 'int/next')
    _commit(r, 'c')
    return r


def test_a_branch_that_missed_the_latest_release_fails(repo: Path) -> None:
    ok, message = guard.check(repo, 'HEAD')
    assert not ok
    assert 'v0.7.0 is not an ancestor of HEAD' in message
    assert guard.main(['--rev', 'HEAD'], root=repo) == 1


def test_merging_the_release_passes(repo: Path) -> None:
    _git(repo, 'merge', '-q', '--no-ff', '-m', 'merge main', 'main')
    assert guard.check(repo, 'HEAD') == (True, 'v0.7.0 is an ancestor of HEAD')
    assert guard.main([], root=repo) == 0


def test_the_highest_version_wins_not_the_newest_tag(repo: Path) -> None:
    """A late patch tag of an older line (v0.6.1 after v0.7.0) is not the latest release."""
    _git(repo, 'tag', '-a', 'v0.6.1', '-m', 'v0.6.1', 'v0.6.0')
    assert guard.latest_release(repo) == 'v0.7.0'


def test_a_dated_release_without_its_tag_cannot_be_decided(repo: Path) -> None:
    """A clone that never fetched the tags must not pass on the older tag it happens to have."""
    _git(repo, 'tag', '-d', 'v0.7.0')
    _git(
        repo, 'merge', '-q', '--no-ff', '-m', 'merge main', 'main'
    )  # the branch's CHANGELOG has 0.7.0
    with pytest.raises(guard.UndecidedError, match=r'0\.7\.0 with no v-tag'):
        guard.latest_release(repo)
    assert guard.main([], root=repo) == 2


def test_the_version_being_cut_may_have_no_tag_yet(repo: Path) -> None:
    _git(repo, 'merge', '-q', '--no-ff', '-m', 'merge main', 'main')
    (repo / 'VERSION').write_text('0.8.0\n', encoding='utf-8')
    _commit(repo, 'd', CHANGELOG_070.replace('## [Unreleased]\n', '## [0.8.0] - 2026-12-20\n'))
    assert guard.check(repo, 'HEAD') == (True, 'v0.7.0 is an ancestor of HEAD')


def test_no_release_tag_cannot_be_decided(tmp_path: Path) -> None:
    r = tmp_path / 'bare'
    r.mkdir()
    _git(r, 'init', '-q', '-b', 'main')
    _commit(r, 'a', '# Changelog\n\n## [Unreleased]\n')
    assert guard.main([], root=r) == 2


def test_pre_push_checks_only_integration_branches(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = _git(repo, 'rev-parse', 'HEAD')
    monkeypatch.setenv('PRE_COMMIT_TO_REF', head)
    monkeypatch.setenv('PRE_COMMIT_REMOTE_BRANCH', 'refs/heads/lane/x')
    assert guard.main(['--pre-push'], root=repo) == 0
    monkeypatch.setenv('PRE_COMMIT_REMOTE_BRANCH', 'refs/heads/int/next')
    assert guard.main(['--pre-push'], root=repo) == 1


def test_pre_push_checks_the_pushed_commit_not_the_checkout(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _git(repo, 'merge', '-q', '--no-ff', '-m', 'merge main', 'main')
    merged = _git(repo, 'rev-parse', 'HEAD')
    _git(repo, 'checkout', '-q', 'HEAD~1')  # the checkout is behind; the push sends `merged`
    monkeypatch.setenv('PRE_COMMIT_REMOTE_BRANCH', 'refs/heads/int/next')
    monkeypatch.setenv('PRE_COMMIT_TO_REF', merged)
    assert guard.main(['--pre-push'], root=repo) == 0


def test_help_names_the_rule(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        guard.main(['--help'])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    assert 'RELEASE_CHECKLIST.md' in out
    assert '--pre-push' in out
