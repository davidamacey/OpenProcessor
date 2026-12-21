"""The hook set runs on the whole repo, and CI and the round run the same set.

A hook can pass without checking anything: it matches no file, it is skipped by a CI list nobody keeps,
or its stage is never run. Each test here closes one of those ways, reading the files themselves
(https://pre-commit.com/#meta-hooks, https://pre-commit.com/#hooks-always_run,
https://pre-commit.com/#hooks-pass_filenames, https://pre-commit.com/#confining-hooks-to-run-at-certain-stages,
https://pre-commit.com/#supported-git-hooks for `pre-merge-commit`).
What the meta hooks prove by running (every hook matches a file, every `exclude` matches a file) is not
repeated here; only that they are configured.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from _tiers import tiers_module


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((REPO_ROOT / '.pre-commit-config.yaml').read_text(encoding='utf-8'))
CI = yaml.safe_load((REPO_ROOT / '.github' / 'workflows' / 'ci.yml').read_text(encoding='utf-8'))
ROUND_HOST = (REPO_ROOT / 'scripts' / 'test' / 'lib' / 'round_host.sh').read_text(encoding='utf-8')
HOOKS: dict[str, dict[str, Any]] = {
    hook.get('alias', hook['id']): hook
    for repo in CONFIG['repos']
    for hook in repo['hooks']
    if repo['repo'] != 'meta'
}
HOOKS_JOB = 'pre-commit'


def _skip() -> set[str]:
    """The hooks job's SKIP list (https://pre-commit.com/#temporarily-disabling-hooks), set once for both stages."""
    return {h for h in str(CI['jobs'][HOOKS_JOB]['env']['SKIP']).split(',') if h}


def _hook_steps() -> dict[str, dict[str, Any]]:
    """The hooks job's steps that run pre-commit, keyed by the stage they run (`pre-commit` or `pre-push`)."""
    found: dict[str, dict[str, Any]] = {}
    for step in CI['jobs'][HOOKS_JOB]['steps']:
        run = step.get('run', '')
        if 'pre-commit run' not in run:
            continue
        match = re.search(r'--hook-stage\s+(\S+)', run)
        found[match.group(1) if match else 'pre-commit'] = step
    return found


def _cargo_command(hook: dict[str, Any]) -> str:
    """`cargo <subcommand words>` a cargo hook runs: its entry without the wrapper script and the flags."""
    words = hook['entry'].split()
    if words[0].endswith('native_cargo_scoped.sh'):
        return f'cargo {words[1]}'
    assert words[0].endswith('native_cargo.sh'), hook['id']
    assert words[1] == 'cargo', hook['id']
    sub = []
    for word in words[1:]:
        if word.startswith('-'):
            break
        sub.append(word)
    return ' '.join(sub)


def _other_jobs_text() -> str:
    jobs = (job for name, job in CI['jobs'].items() if name != HOOKS_JOB)
    return '\n'.join(step.get('run', '') for job in jobs for step in job.get('steps', []))


def test_meta_hooks_are_configured() -> None:
    meta = [repo for repo in CONFIG['repos'] if repo['repo'] == 'meta']
    ids = {hook['id'] for repo in meta for hook in repo['hooks']}
    assert {'check-hooks-apply', 'check-useless-excludes'} <= ids


@pytest.mark.parametrize(
    'hook_id', sorted(i for i, hook in HOOKS.items() if hook.get('pass_filenames', True) is False)
)
def test_a_hook_without_filenames_names_its_files_or_always_runs(hook_id: str) -> None:
    hook = HOOKS[hook_id]
    assert hook.get('files') or hook.get('always_run'), (
        f'{hook_id}: pass_filenames is false, so `files` must say when it runs (a commit that touches none of '
        'them skips it, --all-files runs it) or `always_run: true` must say it checks the whole tree'
    )


def test_ci_runs_both_stages_on_all_files() -> None:
    steps = _hook_steps()
    assert set(steps) == {'pre-commit', 'pre-push'}, (
        'the hooks job runs `pre-commit run --all-files` and the pre-push stage '
        f'(`--hook-stage pre-push`), found {sorted(steps)}'
    )
    for stage, step in steps.items():
        assert '--all-files' in step['run'], f'the {stage} step does not run on all files'


def test_the_round_runs_every_stage_on_all_files() -> None:
    body = ROUND_HOST.split('tier_precommit()', 1)[1].split('\n}\n', 1)[0]
    assert re.search(r'pre-commit"? run --all-files(?!\s+--hook-stage)', body), (
        'round: no stage-one run'
    )
    assert re.search(r'pre-commit"? run --all-files --hook-stage pre-push', body), (
        'round: no pre-push run'
    )


def test_every_hook_ci_skips_runs_in_another_ci_job() -> None:
    """A hook in the SKIP list is not run by the hooks job, so another job must run it: a cargo hook by its command in a `run:` of that job,
    any other hook because a tier that names it in `covers_hooks` has a CI job (tests/test_ci_tier_jobs.py proves the job exists)."""
    skipped = _skip()
    tiers = tiers_module().load()
    elsewhere = _other_jobs_text()
    lost = []
    for hook_id in sorted(skipped):
        assert hook_id in HOOKS, f'SKIP names {hook_id}, which is no hook'
        entry = HOOKS[hook_id].get('entry', '')
        if 'native_cargo' in entry:
            ran = _cargo_command(HOOKS[hook_id]) in elsewhere
        else:
            ran = any(
                hook_id in tier.covers_hooks and not tier.ci.startswith('none') for tier in tiers
            )
        if not ran:
            lost.append(hook_id)
    assert not lost, f'skipped in the hooks job and run by no other CI job: {lost}'


def test_every_manual_hook_is_run_by_a_tier() -> None:
    """A `manual` hook never runs on its own; the tool it names must run in a tier that has a track or a CI job."""
    tiers = [
        tier for tier in tiers_module().load() if tier.in_round or not tier.ci.startswith('none')
    ]
    unrun = []
    for hook_id, hook in sorted(HOOKS.items()):
        if hook.get('stages') != ['manual']:
            continue
        mentioned = any(
            hook_id in path.read_text(encoding='utf-8', errors='replace')
            for tier in tiers
            for root in tier.paths
            for path in (REPO_ROOT / root).rglob('*.sh')
            if path.is_file()
        )
        if not mentioned:
            unrun.append(hook_id)
    assert not unrun, f'manual hooks that no tier runs: {unrun}'


def test_install_covers_every_git_hook_that_checks_work() -> None:
    """`pre-commit install` sets up commit, merge, message and push checks (https://pre-commit.com/#pre-commit-install:
    it installs `default_install_hook_types` when `--hook-type` is not given), so a merge into an integration branch runs hooks too."""
    assert set(CONFIG['default_install_hook_types']) == {
        'pre-commit',
        'pre-merge-commit',
        'commit-msg',
        'pre-push',
    }


def _stages(hook: dict[str, Any]) -> set[str]:
    return set(hook.get('stages', CONFIG['default_stages']))


def test_every_commit_stage_hook_also_runs_on_a_merge_commit() -> None:
    """A merge commit is checked by the `pre-merge-commit` stage (https://pre-commit.com/#supported-git-hooks); a hook that only
    names `pre-commit` never sees what a `git merge --no-ff` brings in."""
    missing = sorted(
        hook_id
        for hook_id, hook in HOOKS.items()
        if 'pre-commit' in _stages(hook) and 'pre-merge-commit' not in _stages(hook)
    )
    assert not missing, f'run at commit but not at a merge commit: {missing}'


# prek runs the hooks of one `priority` side by side (https://prek.j178.dev/reference/configuration/#priority).
FIXERS = (
    'trailing-whitespace',
    'end-of-file-fixer',
    'mixed-line-ending',
    'ruff-check',
    'ruff-format',
    'clang-format',
    'taplo-format',
    'shfmt',
)
CARGO_BUILDS = (
    'cargo-clippy',
    'cargo-doc',
    'cargo-test',
    'cargo-check-device-tests',
    'engine-kernels',
)


def _priority(hook_id: str) -> int:
    return int(HOOKS[hook_id]['priority'])


def test_every_hook_has_a_priority() -> None:
    missing = sorted(hook_id for hook_id, hook in HOOKS.items() if 'priority' not in hook)
    assert not missing, f'no priority, so prek does not know what they may run beside: {missing}'


def test_a_hook_that_rewrites_files_finishes_before_the_checks_read_them() -> None:
    late = sorted(hook_id for hook_id in FIXERS if _priority(hook_id) >= _priority('mypy'))
    assert not late, f'rewrites files while the checks run: {late}'
    everything = ['trailing-whitespace', 'end-of-file-fixer', 'mixed-line-ending']
    assert len({_priority(h) for h in everything}) == len(everything), (
        'two fixers of every file at once'
    )
    assert (
        max(_priority(h) for h in everything) < _priority('ruff-check') < _priority('ruff-format')
    )


def test_the_tree_wide_test_guards_get_their_files_in_one_process() -> None:
    """In batches, each batch holding a non-test file scanned the whole tree again."""
    for hook_id in ('check-test-assertions', 'check-test-skips'):
        assert HOOKS[hook_id].get('require_serial') is True, hook_id


def test_cargo_builds_take_turns() -> None:
    assert len({_priority(h) for h in CARGO_BUILDS}) == len(CARGO_BUILDS), (
        'two cargo hooks would wait on one target folder lock'
    )


def test_svelte_kit_sync_runs_once_before_the_hooks_that_read_its_output() -> None:
    sync = HOOKS['frontend-svelte-sync']
    for hook_id in ('frontend-knip', 'frontend-knip-production', 'frontend-svelte-check'):
        assert 'svelte-kit sync' not in HOOKS[hook_id]['entry'], f'{hook_id} syncs beside readers'
        assert _priority('frontend-svelte-sync') < _priority(hook_id)
        assert _stages(HOOKS[hook_id]) <= _stages(sync), f'no sync at a stage of {hook_id}'
        for path in ('frontend/src/a.ts', 'frontend/static/a.svg', 'frontend/package.json'):
            if re.search(HOOKS[hook_id]['files'], path):
                assert re.search(sync['files'], path), f'{path} runs {hook_id} without a sync'


def test_pre_commit_hooks_runs_its_pinned_code_and_not_prek_s_copy() -> None:
    """prek swaps these hooks for its own Rust versions unless the hook names a language, and they differ
    (its check-json refuses the NaN that the pinned checker accepts)."""
    (repo,) = [r for r in CONFIG['repos'] if r['repo'].endswith('/pre-commit-hooks')]
    swapped = sorted(h['id'] for h in repo['hooks'] if h.get('language') != 'python')
    assert not swapped, f'prek would run its own version of: {swapped}'


LANE_CHECK = REPO_ROOT / 'scripts' / 'dev' / 'lane_check.sh'


def _lane_check(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', str(LANE_CHECK), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_lane_check_script_is_executable() -> None:
    assert LANE_CHECK.is_file(), (
        'scripts/dev/lane_check.sh is what a lane runs before it hands back'
    )
    assert os.access(LANE_CHECK, os.X_OK)


def test_lane_check_help_names_its_interface() -> None:
    result = _lane_check('--help')
    assert result.returncode == 0
    for word in ('--base', '--hook-stage pre-push', '--from-ref', '--to-ref'):
        assert word in result.stdout, word


def test_lane_check_rejects_an_unknown_argument() -> None:
    result = _lane_check('--nope')
    assert result.returncode == 2
    assert 'usage' in result.stderr.lower()


def test_lane_check_runs_both_stages_over_the_lane_range() -> None:
    """`--print` lists the two commands it would run: the same range, once per stage."""
    result = _lane_check('--base', 'HEAD', '--print')
    assert result.returncode == 0, result.stderr
    runs = [line for line in result.stdout.splitlines() if 'pre-commit run' in line]
    assert len(runs) == 2, result.stdout
    assert all('--from-ref' in line and '--to-ref HEAD' in line for line in runs)
    assert sum('--hook-stage pre-push' in line for line in runs) == 1
    assert not any('--all-files' in line for line in runs)
