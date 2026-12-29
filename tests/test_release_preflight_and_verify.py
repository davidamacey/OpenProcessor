"""Tests for scripts/release/preflight.sh and scripts/release/post_release_verify.sh.

Nothing real runs: each test builds a throwaway repo, copies the script under test into it and puts
fake `gh`, `docker`, `curl`, `trivy`, prek and Python shims in front of the real tools, so the
control flow, the image list and the exit codes are checked without a network, a registry or Trivy.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE = REPO_ROOT / 'scripts' / 'release'
PREFLIGHT = RELEASE / 'preflight.sh'
VERIFY = RELEASE / 'post_release_verify.sh'
KEYS = REPO_ROOT / 'scripts' / 'lib' / 'image_keys.sh'

LOCK_DIGEST = 'sha256:' + 'a' * 64


def _shim(path: Path, body: str) -> Path:
    path.write_text(f'#!/bin/bash\n{body}\n')
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _run(cmd: list[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=60, check=False
    )


def _built_images() -> list[str]:
    """The image names of the 'build' rows, read the way the scripts read them."""
    out = subprocess.run(
        [
            'bash',
            '-c',
            f'source {KEYS}; for k in $(image_keys build); do image_key_field "$k" image; done',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.split()


# ---------------------------------------------------------------- preflight


@pytest.fixture
def pf_repo(tmp_path: Path) -> Path:
    repo = tmp_path / 'repo'
    (repo / 'scripts' / 'release').mkdir(parents=True)
    (repo / 'frontend').mkdir()
    shutil.copy(PREFLIGHT, repo / 'scripts' / 'release' / 'preflight.sh')
    (repo / 'VERSION').write_text('1.2.3\n')
    (repo / 'CHANGELOG.md').write_text('## [1.2.3] - 2026-01-01\n')
    (repo / 'frontend' / 'CHANGELOG.md').write_text('## [1.2.3] - 2026-01-01\n')
    git = ['git', '-c', 'user.email=t@t', '-c', 'user.name=t']
    subprocess.run(['git', 'init', '-q'], cwd=repo, check=True)
    subprocess.run(['git', 'add', '.'], cwd=repo, check=True)
    subprocess.run([*git, 'commit', '-q', '-m', 'init'], cwd=repo, check=True)
    return repo


@pytest.fixture
def pf_env(tmp_path: Path) -> dict[str, str]:
    """Shims for prek, Python and trivy; each records its argv in calls.log."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    log = tmp_path / 'calls.log'
    body = f'echo "$(basename "$0") $*" >> {log}; [[ "${{FAIL_STEP:-}}" == "$(basename "$0")" ]] && exit 3; exit 0'
    for name in ('prek', 'python', 'trivy'):
        _shim(bin_dir / name, body)
    env = dict(os.environ)
    env.update(
        PATH=f'{bin_dir}:{env["PATH"]}',
        PY=str(bin_dir / 'python'),
        PREK=str(bin_dir / 'prek'),
    )
    return env


def test_help_documents_the_steps(tmp_path: Path) -> None:
    for script in (PREFLIGHT, VERIFY):
        r = _run([str(script), '--help'], tmp_path, dict(os.environ))
        assert r.returncode == 0
        assert 'Usage:' in r.stdout


def test_preflight_refuses_a_dirty_tree(pf_repo: Path, pf_env: dict[str, str]) -> None:
    (pf_repo / 'stray.txt').write_text('x')
    r = _run(['scripts/release/preflight.sh'], pf_repo, pf_env)
    assert r.returncode == 2
    assert 'dirty' in r.stderr


def test_preflight_refuses_a_version_mismatch(pf_repo: Path, pf_env: dict[str, str]) -> None:
    r = _run(['scripts/release/preflight.sh', '--version', '9.9.9'], pf_repo, pf_env)
    assert r.returncode == 2
    assert "VERSION is '1.2.3', expected '9.9.9'" in r.stderr


def test_preflight_requires_both_changelog_sections(pf_repo: Path, pf_env: dict[str, str]) -> None:
    (pf_repo / 'frontend' / 'CHANGELOG.md').write_text('## [Unreleased]\n')
    subprocess.run(
        ['git', '-c', 'user.email=t@t', '-c', 'user.name=t', 'commit', '-qam', 'x'],
        cwd=pf_repo,
        check=True,
    )
    r = _run(['scripts/release/preflight.sh'], pf_repo, pf_env)
    assert r.returncode == 2
    assert 'frontend/CHANGELOG.md has no [1.2.3] section' in r.stderr


def test_preflight_runs_every_step_and_passes(
    pf_repo: Path, pf_env: dict[str, str], tmp_path: Path
) -> None:
    out = tmp_path / 'logs'
    r = _run(['scripts/release/preflight.sh', '--out', str(out)], pf_repo, pf_env)
    assert r.returncode == 0, r.stdout + r.stderr
    steps = (
        'ancestry',
        'precommit',
        'prepush',
        'contracts',
        'naming',
        'versions',
        'docs',
        'trivy_fs',
    )
    for step in steps:
        assert f'== {step} rc=0' in r.stdout
        assert (out / f'{step}.log').exists()
    calls = (tmp_path / 'calls.log').read_text()
    assert 'python scripts/release/check_release_ancestry.py' in calls
    assert 'prek run --all-files --hook-stage pre-push' in calls
    assert '--skip-dirs node_modules --skip-dirs .venv' in calls


def test_preflight_fails_when_a_step_fails(
    pf_repo: Path, pf_env: dict[str, str], tmp_path: Path
) -> None:
    pf_env['FAIL_STEP'] = 'trivy'
    r = _run(['scripts/release/preflight.sh', '--out', str(tmp_path / 'logs')], pf_repo, pf_env)
    assert r.returncode == 1
    assert '== trivy_fs rc=3' in r.stdout
    assert 'preflight FAILED: trivy_fs' in r.stdout


# ------------------------------------------------------- post_release_verify


@pytest.fixture
def pv_repo(tmp_path: Path) -> Path:
    repo = tmp_path / 'vrepo'
    (repo / 'scripts' / 'release').mkdir(parents=True)
    (repo / 'scripts' / 'lib').mkdir(parents=True)
    shutil.copy(VERIFY, repo / 'scripts' / 'release' / 'post_release_verify.sh')
    shutil.copy(
        RELEASE / 'build_and_publish.sh', repo / 'scripts' / 'release' / 'build_and_publish.sh'
    )
    shutil.copy(KEYS, repo / 'scripts' / 'lib' / 'image_keys.sh')
    rows = subprocess.run(
        [
            'bash',
            '-c',
            f'source {KEYS}; for k in $(image_keys build); do echo "$k $(image_key_field "$k" image)"; done',
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    (repo / 'images.lock').write_text(
        ''.join(f'{key}=ns/{image}:1.2.3@{LOCK_DIGEST}\n' for key, image in map(str.split, rows))
    )
    return repo


@pytest.fixture
def pv_env(tmp_path: Path) -> dict[str, str]:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    calls = tmp_path / 'docker.log'
    installer = b'#!/bin/bash\nexit 0\n'
    sums = f'{hashlib.sha256(installer).hexdigest()}  setup-openprocessor.sh\n'
    (tmp_path / 'installer').write_bytes(installer)
    (tmp_path / 'sums').write_text(sums)
    _shim(
        bin_dir / 'gh',
        'echo \'{"isDraft": false, "assets": [{},{},{},{}]}\'',
    )
    _shim(
        bin_dir / 'curl',
        f'out=; while [[ $# -gt 0 ]]; do [[ "$1" == -o ]] && out="$2"; shift; done\n'
        f'case "$out" in *SHA256SUMS) cp {tmp_path}/sums "$out" ;; *) cp {tmp_path}/installer "$out" ;; esac',
    )
    _shim(
        bin_dir / 'docker',
        f'echo "$*" >> {calls}\n'
        'if [[ "$*" == "buildx imagetools inspect"*--format* ]]; then\n'
        '  [[ -n "${STUB_OLD_LATEST:-}" && "$4" == *"/${STUB_OLD_LATEST}:latest" ]] && echo sha256:old && exit 0\n'
        '  echo "$STUB_DIGEST"; exit 0\nfi\n'
        'if [[ "$1 $2" == "image inspect" ]]; then\n'
        '  d="$STUB_DIGEST"; [[ -n "${STUB_BAD_IMAGE:-}" && "$3" == *"/${STUB_BAD_IMAGE}:"* ]] && d="$STUB_BAD_DIGEST"\n'
        '  echo "ns/x@${d}"\nfi\n'
        '[[ "$*" == *"$STUB_MISSING"* && -n "${STUB_MISSING:-}" ]] && exit 1\nexit 0',
    )
    env = dict(os.environ)
    env.update(PATH=f'{bin_dir}:{env["PATH"]}', STUB_DIGEST=LOCK_DIGEST, STUB_MISSING='')
    return env


def _verify(repo: Path, env: dict[str, str], *extra: str) -> subprocess.CompletedProcess[str]:
    args = [
        'scripts/release/post_release_verify.sh',
        '--version',
        'v1.2.3',
        '--repo',
        'o/r',
        *extra,
    ]
    return _run(args, repo, env)


def test_verify_requires_a_version(pv_repo: Path, pv_env: dict[str, str]) -> None:
    r = _run(['scripts/release/post_release_verify.sh'], pv_repo, pv_env)
    assert r.returncode == 2
    assert '--version' in r.stderr


def test_verify_passes_and_checks_every_published_image(
    pv_repo: Path, pv_env: dict[str, str], tmp_path: Path
) -> None:
    r = _verify(pv_repo, pv_env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'FAIL' not in r.stdout
    images = _built_images()
    assert len(images) == 10
    calls = (tmp_path / 'docker.log').read_text()
    for image in images:
        assert f'buildx imagetools inspect davidamacey/{image}:1.2.3' in calls
        assert f'PASS hub {image}:1.2.3' in r.stdout
    # before the promotion :latest is still the last release: not looked at
    assert ':latest' not in calls


def test_verify_after_the_promotion_holds_latest_to_the_lock(
    pv_repo: Path, pv_env: dict[str, str]
) -> None:
    r = _verify(pv_repo, pv_env, '--promoted')
    assert r.returncode == 0, r.stdout + r.stderr
    for image in _built_images():
        assert f'PASS hub {image}:latest is the released image' in r.stdout

    pv_env['STUB_OLD_LATEST'] = 'openprocessor-ml'
    r = _verify(pv_repo, pv_env, '--promoted')
    assert r.returncode == 1
    lines = r.stdout.splitlines()
    assert 'FAIL hub openprocessor-ml:latest is the released image' in lines
    assert 'PASS hub openprocessor:latest is the released image' in lines


def test_verify_honours_namespace(pv_repo: Path, pv_env: dict[str, str], tmp_path: Path) -> None:
    r = _verify(pv_repo, pv_env, '--namespace', 'otherns')
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'otherns/openprocessor:1.2.3' in (tmp_path / 'docker.log').read_text()


def test_verify_fails_on_a_digest_mismatch(pv_repo: Path, pv_env: dict[str, str]) -> None:
    pv_env['STUB_BAD_IMAGE'] = 'openprocessor'
    pv_env['STUB_BAD_DIGEST'] = 'sha256:' + 'b' * 64
    r = _verify(pv_repo, pv_env)
    assert r.returncode == 1
    lines = r.stdout.splitlines()
    assert 'FAIL openprocessor:1.2.3 digest equals images.lock api' in lines
    # only the api digest is wrong: cropwright must still PASS, so a comparison that
    # always fails (or always passes) is caught
    assert 'PASS cropwright:1.2.3 digest equals images.lock cropwright' in lines
    assert 'PASS release has 4 assets, not draft' in lines


def test_verify_fails_on_a_missing_image(pv_repo: Path, pv_env: dict[str, str]) -> None:
    pv_env['STUB_MISSING'] = 'openprocessor-ml:1.2.3'
    r = _verify(pv_repo, pv_env)
    assert r.returncode == 1
    assert 'FAIL hub openprocessor-ml:1.2.3' in r.stdout


def test_verify_fails_on_a_draft_release(
    pv_repo: Path, pv_env: dict[str, str], tmp_path: Path
) -> None:
    _shim(tmp_path / 'bin' / 'gh', 'echo \'{"isDraft": true, "assets": [{},{},{},{}]}\'')
    r = _verify(pv_repo, pv_env)
    assert r.returncode == 1
    assert 'FAIL release has 4 assets, not draft' in r.stdout
