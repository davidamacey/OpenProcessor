"""Tests for scripts/release/build_and_publish.sh.

No real docker/trivy work happens here: this builds a throwaway sandbox repo
(VERSION + a git init + stub Dockerfiles) and puts fake `docker`, `trivy`, and
`git` shims first on PATH so the script's control flow — gating, tagging,
images.lock / release-manifest.txt generation — is exercised deterministically
and fast. Nothing here builds, scans, or pushes a real image.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.release.test_image_footprint import diff_id, make_save


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / 'scripts' / 'release' / 'build_and_publish.sh'


def _write_shim(path: Path, body: str) -> None:
    path.write_text(f'#!/bin/bash\n{body}\n')
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    """A minimal repo: VERSION, one Dockerfile per image spec, git-initted."""
    repo = tmp_path / 'repo'
    (repo / 'docker' / 'frame-engine').mkdir(parents=True)
    (repo / 'docker' / 'segmenter').mkdir(parents=True)
    (repo / 'docker' / 'op-server').mkdir(parents=True)
    (repo / 'docker' / 'postgres').mkdir(parents=True)
    (repo / 'frontend').mkdir()
    for df in [
        'Dockerfile',
        'docker/frame-engine/Dockerfile',
        'docker/segmenter/Dockerfile',
        'docker/op-server/Dockerfile',
        'docker/postgres/Dockerfile',
        'frontend/Dockerfile',
    ]:
        (repo / df).write_text('FROM scratch\n')
    # the root Dockerfile is multi-target
    (repo / 'Dockerfile').write_text(
        ''.join(f'FROM scratch AS {t}\n' for t in ('export', 'ml', 'trainer', 'render', 'api'))
    )
    (repo / 'VERSION').write_text('1.2.3\n')

    subprocess.run(['git', 'init', '-q'], cwd=repo, check=True)
    subprocess.run(['git', 'config', 'user.email', 'test@example.com'], cwd=repo, check=True)
    subprocess.run(['git', 'config', 'user.name', 'test'], cwd=repo, check=True)
    subprocess.run(['git', 'add', '-A'], cwd=repo, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'init'], cwd=repo, check=True)

    release_dir = repo / 'scripts' / 'release'
    release_dir.mkdir(parents=True)
    (repo / 'scripts' / 'lib').mkdir(parents=True)
    shutil.copy(
        REPO_ROOT / 'scripts' / 'lib' / 'image_keys.sh', repo / 'scripts' / 'lib' / 'image_keys.sh'
    )
    # The installer's file list: the release script must never touch it (K-2).
    (repo / 'release-manifest.txt').write_text('docker-compose.yml\nimages.lock\n')
    shutil.copy(SCRIPT, release_dir / 'build_and_publish.sh')
    (release_dir / 'build_and_publish.sh').chmod(0o755)
    (release_dir / 'trivy-allowlist.txt').write_text('# no waivers\n')
    # the script smoke-tests the Cropwright image after building it; the fake docker answers its runs
    for name in (
        'audit_image_files.py',
        'build_ffmpeg_base.sh',
        'image_audit_allowlist.txt',
        'smoke_cropwright_nginx.sh',
        'image_footprint.py',
        'image_budgets.tsv',
    ):
        shutil.copy(REPO_ROOT / 'scripts' / 'release' / name, release_dir / name)
    # the Cropwright smoke makes the self-signed certificate its https variants mount
    (repo / 'scripts' / 'tls').mkdir()
    shutil.copy(
        REPO_ROOT / 'scripts' / 'tls' / 'make_self_signed.sh',
        repo / 'scripts' / 'tls' / 'make_self_signed.sh',
    )

    subprocess.run(['git', 'add', '-A'], cwd=repo, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'add release script'], cwd=repo, check=True)
    return repo


@pytest.fixture
def fake_bin(tmp_path: Path) -> Path:
    """PATH dir with shims. docker/trivy default to trivially succeeding. The fake docker keeps an image ID
    per tag: a build makes a new one and `tag` copies it."""
    bindir = tmp_path / 'bin'
    bindir.mkdir()

    calls_log = tmp_path / 'docker_calls.log'
    # `docker save` of any image: one 1000-byte layer (the footprint check reads it)
    (bindir / 'save.tar').write_bytes(make_save([('only-layer', 1000)]))

    _write_shim(
        bindir / 'docker',
        f"""
echo "$@" >> "{calls_log}"
ids="{tmp_path}/image_ids"
id_file() {{ printf '%s/%s' "$ids" "$(printf '%s' "$1" | sha256sum | cut -d' ' -f1)"; }}
case "$1" in
    build)
        mkdir -p "$ids"
        id="sha256:$(printf '%s ' "$$" "$RANDOM" "$@" | sha256sum | cut -d' ' -f1)"
        while (($# > 1)); do
            [[ $1 != --tag ]] || echo "$id" > "$(id_file "$2")"
            shift
        done
        exit 0
        ;;
    tag)
        mkdir -p "$ids"
        if [[ $2 == sha256:* ]]; then echo "$2" > "$(id_file "$3")"; else cp "$(id_file "$2")" "$(id_file "$3")"; fi
        exit
        ;;
    push) exit 0 ;;
    buildx)
        # `imagetools inspect REF`: the digest a push of REF left, another one for a tag moved since
        if [[ $3 == inspect ]]; then
            ref="$4"
            [[ -z "${{FAKE_REGISTRY_MOVED:-}}" || "$ref" != *"$FAKE_REGISTRY_MOVED"* ]] || ref+=-moved
            echo "sha256:$(printf '%s' "$ref" | sha256sum | cut -d' ' -f1)"
        fi
        exit 0
        ;;
    run)
        exit 0
        ;;
    save) cat "{bindir}/save.tar" ;;
    image)
        case "$2" in
            inspect)
                [[ "$*" != *RootFS.Layers* ]] || {{ echo '["{diff_id('only-layer')}"]'; exit 0; }}
                [[ "$*" != *"--format {{{{.Id}}}}"* ]] || {{ cat "$(id_file "$3")"; exit; }}
                # fabricate a stable digest from the ref, which comes before or after the --format
                tag="$3"
                [[ "$tag" != -* ]] || tag="${{@: -1}}"
                digest=$(printf '%s' "$tag" | sha256sum | cut -d' ' -f1)
                echo "someregistry/repo@sha256:${{digest}}"
                exit 0
                ;;
        esac
        ;;
esac
exit 0
""",
    )
    _write_shim(bindir / 'trivy', 'exit 0')

    return bindir


def _trivy_shim(fake_bin: Path, body: str) -> None:
    """A trivy whose database update works and whose scans do `body`."""
    _write_shim(fake_bin / 'trivy', f'[[ "$*" == *--download-db-only* ]] && exit 0\n{body}')


def _run(sandbox: Path, fake_bin: Path, args: list[str], env_extra: dict[str, str] | None = None):
    env = os.environ.copy()
    env['PATH'] = f'{fake_bin}:{env["PATH"]}'
    env.pop('OP_IMAGE_NAMESPACE', None)
    env['XDG_CACHE_HOME'] = str(sandbox.parent / 'cache')  # never the host's own caches
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [str(sandbox / 'scripts' / 'release' / 'build_and_publish.sh'), *args],
        check=False,
        cwd=sandbox,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _record(sandbox: Path) -> Path:
    return sandbox.parent / 'built-images.tsv'


def _push(
    sandbox: Path,
    fake_bin: Path,
    args: list[str] | None = None,
    env_extra: dict[str, str] | None = None,
):
    """The release's two steps: a dry run that builds and records, then a push of what was recorded."""
    args = [*(args or []), '--record', str(_record(sandbox))]
    built = _run(sandbox, fake_bin, ['--dry-run', *args], env_extra)
    assert built.returncode == 0, built.stderr
    return _run(sandbox, fake_bin, ['--push', *args], env_extra)


def test_no_mode_flag_is_misuse(sandbox: Path, fake_bin: Path) -> None:
    result = _run(sandbox, fake_bin, [])
    assert result.returncode == 2
    assert 'usage' in result.stderr.lower() or '--dry-run' in result.stderr


def test_unknown_only_service_is_misuse(sandbox: Path, fake_bin: Path) -> None:
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'bogus'])
    assert result.returncode == 2


def test_dry_run_builds_and_scans_never_pushes(sandbox: Path, fake_bin: Path) -> None:
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api,frame_engine'])
    assert result.returncode == 0, result.stderr
    calls = (fake_bin.parent / 'docker_calls.log').read_text()
    assert 'build' in calls
    assert 'push' not in calls
    assert not (sandbox / 'images.lock').exists()
    assert (sandbox / 'release-manifest.txt').read_text() == 'docker-compose.yml\nimages.lock\n'


def test_dry_run_refuses_push_without_explicit_flag(sandbox: Path, fake_bin: Path) -> None:
    # --push is required to push; a bare invocation with an invalid flag
    # combination should not silently push.
    result = _run(sandbox, fake_bin, ['--only', 'api'])
    assert result.returncode == 2
    assert not (sandbox / 'images.lock').exists()


def test_push_writes_images_lock_with_every_key_and_leaves_the_manifest(
    sandbox: Path, fake_bin: Path
) -> None:
    manifest_before = (sandbox / 'release-manifest.txt').read_text()
    result = _push(sandbox, fake_bin, ['--only', 'api,frame_engine'])
    assert result.returncode == 0, result.stderr

    lock = sandbox / 'images.lock'
    entries = dict(line.split('=', 1) for line in lock.read_text().strip().splitlines())
    keys = subprocess.run(
        ['bash', '-c', f'source "{REPO_ROOT}/scripts/lib/image_keys.sh"; image_keys third'],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert set(entries) == {'api', 'frame_engine', *keys}
    for key in ('api', 'frame_engine'):
        assert entries[key].startswith('davidamacey/openprocessor')  # default namespace
    assert entries['mlflow'].startswith('ghcr.io/mlflow/mlflow:v3.18.0@sha256:')
    for ref in entries.values():
        assert '@sha256:' in ref
        assert ':latest' not in ref

    # K-2: the installer's file list is untouched; the lock checksum has its own file.
    assert (sandbox / 'release-manifest.txt').read_text() == manifest_before
    sums = (sandbox / 'images.lock.sha256').read_text().split()
    assert sums == [hashlib.sha256(lock.read_bytes()).hexdigest(), 'images.lock']
    calls = (fake_bin.parent / 'docker_calls.log').read_text()
    assert 'pull ghcr.io/mlflow/mlflow:v3.18.0' in calls


def test_refuses_to_write_the_installer_manifest(sandbox: Path, fake_bin: Path) -> None:
    result = _run(
        sandbox,
        fake_bin,
        ['--push', '--only', 'api', '--record', str(_record(sandbox))],
        env_extra={'IMAGES_LOCK_SUMS_FILE': str(sandbox / 'release-manifest.txt')},
    )
    assert result.returncode == 2
    assert not (sandbox / 'images.lock').exists()


def test_namespace_override_applies_to_lock(sandbox: Path, fake_bin: Path) -> None:
    result = _push(sandbox, fake_bin, ['--only', 'api', '--namespace', 'acmeco'])
    assert result.returncode == 0, result.stderr
    lock = (sandbox / 'images.lock').read_text()
    assert 'acmeco/openprocessor:' in lock
    assert 'davidamacey' not in lock


def test_namespace_env_var_default(sandbox: Path, fake_bin: Path) -> None:
    result = _push(sandbox, fake_bin, ['--only', 'api'], env_extra={'OP_IMAGE_NAMESPACE': 'envns'})
    assert result.returncode == 0, result.stderr
    lock = (sandbox / 'images.lock').read_text()
    assert 'envns/openprocessor:' in lock


def test_refuses_dirty_worktree_on_push(sandbox: Path, fake_bin: Path) -> None:
    (sandbox / 'VERSION').write_text('1.2.3\n#dirty\n')
    result = _run(sandbox, fake_bin, ['--push', '--record', 'r.tsv', '--only', 'api'])
    assert result.returncode == 1
    assert 'dirty' in result.stderr.lower()
    assert not (sandbox / 'images.lock').exists()


def test_dirty_worktree_allowed_for_dry_run_with_allow_dirty(sandbox: Path, fake_bin: Path) -> None:
    (sandbox / 'README.md').write_text('scratch\n')
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api', '--allow-dirty'])
    assert result.returncode == 0, result.stderr


def test_push_with_allow_dirty_is_refused_before_any_build(sandbox: Path, fake_bin: Path) -> None:
    result = _run(
        sandbox, fake_bin, ['--push', '--only', 'api', '--record', 'r.tsv', '--allow-dirty']
    )
    assert result.returncode == 2, result.stderr
    assert '--push does not take --allow-dirty' in result.stderr
    assert not (fake_bin.parent / 'docker_calls.log').exists()
    assert not (sandbox / 'images.lock').exists()


def test_version_tag_mismatch_is_a_gate_failure(sandbox: Path, fake_bin: Path) -> None:
    result = _run(
        sandbox, fake_bin, ['--push', '--record', 'r.tsv', '--only', 'api', '--version', 'v9.9.9']
    )
    assert result.returncode == 1
    assert '9.9.9' in result.stderr


def test_version_mismatch_allowed_with_allow_dirty(sandbox: Path, fake_bin: Path) -> None:
    result = _run(
        sandbox,
        fake_bin,
        ['--dry-run', '--only', 'api', '--version', 'v9.9.9', '--allow-dirty'],
    )
    assert result.returncode == 0, result.stderr


def test_failed_docker_build_is_reported_not_logged_as_built(sandbox: Path, fake_bin: Path) -> None:
    _write_shim(fake_bin / 'docker', 'case "$1" in build) exit 1 ;; esac; exit 0')
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api'])
    assert result.returncode == 1
    assert 'builds failed' in result.stderr
    assert 'built ' not in result.stderr.replace('builds failed', '')


def test_segmenter_builds_from_its_own_dockerfile_with_the_wire_contract(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'segmenter,frame_engine,api'])
    assert result.returncode == 0, result.stderr
    builds = [
        ln
        for ln in (tmp_path / 'docker_calls.log').read_text().splitlines()
        if ln.startswith('build ')
    ]
    seg = next(ln for ln in builds if 'docker/segmenter/Dockerfile' in ln)
    engine = next(ln for ln in builds if 'docker/frame-engine/Dockerfile' in ln)
    api = next(ln for ln in builds if '--target api ' in ln)
    assert '--target' not in seg
    assert '--build-context contracts_json=' in seg
    assert seg.endswith('/.')
    # the engine image builds engine/ from the repository root and embeds its wire contract from
    # the named build context
    assert engine.endswith('/.')
    assert '--build-context contracts_json=' in engine
    assert api.endswith('/.')
    # the api image carries the Rust front (stage op-server-build), which embeds the same contract files
    assert '--build-context contracts_json=' in api


def test_trivy_critical_finding_fails_the_gate(sandbox: Path, fake_bin: Path) -> None:
    _trivy_shim(fake_bin, 'exit 10')
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api'])
    assert result.returncode == 1
    assert 'CRITICAL,HIGH finding' in result.stderr
    assert not (sandbox / 'images.lock').exists()


def test_trivy_scanner_error_is_reported_as_error_not_a_finding(
    sandbox: Path, fake_bin: Path
) -> None:
    _trivy_shim(fake_bin, 'echo "context deadline exceeded" >&2; exit 1')
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api'])
    assert result.returncode == 1
    assert 'scan ERROR' in result.stderr
    assert 'CRITICAL,HIGH finding' not in result.stderr


def test_trivy_gets_timeout_and_vuln_only_scanners(sandbox: Path, fake_bin: Path) -> None:
    log = sandbox / 'trivy.args'
    _write_shim(fake_bin / 'trivy', f'echo "$@" > {log}; exit 0')
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api'], {'TRIVY_TIMEOUT': '45m'})
    assert result.returncode == 0, result.stderr
    args = log.read_text()
    assert '--timeout 45m' in args
    assert '--scanners vuln' in args
    assert '--exit-code 10' in args


def test_allowlist_entry_without_reason_is_rejected(sandbox: Path, fake_bin: Path) -> None:
    (sandbox / 'scripts' / 'release' / 'trivy-allowlist.txt').write_text('CVE-2024-00000\n')
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api'])
    assert result.returncode == 1
    assert 'reason' in result.stderr.lower()


def _run_without_trivy(
    sandbox: Path, tmp_path: Path, args: list[str]
) -> subprocess.CompletedProcess[str]:
    """Run the release script with a docker shim and no trivy binary on PATH."""
    bindir = tmp_path / 'bin_no_trivy'
    bindir.mkdir()
    _write_shim(
        bindir / 'docker',
        """
case "$1" in
    build) exit 0 ;;
    *) exit 0 ;;
esac
""",
    )
    # Dropping a PATH dir that holds trivy would also drop the coreutils beside it when
    # trivy lives in /usr/bin, so such a dir is mirrored with every entry except trivy.
    path_dirs: list[str] = []
    for i, d in enumerate(os.environ['PATH'].split(os.pathsep)):
        if not (Path(d) / 'trivy').exists():
            path_dirs.append(d)
            continue
        mirror = tmp_path / f'path_without_trivy_{i}'
        mirror.mkdir()
        for entry in Path(d).iterdir():
            if entry.name != 'trivy':
                (mirror / entry.name).symlink_to(entry)
        path_dirs.append(str(mirror))
    env = os.environ.copy()
    env['PATH'] = os.pathsep.join([str(bindir), *path_dirs])
    return subprocess.run(
        [str(sandbox / 'scripts' / 'release' / 'build_and_publish.sh'), *args],
        check=False,
        cwd=sandbox,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_missing_trivy_binary_warns_but_does_not_block_dry_run(
    sandbox: Path, tmp_path: Path
) -> None:
    result = _run_without_trivy(sandbox, tmp_path, ['--dry-run', '--only', 'api'])
    assert result.returncode == 0, result.stderr
    assert 'not found' in result.stderr.lower()
    assert not (sandbox / 'images.lock').exists()


def test_push_without_trivy_exits_3(sandbox: Path, tmp_path: Path) -> None:
    result = _run_without_trivy(sandbox, tmp_path, ['--push', '--record', 'r.tsv', '--only', 'api'])
    assert result.returncode == 3, result.stderr
    assert 'trivy' in result.stderr.lower()
    assert not (sandbox / 'images.lock').exists()


def test_release_lock_round_trips_through_the_installer_parser(
    sandbox: Path, fake_bin: Path
) -> None:
    """K-1: the lock the release script writes is exactly what the installer
    reads: same key names (both come from scripts/lib/image_keys.sh), every
    key present and digest-pinned, none rejected by the installer's validator."""
    result = _push(sandbox, fake_bin)
    assert result.returncode == 0, result.stderr
    lock = sandbox / 'images.lock'
    check = subprocess.run(
        [
            'bash',
            '-c',
            (
                f'OP_SOURCE_ONLY=1 source "{REPO_ROOT}/setup-openprocessor.sh"; '
                f'source "{REPO_ROOT}/scripts/lib/image_keys.sh"; '
                'validate_images_lock "$1" || exit 10; '
                'for k in $(image_keys); do '
                '  ref="$(lock_value "$1" "$k")"; _lock_line_valid "$k=$ref" || { echo "bad $k"; exit 11; }; '
                '  echo "$k $(image_key_field "$k" env) $ref"; '
                'done'
            ),
            '_',
            str(lock),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    rows = [line.split() for line in check.stdout.splitlines()]
    by_key = {key: (env, ref) for key, env, ref in rows}
    assert by_key['api'][0] == 'OP_API_IMAGE'
    assert by_key['api'][1].startswith('davidamacey/openprocessor:1.2.3@sha256:')
    assert by_key['segmenter'][1].startswith('davidamacey/openprocessor-segmenter:1.2.3@sha256:')
    assert by_key['mlflow'] == ('MLFLOW_IMAGE', by_key['mlflow'][1])
    assert by_key['mlflow'][1].startswith('ghcr.io/mlflow/mlflow:v3.18.0@sha256:')
    assert len(rows) == len(lock.read_text().splitlines())


def _docker_calls(fake_bin: Path) -> list[str]:
    return (fake_bin.parent / 'docker_calls.log').read_text().splitlines()


def test_the_cropwright_image_is_run_through_nginx_before_anything_is_pushed(
    sandbox: Path, fake_bin: Path
) -> None:
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'cropwright'])
    assert result.returncode == 0, result.stderr
    tests = [c for c in _docker_calls(fake_bin) if c.startswith('run ') and c.endswith('nginx -t')]
    assert len(tests) >= 2
    assert all(' davidamacey/cropwright:1.2.3 -c ' in c for c in tests), tests


def test_push_pushes_the_version_tags_only(sandbox: Path, fake_bin: Path) -> None:
    """:latest moves last, by --promote, once the published version is verified."""
    result = _push(sandbox, fake_bin, ['--only', 'api'])
    assert result.returncode == 0, result.stderr
    calls = _docker_calls(fake_bin)
    assert [c for c in calls if c.startswith('push ')] == ['push davidamacey/openprocessor:1.2.3']
    assert not [c for c in calls if ':latest' in c]


def _released(sandbox: Path, fake_bin: Path) -> dict[str, str]:
    """images.lock as a push of api and server leaves it; the docker log starts again from here."""
    result = _push(sandbox, fake_bin, ['--only', 'api,server'])
    assert result.returncode == 0, result.stderr
    (fake_bin.parent / 'docker_calls.log').unlink()
    lines = (sandbox / 'images.lock').read_text().splitlines()
    return dict(line.split('=', 1) for line in lines)


def _latest_moves(fake_bin: Path) -> list[str]:
    log = fake_bin.parent / 'docker_calls.log'
    calls = log.read_text().splitlines() if log.exists() else []
    return [c for c in calls if c.startswith('buildx imagetools create ')]


def test_promote_points_latest_at_the_released_digests(sandbox: Path, fake_bin: Path) -> None:
    lock = _released(sandbox, fake_bin)
    result = _run(sandbox, fake_bin, ['--promote', '--only', 'api,server'])
    assert result.returncode == 0, result.stderr
    for key, repo in (
        ('api', 'davidamacey/openprocessor'),
        ('server', 'davidamacey/openprocessor-server'),
    ):
        digest = lock[key].split('@')[1]
        assert (
            f'buildx imagetools create --prefer-index=false -t {repo}:latest {repo}@{digest}'
            in _latest_moves(fake_bin)
        )
    calls = _docker_calls(fake_bin)
    assert not [c for c in calls if c.startswith(('build ', 'pull ', 'push ', 'tag '))]


def test_promote_refuses_a_version_tag_that_is_not_the_released_digest(
    sandbox: Path, fake_bin: Path
) -> None:
    _released(sandbox, fake_bin)
    result = _run(
        sandbox,
        fake_bin,
        ['--promote', '--only', 'api,server'],
        env_extra={'FAKE_REGISTRY_MOVED': 'openprocessor-server:'},
    )
    assert result.returncode == 1, result.stderr
    assert 'server: ' in result.stderr
    assert 'is not the released' in result.stderr
    assert _latest_moves(fake_bin) == []  # the first image was right: still nothing moves


@pytest.mark.parametrize(
    ('lock', 'message'),
    [
        (None, 'api: no line in'),
        ('api=davidamacey/openprocessor:1.2.2@sha256:' + 'a' * 64 + '\n', 'is not version 1.2.3'),
    ],
)
def test_promote_refuses_without_a_lock_line_of_this_version(
    sandbox: Path, fake_bin: Path, lock: str | None, message: str
) -> None:
    if lock is not None:
        (sandbox / 'images.lock').write_text(lock)
    result = _run(sandbox, fake_bin, ['--promote', '--only', 'api'])
    assert result.returncode == 1, result.stderr
    assert message in result.stderr
    assert _latest_moves(fake_bin) == []


def test_prerelease_version_is_refused_so_latest_is_stable_only(
    sandbox: Path, fake_bin: Path
) -> None:
    (sandbox / 'VERSION').write_text('1.2.3-rc1\n')
    subprocess.run(['git', 'commit', '-q', '-am', 'rc'], cwd=sandbox, check=True)
    result = _run(sandbox, fake_bin, ['--push', '--record', 'r.tsv', '--only', 'api'])
    assert result.returncode != 0
    assert 'plain X.Y.Z semver' in result.stderr
    log = fake_bin.parent / 'docker_calls.log'
    assert not log.exists() or not any(c.startswith('push') for c in log.read_text().splitlines())


def _context_listing_shim(fake_bin: Path, tmp_path: Path) -> Path:
    """A docker shim that records the file listing of the build context at build time."""
    listing = tmp_path / 'context_listing.txt'
    _write_shim(
        fake_bin / 'docker',
        f"""case "$1" in
    build) ctx="${{@: -1}}"; (cd "$ctx" && find . -type f | sort) >> "{listing}"; exit 0 ;;
esac
exit 0""",
    )
    return listing


def test_build_context_is_the_git_tree_not_the_working_directory(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    models = sandbox / 'models' / 'x__y' / '1'
    models.mkdir(parents=True)
    (models / 'model.onnx').write_text('local')
    (sandbox / 'models' / 'x__y' / '1' / '__pycache__').mkdir()
    (sandbox / 'models' / 'x__y' / '1' / '__pycache__' / 'm.pyc').write_text('x')
    listing = _context_listing_shim(fake_bin, tmp_path)
    result = _run(sandbox, fake_bin, ['--dry-run', '--allow-dirty', '--only', 'api,segmenter'])
    assert result.returncode == 0, result.stderr
    seen = listing.read_text()
    assert './Dockerfile' in seen
    assert 'model.onnx' not in seen
    assert '.pyc' not in seen


def test_uncommitted_tracked_edits_are_not_in_the_context(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    (sandbox / 'VERSION').write_text('1.2.3\n')
    (sandbox / 'Dockerfile').write_text('FROM scratch\nRUN echo local-edit\n')
    seen_file = tmp_path / 'dockerfile_seen.txt'
    _write_shim(
        fake_bin / 'docker',
        f"""case "$1" in
    build) cat "${{@: -1}}/Dockerfile" >> "{seen_file}"; exit 0 ;;
esac
exit 0""",
    )
    result = _run(sandbox, fake_bin, ['--dry-run', '--allow-dirty', '--only', 'api'])
    assert result.returncode == 0, result.stderr
    assert 'local-edit' not in seen_file.read_text()


def test_unknown_rev_is_refused_before_any_build(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    result = _run(sandbox, fake_bin, ['--dry-run', '--rev', 'no-such-rev', '--only', 'api'])
    assert result.returncode == 1
    assert 'not a committed revision' in result.stderr
    log = tmp_path / 'docker_calls.log'
    assert not log.exists() or 'build ' not in log.read_text()


def test_image_audit_blocks_a_release_before_any_push(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    calls = tmp_path / 'docker_calls.log'
    _write_shim(
        fake_bin / 'docker',
        f'echo "$@" >> "{calls}"\n'
        'case "$1" in run) echo /opt/openprocessor/model_repo_seed/x__y/1/model.onnx ;; esac\n'
        'exit 0',
    )
    record = str(_record(sandbox))
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api', '--record', record])
    assert result.returncode == 1
    assert 'model.onnx' in result.stderr
    assert not _record(sandbox).exists()
    text = calls.read_text()
    assert 'run --rm --network none' in text
    assert 'push ' not in text


def test_image_audit_listing_failure_fails_clearly_and_runs_as_root(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    calls = tmp_path / 'docker_calls.log'
    _write_shim(
        fake_bin / 'docker',
        f'echo "$@" >> "{calls}"\n'
        'case "$1" in run) echo "find: /root: Permission denied" >&2; '
        'echo /app/partial; exit 1 ;; esac\n'
        'exit 0',
    )
    result = _run(
        sandbox, fake_bin, ['--dry-run', '--only', 'api', '--record', str(_record(sandbox))]
    )
    assert result.returncode == 1
    assert 'image audit cannot complete' in result.stderr
    assert 'exit 1' in result.stderr
    assert 'Permission denied' in result.stderr
    assert 'Traceback' not in result.stderr
    text = calls.read_text()
    assert '--user 0:0' in text
    assert '--network none' in text
    assert 'push ' not in text


def _builds(fake_bin: Path) -> list[str]:
    """The build calls in the order of the image table (the builds run side by side)."""
    script = (
        f'source "{REPO_ROOT}/scripts/lib/image_keys.sh"; '
        'for k in $(image_keys build); do image_key_field "$k" image; done'
    )
    table = subprocess.run(
        ['bash', '-c', script], check=True, capture_output=True, text=True
    ).stdout.split()
    builds = [c for c in _docker_calls(fake_bin) if c.startswith('build ')]
    return sorted(
        builds, key=lambda b: table.index(b.split('--tag ')[1].split(':')[0].split('/')[1])
    )


def test_root_dockerfile_builds_every_target_in_cache_friendly_order(
    sandbox: Path, fake_bin: Path
) -> None:
    result = _run(sandbox, fake_bin, ['--dry-run'])
    assert result.returncode == 0, result.stderr
    root = [b for b in _builds(fake_bin) if '--target' in b]
    targets = [b.split('--target ')[1].split()[0] for b in root]
    assert targets == ['api', 'export', 'ml', 'trainer', 'render']
    assert all('/Dockerfile ' in b and 'docker/' not in b for b in root)
    names = [b.split('--tag ')[1].split()[0].split('/')[1] for b in root]
    assert names == [
        'openprocessor:1.2.3',
        'openprocessor-export:1.2.3',
        'openprocessor-ml:1.2.3',
        'openprocessor-trainer:1.2.3',
        'openprocessor-library-render:1.2.3',
    ]
    # single-stage Dockerfiles are built without --target: server, segmenter, frame
    # engine, cropwright and postgres
    others = [b for b in _builds(fake_bin) if '--target' not in b]
    assert len(others) == 5
    server = next(b for b in others if 'docker/op-server/Dockerfile' in b)
    assert '--build-context contracts_json=' in server
    assert server.endswith('/.')


def test_only_accepts_export_and_lock_records_it(sandbox: Path, fake_bin: Path) -> None:
    result = _push(sandbox, fake_bin, ['--only', 'export'])
    assert result.returncode == 0, result.stderr
    lock = (sandbox / 'images.lock').read_text()
    assert 'export=davidamacey/openprocessor-export:1.2.3@sha256:' in lock


def _lock_without(sandbox: Path, fake_bin: Path, missing: str) -> dict[str, str]:
    """A full lock as a release leaves it, minus the line of ``missing``."""
    assert _push(sandbox, fake_bin).returncode == 0
    lock = sandbox / 'images.lock'
    kept = [ln for ln in lock.read_text().splitlines() if not ln.startswith(f'{missing}=')]
    lock.write_text('\n'.join(kept) + '\n')
    return dict(ln.split('=', 1) for ln in kept)


def test_third_party_only_adds_the_missing_key_and_keeps_every_other_line(
    sandbox: Path, fake_bin: Path
) -> None:
    """A key added to the table after the release push (tusd in v0.7.0) gets its digest without a
    rebuild: our own lines and the released third-party digests are byte-for-byte what they were."""
    before = _lock_without(sandbox, fake_bin, 'tusd')
    (fake_bin.parent / 'docker_calls.log').unlink()
    result = _run(sandbox, fake_bin, ['--third-party-only'])
    assert result.returncode == 0, result.stderr

    lock = sandbox / 'images.lock'
    after = dict(ln.split('=', 1) for ln in lock.read_text().splitlines())
    assert {k: v for k, v in after.items() if k != 'tusd'} == before
    assert after['tusd'].startswith('tusproject/tusd:v2.10.4@sha256:')
    sums = (sandbox / 'images.lock.sha256').read_text().split()
    assert sums == [hashlib.sha256(lock.read_bytes()).hexdigest(), 'images.lock']
    calls = _docker_calls(fake_bin)
    assert calls == [
        'pull tusproject/tusd:v2.10.4',
        'image inspect tusproject/tusd:v2.10.4 --format {{index .RepoDigests 0}}',
    ]


def test_third_party_only_needs_a_lock_with_every_image_of_ours(
    sandbox: Path, fake_bin: Path
) -> None:
    assert _run(sandbox, fake_bin, ['--third-party-only']).returncode == 1
    _lock_without(sandbox, fake_bin, 'api')
    result = _run(sandbox, fake_bin, ['--third-party-only'])
    assert result.returncode == 1
    assert "no 'api' line" in result.stderr


def test_third_party_only_takes_no_only(sandbox: Path, fake_bin: Path) -> None:
    assert _run(sandbox, fake_bin, ['--third-party-only', '--only', 'api']).returncode == 2


def test_every_target_image_is_audited_against_its_own_stage(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    audit_args = tmp_path / 'audit.args'
    release = sandbox / 'scripts' / 'release'
    (release / 'audit_image_files.py').write_text(
        f'import sys\nopen("{audit_args}", "a").write(" ".join(sys.argv[1:]) + "\\n")\n'
    )
    subprocess.run(['git', 'commit', '-q', '-am', 'stub audit'], cwd=sandbox, check=True)
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api,export,ml'])
    assert result.returncode == 0, result.stderr
    lines = audit_args.read_text().splitlines()
    assert sorted(ln.split('--target ')[1].split()[0] for ln in lines) == ['api', 'export', 'ml']


def test_report_dir_writes_a_critical_and_high_json_report_per_image(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    log = tmp_path / 'trivy.calls'
    _write_shim(fake_bin / 'trivy', f'echo "$@" >> {log}; exit 0')
    report = tmp_path / 'reports'
    result = _run(
        sandbox, fake_bin, ['--dry-run', '--only', 'api,export', '--report-dir', str(report)]
    )
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    gate = [c for c in calls if '--exit-code 10' in c]
    reports = [c for c in calls if '--format json' in c]
    assert len(gate) == 2
    assert len(reports) == 2
    assert all('--severity CRITICAL,HIGH ' in c for c in gate)
    # Like the CI scan, the gate blocks what has a fix; unfixed findings stay in the report.
    assert all('--ignore-unfixed' in c for c in gate)
    assert not any('--ignore-unfixed' in c for c in reports)
    assert all('--severity CRITICAL,HIGH' in c and '--exit-code' not in c for c in reports)
    assert (report / 'openprocessor-export.json').parent.is_dir()
    assert any('-o ' + str(report / 'openprocessor-export.json') in c for c in reports)


def test_release_gate_matches_the_ci_image_scan() -> None:
    # The release gate must not be laxer than CI's image scan: a HIGH finding that fails CI after a
    # publish (postgres 0.7.0) has to fail the release first. Same severity, --ignore-unfixed, allowlist.
    workflow = (REPO_ROOT / '.github' / 'workflows' / 'security-scan.yml').read_text()
    image_scan = workflow.split('Trivy image scan', 1)[1]
    ci_severity = re.search(r'severity: (\S+)', image_scan)
    assert ci_severity
    assert 'ignore-unfixed: true' in image_scan
    ci_allowlist = re.search(r'trivyignores: (\S+)', image_scan)
    script = SCRIPT.read_text()
    default = re.search(r'^SCAN_SEVERITY="([^"]+)"', script, re.M)
    assert default
    assert default.group(1) == ci_severity.group(1)
    assert ci_allowlist
    assert ci_allowlist.group(1) == 'scripts/release/trivy-allowlist.txt'
    assert 'trivy-allowlist.txt' in script
    assert '--ignore-unfixed' in script


def test_scan_severity_changes_the_gate(sandbox: Path, fake_bin: Path, tmp_path: Path) -> None:
    log = tmp_path / 'trivy.calls'
    _write_shim(fake_bin / 'trivy', f'echo "$@" >> {log}; exit 0')
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api', '--scan-severity', 'HIGH'])
    assert result.returncode == 0, result.stderr
    assert '--severity HIGH' in log.read_text()


@pytest.mark.parametrize('severity', ['HIGH', 'UNKNOWN', 'LOW,MEDIUM'])
def test_push_refuses_a_scan_gate_without_critical(
    sandbox: Path, fake_bin: Path, severity: str
) -> None:
    result = _run(
        sandbox,
        fake_bin,
        ['--push', '--record', 'r.tsv', '--only', 'api', '--scan-severity', severity],
    )
    assert result.returncode == 2, result.stderr
    assert 'CRITICAL' in result.stderr
    calls = fake_bin.parent / 'docker_calls.log'
    assert not calls.exists() or 'push' not in calls.read_text(errors='replace')


def test_push_accepts_a_wider_gate_that_keeps_critical(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    log = tmp_path / 'trivy.calls'
    _write_shim(fake_bin / 'trivy', f'echo "$@" >> {log}; exit 0')
    result = _push(sandbox, fake_bin, ['--only', 'api', '--scan-severity', 'HIGH,CRITICAL'])
    assert result.returncode == 0, result.stderr
    assert '--severity HIGH,CRITICAL' in log.read_text()


def test_no_scan_dry_run_builds_without_running_trivy(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    log = tmp_path / 'trivy.calls'
    _write_shim(fake_bin / 'trivy', f'echo "$@" >> {log}; exit 10')
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api', '--no-scan'])
    assert result.returncode == 0, result.stderr
    assert not log.exists()
    assert 'scan skipped' in result.stderr


def test_no_scan_with_push_is_refused_before_any_build(sandbox: Path, fake_bin: Path) -> None:
    result = _run(sandbox, fake_bin, ['--push', '--only', 'api', '--record', 'r.tsv', '--no-scan'])
    assert result.returncode == 2, result.stderr
    assert '--no-scan is valid only with --dry-run' in result.stderr
    calls = fake_bin.parent / 'docker_calls.log'
    assert not calls.exists() or 'build' not in calls.read_text(errors='replace')


def test_no_scan_is_in_the_usage(sandbox: Path, fake_bin: Path) -> None:
    result = _run(sandbox, fake_bin, ['--help'])
    assert '--no-scan' in result.stderr


# --- OS package refresh: a warm build cache must not replay an old `apt-get upgrade` ----------


def _refresh_values(fake_bin: Path) -> list[str]:
    values = []
    for build in _builds(fake_bin):
        words = build.split()
        pairs = [w.split('=', 1)[1] for w in words if w.startswith('OS_PACKAGES_REFRESH=')]
        assert len(pairs) == 1, f'build without exactly one OS_PACKAGES_REFRESH: {build}'
        assert words[words.index(f'OS_PACKAGES_REFRESH={pairs[0]}') - 1] == '--build-arg'
        values.append(pairs[0])
    return values


def test_every_build_gets_todays_utc_date_as_the_os_refresh_arg(
    sandbox: Path, fake_bin: Path
) -> None:
    result = _run(sandbox, fake_bin, ['--dry-run'])
    assert result.returncode == 0, result.stderr
    today = datetime.now(UTC).strftime('%Y-%m-%d')
    yesterday = (datetime.now(UTC) - timedelta(days=1)).strftime('%Y-%m-%d')
    values = _refresh_values(fake_bin)
    assert len(values) == 10  # every image the script builds
    assert set(values) <= {today, yesterday}  # tolerates a midnight rollover during the run
    assert len(set(values)) == 1
    assert f'OS_PACKAGES_REFRESH={values[0]}' in result.stderr


def test_os_refresh_can_be_pinned_for_a_reproducible_rebuild(sandbox: Path, fake_bin: Path) -> None:
    result = _run(
        sandbox, fake_bin, ['--dry-run', '--only', 'api,frame_engine', '--os-refresh', 'pin-7']
    )
    assert result.returncode == 0, result.stderr
    assert _refresh_values(fake_bin) == ['pin-7', 'pin-7']
    assert 'OS_PACKAGES_REFRESH=pin-7' in result.stderr


def test_an_empty_os_refresh_value_is_misuse(sandbox: Path, fake_bin: Path) -> None:
    result = _run(sandbox, fake_bin, ['--dry-run', '--os-refresh', ''])
    assert result.returncode == 2
    assert not (fake_bin.parent / 'docker_calls.log').exists()  # nothing was built


def test_usage_names_the_size_budget_check(sandbox: Path, fake_bin: Path) -> None:
    result = _run(sandbox, fake_bin, [])
    assert 'image_budgets.tsv' in result.stderr


def test_a_full_build_reports_an_image_past_its_budget_and_goes_on(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    budgets = tmp_path / 'tight.tsv'
    budgets.write_text('api\t-\t999\n')
    result = _run(sandbox, fake_bin, ['--dry-run'], {'IMAGE_BUDGETS_FILE': str(budgets)})
    assert result.returncode == 0, result.stderr
    assert 'OVER BUDGET api' in result.stderr
    assert 'reported, the build goes on' in result.stderr


def test_a_repeated_full_build_saves_no_image_whose_layers_were_measured(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    calls = tmp_path / 'docker_calls.log'
    for saves in (1, 0):
        calls.unlink(missing_ok=True)
        result = _run(sandbox, fake_bin, ['--dry-run'])
        assert result.returncode == 0, result.stderr
        assert 'image sizes within budget' in result.stderr
        assert len(re.findall(r'^save ', calls.read_text(), re.MULTILINE)) == saves


def test_a_full_build_within_the_shipped_budgets_passes(sandbox: Path, fake_bin: Path) -> None:
    result = _run(sandbox, fake_bin, ['--dry-run'])
    assert result.returncode == 0, result.stderr


def test_the_size_check_alone_reads_the_built_images_and_builds_nothing(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    budgets = tmp_path / 'tight.tsv'
    budgets.write_text('api\t-\t999\n')
    result = _run(
        sandbox, fake_bin, ['--sizes-only', '--local-tag-suffix', '-x'],
        {'IMAGE_BUDGETS_FILE': str(budgets), 'TRIVY_BIN': 'no-such-trivy'},
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert 'OVER BUDGET api (davidamacey/openprocessor:1.2.3-x)' in result.stderr
    assert not _builds(fake_bin)


def test_a_build_without_the_size_check_says_so_only_in_a_dry_run(
    sandbox: Path, fake_bin: Path
) -> None:
    result = _run(sandbox, fake_bin, ['--dry-run', '--no-sizes'])
    assert result.returncode == 0, result.stderr
    assert not [c for c in _docker_calls(fake_bin) if c.startswith('save ')]
    refused = _run(sandbox, fake_bin, ['--push', '--record', 'r.tsv', '--no-sizes'])
    assert refused.returncode == 2
    assert '--no-sizes is valid only with --dry-run' in refused.stderr
    assert _run(sandbox, fake_bin, ['--sizes-only', '--only', 'api']).returncode == 2


def test_images_are_built_side_by_side_and_one_failure_stops_the_release_after_the_others(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    """Two builds that each wait (bounded) until the other has started: one after another they would both fail."""
    docker = fake_bin / 'docker'
    docker.rename(fake_bin / 'docker-real')
    _write_shim(
        docker,
        f"""if [[ $1 == build ]]; then
    [[ "$*" != *docker/postgres/* ]] || exit 1
    echo started >> {tmp_path}/started
    for _ in $(seq 100); do (($(wc -l < {tmp_path}/started) >= 2)) && break; sleep 0.05; done
    (($(wc -l < {tmp_path}/started) >= 2)) || exit 1
fi
exec {fake_bin}/docker-real "$@\"""",
    )
    args = ['--dry-run', '--only', 'server,segmenter']
    result = _run(sandbox, fake_bin, args)
    assert result.returncode == 0, result.stderr
    record = str(_record(sandbox))
    result = _run(
        sandbox, fake_bin, ['--dry-run', '--only', 'server,postgres,segmenter', '--record', record]
    )
    assert result.returncode == 1, result.stderr
    assert 'one or more builds failed' in result.stderr
    assert result.stderr.count('audit clean') == 2
    assert not _record(sandbox).exists()
    assert not [c for c in _docker_calls(fake_bin) if c.startswith('push ')]


def test_a_subset_build_does_not_run_the_size_check(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    calls = tmp_path / 'docker_calls.log'
    result = _run(sandbox, fake_bin, ['--dry-run', '--only', 'api'])
    assert result.returncode == 0, result.stderr
    assert ' save ' not in f' {calls.read_text()}'


# --- --record: what is published is what was built and tested ------------------------------


def _record_rows(sandbox: Path) -> dict[str, tuple[str, str]]:
    rows = [line.split('\t') for line in _record(sandbox).read_text().splitlines()]
    return {svc: (image_id, commit) for svc, image_id, commit in rows}


def _head(sandbox: Path) -> str:
    return subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=sandbox, check=True, capture_output=True, text=True
    ).stdout.strip()


def _build_and_record(sandbox: Path, fake_bin: Path, only: str, *extra: str) -> None:
    args = ['--dry-run', '--only', only, '--record', str(_record(sandbox)), *extra]
    result = _run(sandbox, fake_bin, args)
    assert result.returncode == 0, result.stderr
    (fake_bin.parent / 'docker_calls.log').unlink()


def _publish(sandbox: Path, fake_bin: Path, mode: str, only: str):
    return _run(sandbox, fake_bin, [mode, '--only', only, '--record', str(_record(sandbox))])


def _assert_nothing_published(sandbox: Path, fake_bin: Path) -> None:
    log = fake_bin.parent / 'docker_calls.log'
    calls = log.read_text().splitlines() if log.exists() else []
    assert not [c for c in calls if c.startswith(('push ', 'build '))]
    assert not [c for c in calls if c.startswith('tag ') and ' davidamacey/' in c]
    assert not (sandbox / 'images.lock').exists()


def test_a_recorded_build_names_each_image_its_id_and_the_commit(
    sandbox: Path, fake_bin: Path
) -> None:
    _build_and_record(
        sandbox, fake_bin, 'api,server', '--namespace', 'op-local', '--local-tag-suffix', '-r3-x'
    )
    rows = _record_rows(sandbox)
    assert set(rows) == {'api', 'server'}
    assert rows['api'][0] != rows['server'][0]
    assert all(i.startswith('sha256:') and c == _head(sandbox) for i, c in rows.values())


def test_push_publishes_the_recorded_images_without_building(sandbox: Path, fake_bin: Path) -> None:
    """The round builds under its own namespace and tag; the push names those same images for the release."""
    _build_and_record(
        sandbox, fake_bin, 'api,server', '--namespace', 'op-local', '--local-tag-suffix', '-r3-x'
    )
    rows = _record_rows(sandbox)
    result = _publish(sandbox, fake_bin, '--push', 'api,server')
    assert result.returncode == 0, result.stderr
    calls = _docker_calls(fake_bin)
    assert not [c for c in calls if c.startswith('build ')]
    assert f'tag {rows["api"][0]} davidamacey/openprocessor:1.2.3' in calls
    assert f'tag {rows["server"][0]} davidamacey/openprocessor-server:1.2.3' in calls
    assert 'push davidamacey/openprocessor:1.2.3' in calls
    assert 'api=davidamacey/openprocessor:1.2.3@sha256:' in (sandbox / 'images.lock').read_text()


def test_retag_names_the_recorded_images_and_publishes_nothing(
    sandbox: Path, fake_bin: Path
) -> None:
    _build_and_record(sandbox, fake_bin, 'api', '--namespace', 'op-local')
    image_id = _record_rows(sandbox)['api'][0]
    result = _publish(sandbox, fake_bin, '--retag', 'api')
    assert result.returncode == 0, result.stderr
    calls = _docker_calls(fake_bin)
    assert f'tag {image_id} davidamacey/openprocessor:1.2.3' in calls
    assert not [c for c in calls if c.startswith(('push ', 'build ', 'pull '))]
    assert not (sandbox / 'images.lock').exists()


@pytest.mark.parametrize('mode', ['--push', '--retag'])
def test_a_service_without_a_record_is_refused_by_name(
    sandbox: Path, fake_bin: Path, mode: str
) -> None:
    _build_and_record(sandbox, fake_bin, 'api')
    result = _publish(sandbox, fake_bin, mode, 'api,server')
    assert result.returncode == 1, result.stderr
    assert 'server: no record' in result.stderr
    _assert_nothing_published(sandbox, fake_bin)


def test_a_missing_record_file_is_refused(sandbox: Path, fake_bin: Path) -> None:
    result = _publish(sandbox, fake_bin, '--push', 'api')
    assert result.returncode == 1, result.stderr
    assert 'api: no record' in result.stderr
    _assert_nothing_published(sandbox, fake_bin)


def test_a_record_of_another_commit_is_refused(sandbox: Path, fake_bin: Path) -> None:
    _build_and_record(sandbox, fake_bin, 'api')
    (sandbox / 'NOTES').write_text('after the tested build\n')
    subprocess.run(['git', 'add', 'NOTES'], cwd=sandbox, check=True)
    subprocess.run(['git', 'commit', '-q', '-m', 'later'], cwd=sandbox, check=True)
    result = _publish(sandbox, fake_bin, '--push', 'api')
    assert result.returncode == 1, result.stderr
    assert 'api: recorded build is of commit' in result.stderr
    _assert_nothing_published(sandbox, fake_bin)


def test_an_image_that_changed_since_the_record_is_refused(sandbox: Path, fake_bin: Path) -> None:
    """The record's images are held under op-local/<image>:<version>-tested, so a round's cleanup cannot remove
    them; a hold tag that names another image (or none) stops the push."""
    _build_and_record(sandbox, fake_bin, 'api,server')
    subprocess.run(
        [
            str(fake_bin / 'docker'),
            'tag',
            'sha256:' + 'f' * 64,
            'op-local/openprocessor-server:1.2.3-tested',
        ],
        check=True,
    )
    result = _publish(sandbox, fake_bin, '--push', 'api,server')
    assert result.returncode == 1, result.stderr
    assert (
        'server: op-local/openprocessor-server:1.2.3-tested is not the recorded image'
        in result.stderr
    )
    _assert_nothing_published(sandbox, fake_bin)


def test_a_failed_recorded_build_removes_the_old_record(sandbox: Path, fake_bin: Path) -> None:
    _build_and_record(sandbox, fake_bin, 'api')
    docker = fake_bin / 'docker'
    docker.rename(fake_bin / 'docker-real')
    _write_shim(docker, f'[[ $1 != build ]] || exit 1\nexec {fake_bin}/docker-real "$@"')
    result = _run(
        sandbox, fake_bin, ['--dry-run', '--only', 'api', '--record', str(_record(sandbox))]
    )
    assert result.returncode == 1
    assert not _record(sandbox).exists()


@pytest.mark.parametrize(
    ('args', 'message'),
    [
        (['--push', '--only', 'api'], '--push needs --record'),
        (['--retag', '--only', 'api'], '--retag needs --record'),
        (['--push', '--record', ''], '--push needs --record'),
        (['--scan-only', '--record', 'r.tsv'], '--record goes with --dry-run, --retag or --push'),
        (
            ['--push', '--record', 'r.tsv', '--os-refresh', 'x'],
            '--os-refresh and --rev are build options',
        ),
        (
            ['--retag', '--record', 'r.tsv', '--rev', 'HEAD'],
            '--os-refresh and --rev are build options',
        ),
    ],
)
def test_record_flag_misuse(sandbox: Path, fake_bin: Path, args: list[str], message: str) -> None:
    result = _run(sandbox, fake_bin, args)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr


# --- --scan-only: the round scans the images it already built -----------------


def test_scan_only_scans_the_built_image_and_builds_nothing(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    log = tmp_path / 'trivy.calls'
    _write_shim(fake_bin / 'trivy', f'echo "$@" >> {log}; exit 0')
    result = _run(sandbox, fake_bin, ['--scan-only', '--only', 'api', '--local-tag-suffix', '-x'])
    assert result.returncode == 0, result.stderr
    assert 'openprocessor:1.2.3-x' in log.read_text()
    calls = (fake_bin.parent / 'docker_calls.log').read_text()
    assert not [ln for ln in calls.splitlines() if ln.startswith(('build', 'push'))]


def test_scan_only_fails_on_a_finding(sandbox: Path, fake_bin: Path) -> None:
    _trivy_shim(fake_bin, 'exit 10')
    result = _run(sandbox, fake_bin, ['--scan-only', '--only', 'api'])
    assert result.returncode == 1, result.stderr


def test_scan_only_fails_on_an_image_that_was_not_built(sandbox: Path, fake_bin: Path) -> None:
    _write_shim(fake_bin / 'docker', 'exit 1')
    result = _run(sandbox, fake_bin, ['--scan-only', '--only', 'api'])
    assert result.returncode == 1, result.stderr
    assert 'not built' in result.stderr


def test_the_database_is_updated_once_and_each_scan_reads_it_from_a_cache_of_its_own(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    log = tmp_path / 'trivy.calls'
    # a scan sees the database through its own folder, and never updates it
    _write_shim(
        fake_bin / 'trivy',
        f"""echo "$@" >> {log}
while (($# > 0)); do [[ $1 != --cache-dir ]] || cache=$2; [[ $1 != --download-db-only ]] || update=1; shift; done
if [[ -n ${{update:-}} ]]; then mkdir -p "$cache/db"; echo new > "$cache/db/metadata.json"; exit 0; fi
grep -q new $cache/db/metadata.json""",
    )
    result = _run(sandbox, fake_bin, ['--scan-only', '--report-dir', str(tmp_path / 'reports')])
    assert result.returncode == 0, result.stderr
    calls = log.read_text().splitlines()
    assert '--download-db-only' in calls[0]
    assert not any('--download-db-only' in c for c in calls[1:])
    assert all('--skip-db-update' in c for c in calls[1:])
    caches = set(re.findall(r'--cache-dir (\S+)', ' '.join(calls[1:])))
    assert len(caches) == 10
    assert len(calls) == 1 + 2 * 10


def test_a_failed_database_update_fails_the_gate_and_every_image(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    results = tmp_path / 'results.tsv'
    _write_shim(fake_bin / 'trivy', '[[ "$*" != *--download-db-only* ]]')
    args = ['--scan-only', '--only', 'api,server', '--scan-results', str(results)]
    result = _run(sandbox, fake_bin, args)
    assert result.returncode == 1, result.stderr
    assert 'scan ERROR' in result.stderr
    assert results.read_text() == 'api\t1\nserver\t1\n'


def test_scans_run_side_by_side_within_the_limit_and_each_result_is_its_own(
    sandbox: Path, fake_bin: Path, tmp_path: Path
) -> None:
    results, running = tmp_path / 'results.tsv', tmp_path / 'running'
    running.mkdir()
    # the first two scans meet: each waits until it has seen the other (bounded), then leaves
    _trivy_shim(
        fake_bin,
        f"""touch {running}/$$; ls {running} | wc -l >> {tmp_path}/seen
for _ in $(seq 100); do [[ $(cat {tmp_path}/seen) == *2* ]] && break; sleep 0.05; done
echo "analysis of ${{@: -1}}"; sleep 0.1; rm {running}/$$
[[ "$*" != *openprocessor-server:* ]] || exit 10""",
    )
    args = ['--scan-only', '--only', 'api,server,ml,postgres', '--scan-results', str(results)]
    result = _run(sandbox, fake_bin, args, {'RELEASE_JOBS': '2'})
    assert result.returncode == 1, result.stderr
    assert results.read_text() == 'api\t0\nserver\t1\nml\t0\npostgres\t0\n'
    seen = [int(n) for n in (tmp_path / 'seen').read_text().split()]
    assert max(seen) == 2
    # the output of an image stands together: its start, its analysis, its outcome
    lines = [ln for ln in result.stderr.splitlines() if 'mode=scan' not in ln]
    for name in ('openprocessor:', 'openprocessor-server:', 'openprocessor-ml:'):
        at = [i for i, ln in enumerate(lines) if f'/{name}' in ln]
        assert at == list(range(at[0], at[0] + 3)), lines


def test_scan_only_without_trivy_is_refused(sandbox: Path, fake_bin: Path) -> None:
    result = _run(
        sandbox, fake_bin, ['--scan-only', '--only', 'api'], {'TRIVY_BIN': 'no-such-trivy'}
    )
    assert result.returncode == 3, result.stderr
