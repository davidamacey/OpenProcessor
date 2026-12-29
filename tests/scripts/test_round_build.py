"""The build phase of the test round (`scripts/test/lib/round_build.sh`): the image build, the scan item with its
cache, the OS refresh pin, and the preflight inputs a tier needs. Nothing here runs a tier or a container."""

from __future__ import annotations

import hashlib
import os
import subprocess
from typing import TYPE_CHECKING

import pytest

from tests.scripts.test_round_sh import SCRIPTS, command_lines, full_plan, run_round, sandbox


if TYPE_CHECKING:
    from pathlib import Path


__all__ = ['full_plan', 'sandbox']  # fixtures of the round tests, used by name below


def _bash(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', script],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _scan_sandbox(root: Path, cache: Path) -> Path:
    """A sandbox with the two files the api image's scan hashes, and an inputs file naming the cache."""
    (root / 'Dockerfile').write_text('FROM base@sha256:aa\nCOPY requirements/requirements.txt .\n')
    (root / 'requirements').mkdir()
    (root / 'requirements' / 'requirements.txt').write_text('a==1\n')
    subprocess.run(['git', '-C', str(root), 'add', '-A'], check=True)
    inputs = root.parent / 'inputs.env'
    inputs.write_text(f'OP_R3_SCAN_CACHE={cache}\n')
    return inputs


def _static_hash(root: Path, key: str) -> str:
    done = _bash(
        f'ROOT={root}; source {root}/scripts/lib/image_keys.sh; '
        f'source {root}/scripts/test/lib/round_build.sh; scan_static_hash {key}'
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _scan_lines(stdout: str) -> dict[str, str]:
    """{image key: the command line that scans it}."""
    lines = [ln for ln in command_lines(stdout) if ln.startswith('[build-scan] ')]
    return {
        k: ln
        for ln in lines
        for k in ln.replace('\\', '').split(' --only ')[1].split()[0].split(',')
    }


def test_the_image_build_never_scans_and_the_scan_is_listed_once(full_plan: str) -> None:
    build = next(ln for ln in command_lines(full_plan) if '] build-and-audit:' in ln)
    assert ' --no-scan --no-sizes ' in build
    assert '/built-images.tsv' in build.split(' --record ')[1]  # what a release push publishes
    sizes = [ln for ln in command_lines(full_plan) if ln.startswith('[build-sizes] ')]
    assert len(sizes) == 1
    assert '--sizes-only ' in sizes[0]
    assert '--local-tag-suffix -r3-' in sizes[0]
    assert full_plan.splitlines().count('== build item scan') == 1
    scans = _scan_lines(full_plan)
    assert {'api', 'cropwright', 'postgres'} <= set(scans)
    assert len(set(scans.values())) == 1  # one call: the release script runs the scans side by side
    for line in scans.values():
        assert '--scan-only ' in line
        assert '--local-tag-suffix -r3-' in line


def test_an_image_whose_scan_inputs_are_unchanged_is_not_scanned_unless_always(
    sandbox: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / 'scan_cache.tsv'
    inputs = _scan_sandbox(sandbox, cache)
    cache.write_text(f'api\t{_static_hash(sandbox, "api")}\tos\t2026-01-01\n')
    args = ('--dry-run', '--only', 'py-live', '--inputs', str(inputs))
    monkeypatch.delenv('ROUND_SCAN', raising=False)
    done = run_round(sandbox, *args, check_returncode=True)
    assert 'api' not in _scan_lines(done.stdout)
    assert 'export' in _scan_lines(done.stdout)
    assert 'api: scan skipped: inputs unchanged since 2026-01-01' in done.stdout
    monkeypatch.setenv('ROUND_SCAN', 'always')
    done = run_round(sandbox, *args, check_returncode=True)
    assert 'api' in _scan_lines(done.stdout)
    monkeypatch.delenv('ROUND_SCAN')
    (sandbox / 'requirements' / 'requirements.txt').write_text('a==2\n')
    subprocess.run(['git', '-C', str(sandbox), 'add', '-A'], check=True)
    done = run_round(sandbox, *args, check_returncode=True)
    assert 'api' in _scan_lines(done.stdout)


def test_an_unknown_scan_mode_stops_the_plan(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('ROUND_SCAN', 'never')
    done = run_round(sandbox, '--dry-run', '--only', 'py-live')
    assert done.returncode == 2
    assert 'ROUND_SCAN' in done.stderr


@pytest.mark.parametrize(
    ('packages', 'scan_rc', 'skipped', 'kept'),
    [
        ('pkg 1', 0, True, True),
        ('pkg 2', 0, False, True),
        ('pkg 2', 1, False, False),
    ],
    ids=['same packages', 'new packages pass', 'new packages fail'],
)
def test_the_scan_compares_the_package_list_and_records_only_a_pass(
    sandbox: Path, tmp_path: Path, packages: str, scan_rc: int, skipped: bool, kept: bool
) -> None:
    cache, out, bindir = tmp_path / 'cache.tsv', tmp_path / 'out', tmp_path / 'bin'
    _scan_sandbox(sandbox, cache)
    (out / '.built').mkdir(parents=True)
    (out / '.built' / 'images').touch()
    bindir.mkdir()
    docker = bindir / 'docker'
    docker.write_text('#!/bin/bash\necho "$FAKE_PACKAGES"\n')
    docker.chmod(0o755)
    old_os = hashlib.sha256(b'pkg 1\n').hexdigest()
    cache.write_text(f'api\t{_static_hash(sandbox, "api")}\t{old_os}\t2026-01-01\n')
    before = cache.read_text()
    done = _bash(
        f'ROOT={sandbox}; OUT={out}; DRY=0; ROUND_SUFFIX=-x; ROUND_IMAGE_TAG=1-x; LAST_RC=0\n'
        f'source {sandbox}/scripts/lib/image_keys.sh\n'
        f'source {sandbox}/scripts/test/lib/round_build.sh\n'
        'round_image() { echo "img-$1"; }\n'
        f'input_value() {{ [[ $1 == OP_R3_SCAN_CACHE ]] && echo {cache}; }}\n'
        'stepn() { echo "STEP $1 $*"; LAST_RC=$FAKE_RC; printf "api\\t$FAKE_RC\\n" > "$OUT/trivy/results.tsv"; }\n'
        'image_keys() { echo api; }\n'
        'build_scan\n',
        PATH=f'{bindir}:{os.environ["PATH"]}',
        FAKE_PACKAGES=packages,
        FAKE_RC=str(scan_rc),
    )
    assert done.returncode == 0, done.stderr
    assert ('--only api ' not in done.stdout) == skipped
    assert (out / '.built' / 'images').exists() == kept
    if skipped or scan_rc != 0:
        assert cache.read_text() == before
    else:
        new_os = hashlib.sha256(b'pkg 2\n').hexdigest()
        assert cache.read_text().split('\t')[2] == new_os
        assert len(cache.read_text().splitlines()) == 1


@pytest.mark.parametrize(
    ('rows', 'rc', 'recorded', 'kept'),
    [
        ('api\\t0\\nserver\\t0\\n', 0, ['api', 'server'], True),
        ('api\\t0\\nserver\\t1\\n', 1, ['api'], False),
        ('api\\t0\\n', 0, ['api'], False),
        ('', 124, [], False),
    ],
    ids=['both pass', 'one has a finding', 'one has no result', 'the scan was stopped'],
)
def test_each_image_is_recorded_by_its_own_scan_result(
    sandbox: Path, tmp_path: Path, rows: str, rc: int, recorded: list[str], kept: bool
) -> None:
    cache, out = tmp_path / 'cache.tsv', tmp_path / 'out'
    (out / '.built').mkdir(parents=True)
    (out / '.built' / 'images').touch()
    (out / 'trivy').mkdir()
    (out / 'trivy' / 'results.tsv').write_text('api\t0\nserver\t0\n')  # of an earlier attempt
    done = _bash(
        f'ROOT={sandbox}; OUT={out}; DRY=0; ROUND_SUFFIX=-x\n'
        f'source {sandbox}/scripts/lib/image_keys.sh\n'
        f'source {sandbox}/scripts/test/lib/round_build.sh\n'
        'scan_static_hash() { echo s; }\nscan_packages_hash() { echo p; }\n'
        f'input_value() {{ echo {cache}; }}\n'
        f'stepn() {{ LAST_RC={rc}; [[ -z "{rows}" ]] || printf "{rows}" > "$OUT/trivy/results.tsv"; }}\n'
        'image_keys() { echo api server; }\n'
        'build_scan\n'
    )
    assert done.returncode == 0, done.stderr
    lines = cache.read_text().splitlines() if cache.exists() else []
    assert [ln.split('\t')[0] for ln in lines] == recorded
    assert (out / '.built' / 'images').exists() == kept


@pytest.mark.parametrize(('mode', 'kept'), [('', True), ('always', False)])
def test_scan_always_reopens_a_finished_scan_in_a_kept_out(
    tmp_path: Path, mode: str, kept: bool
) -> None:
    (tmp_path / '.built').mkdir()
    marker = tmp_path / '.built' / 'scan'
    marker.touch()
    done = _bash(
        f'OUT={tmp_path}; DRY=0; source {SCRIPTS}/lib/round_build.sh; scan_reopen',
        ROUND_SCAN=mode,
    )
    assert done.returncode == 0, done.stderr
    assert marker.exists() == kept


def test_the_os_refresh_pin_comes_from_the_inputs_and_the_final_scan_ignores_it(
    sandbox: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = tmp_path / 'inputs.env'
    inputs.write_text('OP_R3_OS_REFRESH=2026-11-24T1500\n')
    args = ('--dry-run', '--only', 'py-live', '--inputs', str(inputs))
    monkeypatch.delenv('ROUND_SCAN', raising=False)
    done = run_round(sandbox, *args, check_returncode=True)
    build = next(ln for ln in command_lines(done.stdout) if '] build-and-audit:' in ln)
    assert '--os-refresh 2026-11-24T1500' in build
    monkeypatch.setenv('ROUND_SCAN', 'always')
    done = run_round(sandbox, *args, check_returncode=True)
    assert '--os-refresh' not in done.stdout


def test_the_device_tier_takes_a_small_timing_budget(full_plan: str) -> None:
    line = next(
        ln for ln in command_lines(full_plan) if ln.startswith('[rust-gpu-device] runner')
    ).replace('\\', '')
    assert 'export OP_PERMODEL_BUDGET_MS=2000; scripts/test/gpu_device_tests.sh' in line


def _preflight_fails(snippet: str, **env: str) -> subprocess.CompletedProcess[str]:
    return _bash(f'source {SCRIPTS}/lib/round_preflight.sh\n{snippet}', **env)


@pytest.mark.parametrize(
    ('value', 'selected', 'fails'),
    [
        ('', 'fe-live', 1),
        ('empty', 'fe-live', 1),
        ('blank', 'fe-live', 1),
        ('set', 'fe-live', 0),
        ('', 'py-live', 0),
    ],
)
def test_a_browser_tier_needs_the_face_set(
    tmp_path: Path, value: str, selected: str, fails: int
) -> None:
    (tmp_path / 'empty').mkdir()
    (tmp_path / 'set').mkdir()
    (tmp_path / 'set' / 'labels.jsonl').write_text('{}\n')
    (tmp_path / 'blank').mkdir()
    (tmp_path / 'blank' / 'labels.jsonl').touch()
    faces = str(tmp_path / value) if value else ''
    done = _preflight_fails(
        f'tier_selected() {{ [[ $1 == {selected} ]]; }}\n'
        f'input_value() {{ echo "{faces}"; }}\n'
        'INPUTS_FILE=i.env; pf_seed_faces; echo "fails=$PREFLIGHT_FAILS"'
    )
    assert f'fails={fails}' in done.stdout, done.stderr
    if fails:
        assert 'OP_R3_SEED_FACES' in done.stderr


def test_the_preflight_does_not_want_the_scan_cache_to_exist_yet(tmp_path: Path) -> None:
    inputs = tmp_path / 'inputs.env'
    inputs.touch()
    done = _preflight_fails(
        f'INPUTS_FILE={inputs}; INPUT_NAMES=(OP_R3_SCAN_CACHE)\n'
        f'declare -A INPUT_RAW=([OP_R3_SCAN_CACHE]={tmp_path}/not/yet.tsv)\n'
        'tier_names() { :; }\n'
        'pf_inputs; echo "fails=$PREFLIGHT_FAILS"'
    )
    assert 'fails=0' in done.stdout, done.stderr


@pytest.mark.parametrize(
    ('mode', 'scanned', 'wanted'), [('', False, 1), ('', True, 0), ('always', True, 1)]
)
def test_the_preflight_asks_for_trivy_only_when_a_scan_can_run(
    tmp_path: Path, mode: str, scanned: bool, wanted: int
) -> None:
    (tmp_path / '.built').mkdir()
    if scanned:
        (tmp_path / '.built' / 'scan').touch()
    done = _preflight_fails(
        f'OUT={tmp_path}; pf_needed() {{ return 0; }}\npf_scan_can_run; echo "can=$((1 - $?))"',
        ROUND_SCAN=mode,
    )
    assert f'can={wanted}' in done.stdout, done.stderr
