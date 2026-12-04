"""Non-dry-run lifecycle through accepting shims: install, re-run, repair,
rollback, uninstall and purge. The docker shim accepts state-changing calls
here (allow_mutations) and records every one of them, so these tests check
what the installer actually tells Docker to do, in order.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from typing import TYPE_CHECKING

import pytest
from installer_harness import PROJECT, RELEASE, REPO_ROOT, fake_digest


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed


BUNDLE = REPO_ROOT / 'scripts/release/build_deploy_bundle.sh'

PLAN_FILES = [
    'yolov11_small_trt_end2end/1/model.plan',
    'mobileclip2_s2_image_encoder/1/model.plan',
    'mobileclip2_s2_text_encoder/1/model.plan',
    'scrfd_10g_bnkps/1/model.plan',
    'arcface_w600k_r50/1/model.plan',
    'scrfd_10g_bnkps_uint8/1/model.plan',
    'arcface_w600k_r50_uint8/1/model.plan',
    'paddleocr_det_trt_uint8/1/model.plan',
    'paddleocr_rec_trt_uint8/1/model.plan',
]


def install(shimmed: Shimmed, *extra: str, tiers: str = 'core', **env: str):
    shimmed.flag('allow_mutations')
    env.setdefault('OP_HEALTH_TIMEOUT', '1')
    return shimmed.run(
        [
            '--unattended',
            '--dir',
            'inst',
            '--project',
            PROJECT,
            '--version',
            RELEASE,
            '--tiers',
            tiers,
            *extra,
        ],
        **env,
    )


def reset_mutations(shimmed: Shimmed) -> None:
    (shimmed.state / 'mutations.log').unlink(missing_ok=True)


def index_of(lines: list[str], needle: str) -> int:
    for i, ln in enumerate(lines):
        if needle in ln:
            return i
    raise AssertionError(f'{needle!r} never happened:\n' + '\n'.join(lines))


# What the shimmed nvidia-smi answers to the compute_cap query (the stamp must match it).
SHIM_COMPUTE_CAP = '8.6'

# engine model -> the ONNX its build stamp hashes
ONNX_OF_ENGINE = {
    'yolov11_small_trt_end2end': 'models/yolov11_small_end2end/1/model.onnx',
    'mobileclip2_s2_image_encoder': 'pytorch_models/mobileclip2_s2_image_encoder.onnx',
    'mobileclip2_s2_text_encoder': 'pytorch_models/mobileclip2_s2_text_encoder.onnx',
    'scrfd_10g_bnkps': 'pytorch_models/scrfd_10g_bnkps.onnx',
    'arcface_w600k_r50': 'pytorch_models/arcface_w600k_r50.onnx',
    'scrfd_10g_bnkps_uint8': 'pytorch_models/scrfd_10g_bnkps.onnx',
    'arcface_w600k_r50_uint8': 'pytorch_models/arcface_w600k_r50.onnx',
    'paddleocr_det_trt_uint8': 'pytorch_models/paddleocr/ppocrv6_det_medium.onnx',
    'paddleocr_rec_trt_uint8': 'pytorch_models/paddleocr/ppocrv6_rec_medium.onnx',
}


def fake_engines(inst: Path) -> None:
    """Engines plus the build stamps and ONNX files a real build leaves (shimmed docker builds none)."""
    for rel in PLAN_FILES:
        p = inst / 'models' / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('engine')
    rows = []
    for model, rel in ONNX_OF_ENGINE.items():
        onnx = inst / rel
        onnx.parent.mkdir(parents=True, exist_ok=True)
        onnx.write_bytes(b'onnx')
        sha = hashlib.sha256(b'onnx').hexdigest()
        ws = 8 if model in {'paddleocr_rec_trt_uint8', 'pe_image_encoder'} else 4
        flags = f'trt-python-api target=default workspace={ws}G'
        if model == 'yolov11_small_trt_end2end':  # the detector's stamp names its export recipe
            flags += ' recipe=fused-v1'
        if model.startswith('paddleocr_'):  # so does the OCR pair's (the PP-OCRv6 medium pin)
            flags += ' recipe=ppocrv6-medium-v1'
        flags += f' onnx={rel}'
        rows.append(f'{model}\tfp16\t\tv110100\t{SHIM_COMPUTE_CAP}\t{sha}\t{flags}\n')
    (inst / '.install' / 'precision.tsv').write_text(''.join(rows))


def test_install_performs_every_step_in_order(shimmed: Shimmed) -> None:
    result = install(shimmed)
    assert result.returncode == 0, result.stderr[-3000:]
    assert f'OpenProcessor {RELEASE} is installed and healthy' in result.stdout
    # the export image stays (re-exports need it); the summary says how to reclaim its space
    assert re.search(r'docker image rm \S*openprocessor-export\S*', result.stdout)
    m = shimmed.mutating_docker_calls()
    pull = index_of(m, 'docker pull davidamacey/openprocessor-triton@sha256:')
    # the export image is pulled (and digest-verified) up front, not on the first `run`
    index_of(m, 'docker pull davidamacey/openprocessor-export@sha256:')
    probe = index_of(m, 'docker run --rm --gpus device=0 --entrypoint nvidia-smi')
    triton = index_of(m, ' up -d triton-server')
    preflight = index_of(m, 'python -m export.preflight')
    yolo = index_of(m, 'export/ultralytics_export.py')
    up = index_of(m, ' up -d --remove-orphans')
    probes = index_of(m, ' exec -T api-py python -c')
    places = index_of(m, 'api-py python -m scripts.library.install_places')
    assert pull < probe < triton < preflight < yolo < up < probes < places
    for line in m:
        if 'docker compose' in line:
            assert f' -p {PROJECT} ' in line, line
    state = (shimmed.root / 'inst' / '.install' / 'state.json').read_text()
    assert '"health": "ok"' in state
    assert '"yolo": {"status": "ok"' in state
    log = shimmed.root / 'inst' / '.install' / 'logs' / 'yolo_export.log'
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    assert stat.S_IMODE(log.parent.stat().st_mode) == 0o700


def test_a_failed_place_name_load_warns_and_does_not_fail_the_install(shimmed: Shimmed) -> None:
    shimmed.flag('places_fail')
    result = install(shimmed)
    assert result.returncode == 0, result.stderr[-3000:]
    assert 'places: not loaded' in result.stdout + result.stderr
    assert f'OpenProcessor {RELEASE} is installed and healthy' in result.stdout


def test_place_names_are_not_loaded_into_an_unhealthy_stack(shimmed: Shimmed) -> None:
    shimmed.flag('health_down')
    result = install(shimmed, '--skip-models')
    assert result.returncode == 8
    assert 'places: not loaded' in result.stdout + result.stderr
    assert not [
        ln for ln in shimmed.mutating_docker_calls() if 'scripts.library.install_places' in ln
    ]


def test_digest_mismatch_after_pull_stops_before_anything_starts(shimmed: Shimmed) -> None:
    shimmed.flag('pull_bad_digest')
    result = install(shimmed)
    assert result.returncode == 7
    assert 'digest mismatch' in result.stderr
    assert not [ln for ln in shimmed.mutating_docker_calls() if ' up ' in f'{ln} ']


def test_unhealthy_stack_exits_8_and_never_claims_success(shimmed: Shimmed) -> None:
    shimmed.flag('health_down')
    result = install(shimmed, '--skip-models')
    assert result.returncode == 8
    assert 'installed and healthy' not in result.stdout
    assert 'health: ' in result.stderr


def test_wrong_vlm_model_served_fails_health(shimmed: Shimmed) -> None:
    tok = shimmed.root / 'tok'
    tok.write_text('hf_TESTSECRET1234567890\n')
    tok.chmod(0o600)
    result = install(shimmed, '--skip-models', tiers='vlm', SHIM_VLM_ROOT='someone/else')
    assert result.returncode == 8
    assert 'vlm not serving local-vlm' in result.stderr


def test_no_start_starts_nothing(shimmed: Shimmed) -> None:
    result = install(shimmed, '--no-start')
    assert result.returncode == 0, result.stderr
    assert not [
        ln
        for ln in shimmed.mutating_docker_calls()
        if ' up ' in f'{ln} ' or ' run --rm --no-deps' in ln
    ]
    assert 'Nothing was started' in result.stdout


def test_image_tag_mode_runs_local_images_without_pulling(shimmed: Shimmed) -> None:
    images = shimmed.state / 'images'
    images.mkdir()
    for name in (
        'openprocessor',
        'openprocessor-server',
        'openprocessor-export',
        'openprocessor-triton',
        'openprocessor-frame-engine',
        'openprocessor-media',
    ):
        (images / f'opinst_{name}_localtest').write_text(f'opinst/{name}@sha256:{"0" * 64}\n')
    result = install(shimmed, '--image-tag', 'localtest', OP_IMAGE_REPO='opinst')
    assert result.returncode == 0, result.stderr[-2000:]
    pulls = [ln for ln in shimmed.mutating_docker_calls() if ln.startswith('docker pull')]
    # Our images come from the local build and the core tier has no third-party image: nothing is pulled.
    assert pulls == []
    assert 'UNPINNED' in result.stderr


def test_rerun_skips_up_to_date_groups_and_repair_rebuilds_only_the_missing_one(
    shimmed: Shimmed,
) -> None:
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    fake_engines(inst)
    reset_mutations(shimmed)
    again = install(shimmed)
    assert again.returncode == 0, again.stderr[-2000:]
    assert 'group yolo: up to date, skipped' in again.stdout
    assert not [ln for ln in shimmed.mutating_docker_calls() if 'ultralytics_export.py' in ln]

    (inst / 'models' / PLAN_FILES[0]).unlink()
    reset_mutations(shimmed)
    repair = shimmed.run(['--repair', '--unattended', '--dir', 'inst'], OP_HEALTH_TIMEOUT='1')
    assert repair.returncode == 0, repair.stderr[-2000:]
    m = shimmed.mutating_docker_calls()
    assert [ln for ln in m if 'ultralytics_export.py' in ln]
    assert not [ln for ln in m if 'export_mobileclip' in ln or 'export_scrfd' in ln]
    assert all(f' -p {PROJECT} ' in ln for ln in m if 'docker compose' in ln)


def _w13_ocr_stamps(inst: Path) -> None:
    """The OCR rows as the w13 images left them: no recipe, no onnx= token."""
    ledger = inst / '.install' / 'precision.tsv'
    rows = []
    for line in ledger.read_text().splitlines():
        keep = re.sub(r' recipe=\S+| onnx=\S+', '', line) if line.startswith('paddleocr_') else line
        rows.append(keep + '\n')
    ledger.write_text(''.join(rows))


def test_an_upgrade_rebuilds_the_ocr_engines_a_new_pin_made_stale(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    fake_engines(inst)
    _w13_ocr_stamps(inst)
    reset_mutations(shimmed)
    again = install(shimmed)
    assert again.returncode == 0, again.stderr[-2000:]
    assert 'group ocr: engine stamp is stale' in again.stdout
    assert 'group yolo: up to date, skipped' in again.stdout
    m = shimmed.mutating_docker_calls()
    assert [ln for ln in m if 'export_paddleocr_det.py' in ln]
    assert not [ln for ln in m if 'ultralytics_export.py' in ln]


def test_an_upgrade_whose_ocr_rebuild_fails_completes_and_names_the_repair(
    shimmed: Shimmed,
) -> None:
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    fake_engines(inst)
    _w13_ocr_stamps(inst)
    shimmed.flag('ocr_export_fail')
    reset_mutations(shimmed)
    again = install(shimmed)
    out = again.stdout + again.stderr
    assert again.returncode == 0, out[-2000:]
    assert 'is installed and healthy' in again.stdout
    assert 'stale: paddleocr_det_trt_uint8' in out
    assert 'STALE model groups' in out
    assert 'rebuild: ./openprocessor models repair --only ocr' in out
    assert '"ocr": {"status": "stale"' in (inst / '.install' / 'state.json').read_text()


def test_repair_needs_an_existing_install(shimmed: Shimmed) -> None:
    result = shimmed.run(['--repair', '--unattended', '--dir', 'inst'])
    assert result.returncode != 0
    assert 'needs an existing install' in result.stderr


def test_rollback_restores_the_newest_backup(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    env = inst / '.env'
    original = env.read_text()
    assert install(shimmed, '--port-base', '4970').returncode == 0
    assert 'API_PORT=4973' in env.read_text()
    reset_mutations(shimmed)
    result = shimmed.run(['--rollback', '--unattended', '--dir', 'inst'])
    assert result.returncode == 0, result.stderr[-2000:]
    assert env.read_text() == original
    assert [
        ln
        for ln in shimmed.mutating_docker_calls()
        if ln.endswith(' up -d --remove-orphans') and f'-p {PROJECT} ' in ln
    ]
    assert list((inst / '.install' / 'rollback-undo').iterdir())


def _add_release(shimmed: Shimmed, tmp_path: Path, ref: str) -> None:
    """A second fake release, same files, published under another tag."""
    release = tmp_path / 'rel'
    if not release.exists():
        shutil.copytree(shimmed.release, release)
        shimmed.release = release
    src = release / 'raw' / RELEASE
    subprocess.run(
        ['bash', str(BUNDLE), ref, str(src), str(release / 'assets' / ref)],
        check=True,
        capture_output=True,
        env={**os.environ, 'ALLOW_UNPINNED_LOCK': '0'},
    )
    shutil.copytree(src, release / 'raw' / ref)


def _installed_version(inst: Path) -> str:
    return json.loads((inst / '.install' / 'state.json').read_text())['version']


def test_rollback_skips_same_version_backups(shimmed: Shimmed, tmp_path: Path) -> None:
    # Review s5: v9.9.9 -> v9.9.10, then a same-version re-run (another
    # backup, of v9.9.10). Rollback must land on v9.9.9, not v9.9.10.
    _add_release(shimmed, tmp_path, 'v9.9.10')
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    assert _installed_version(inst) == RELEASE
    up = install(shimmed, '--version', 'v9.9.10', '--yes')
    assert up.returncode == 0, up.stderr[-2000:]
    assert _installed_version(inst) == 'v9.9.10'
    again = install(shimmed, '--version', 'v9.9.10')
    assert again.returncode == 0, again.stderr[-2000:]
    assert len(list((inst / 'backups').iterdir())) == 2
    result = shimmed.run(['--rollback', '--unattended', '--dir', 'inst'])
    assert result.returncode == 0, result.stderr[-2000:]
    assert _installed_version(inst) == RELEASE
    assert f'previous version {RELEASE}' in result.stdout + result.stderr


def test_rollback_without_a_backup_fails(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    result = shimmed.run(['--rollback', '--unattended', '--dir', 'inst'])
    assert result.returncode != 0
    assert 'no backups/ entry' in result.stderr


# --- uninstall ----------------------------------------------------------------------


def test_uninstall_targets_the_installs_own_project(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    reset_mutations(shimmed)
    result = shimmed.run(['--uninstall', '--unattended', '--dir', 'inst'])
    assert result.returncode == 0, result.stderr
    m = shimmed.mutating_docker_calls()
    assert [
        ln
        for ln in m
        if ln.endswith(' --profile * down --remove-orphans') and f' -p {PROJECT} ' in ln
    ]
    assert not [ln for ln in m if ' -p openprocessor ' in ln]
    assert f'uninstalled project {PROJECT}' in result.stdout


def test_uninstall_project_flag_must_match(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    reset_mutations(shimmed)
    result = shimmed.run(
        ['--uninstall', '--unattended', '--dir', 'inst', '--project', 'openprocessor']
    )
    assert result.returncode == 2
    assert shimmed.mutating_docker_calls() == []


def test_uninstall_refuses_a_dir_that_is_not_an_install(shimmed: Shimmed) -> None:
    other = shimmed.root / 'other'
    other.mkdir()
    (other / '.env').write_text('API_PORT=4603\n')
    shimmed.flag('allow_mutations')
    result = shimmed.run(['--uninstall', '--unattended', '--dir', 'other'])
    assert result.returncode != 0
    assert shimmed.mutating_docker_calls() == []


def test_uninstall_refuses_a_foreign_owned_project(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    reset_mutations(shimmed)
    shimmed.containers([(PROJECT, '/srv/someone-else', f'{PROJECT}-api', '')])
    result = shimmed.run(['--uninstall', '--unattended', '--dir', 'inst'])
    assert result.returncode == 3
    assert shimmed.mutating_docker_calls() == []


def test_purge_needs_confirmation_when_unattended(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    reset_mutations(shimmed)
    result = shimmed.run(['--uninstall', '--purge-data', '--unattended', '--dir', 'inst'])
    assert result.returncode == 9
    assert f'OP_CONFIRM_PURGE={PROJECT}' in result.stderr
    assert shimmed.mutating_docker_calls() == []
    assert (shimmed.root / 'inst' / 'models').exists()


def test_purge_data_deletes_only_inside_the_install(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    outside = shimmed.root / 'photos'
    outside.mkdir()
    (outside / 'keep.jpg').write_text('x')
    (inst / 'data' / 'd.txt').write_text('x')
    (inst / 'models' / 'm.txt').write_text('x')
    env = inst / '.env'
    env.write_text(
        env.read_text().replace('OP_SOURCE_ROOT_HOST=./data', 'OP_SOURCE_ROOT_HOST=../photos')
    )
    vols = f'{PROJECT}_openprocessor-pg\n'
    shimmed.flag('volumes.txt', vols)
    result = shimmed.run(
        ['--uninstall', '--purge-data', '--purge-volumes', '--unattended', '--dir', 'inst'],
        OP_CONFIRM_PURGE=PROJECT,
    )
    assert result.returncode == 0, result.stderr
    assert not (inst / 'data').exists()
    assert not (inst / 'models').exists()
    assert (outside / 'keep.jpg').exists()
    assert f'volumes to delete: {PROJECT}_openprocessor-pg' in result.stdout
    assert f'keeping OP_SOURCE_ROOT_HOST ({outside.resolve()})' in result.stdout + result.stderr
    assert [
        ln
        for ln in shimmed.mutating_docker_calls()
        if ln.endswith(' --profile * down --remove-orphans -v')
    ]
    assert (inst / '.env').exists()


def test_purge_never_follows_a_symlinked_data_dir(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    library = shimmed.root / 'library'
    library.mkdir()
    (library / 'precious.jpg').write_text('x')
    (inst / 'data').rename(inst / 'data.orig')
    (inst / 'data').symlink_to(library)
    result = shimmed.run(
        ['--uninstall', '--purge-data', '--unattended', '--dir', 'inst'], OP_CONFIRM_PURGE=PROJECT
    )
    assert result.returncode == 0, result.stderr
    assert (library / 'precious.jpg').exists()
    assert 'it is a symlink' in result.stderr


def test_purge_refuses_without_state_json(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    (inst / '.install' / 'state.json').unlink()
    result = shimmed.run(
        ['--uninstall', '--purge-data', '--unattended', '--dir', 'inst'], OP_CONFIRM_PURGE=PROJECT
    )
    assert result.returncode != 0
    assert 'not an install made by this installer' in result.stderr
    assert (inst / 'models').exists()


@pytest.mark.parametrize('target', ['/', '~'])
def test_purge_refuses_root_and_home(shimmed: Shimmed, target: str) -> None:
    shimmed.flag('allow_mutations')
    d = '/' if target == '/' else str(shimmed.home)
    (shimmed.home / '.env').write_text(f'COMPOSE_PROJECT_NAME={PROJECT}\n')
    (shimmed.home / '.install').mkdir()
    (shimmed.home / '.install' / 'state.json').write_text('{}')
    result = shimmed.run(
        ['--uninstall', '--purge-data', '--unattended', '--dir', d], OP_CONFIRM_PURGE=PROJECT
    )
    assert result.returncode != 0
    assert shimmed.mutating_docker_calls() == []


def test_secrets_need_their_own_confirmation(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    (inst / 'secrets' / 'vlm').mkdir(parents=True, exist_ok=True)
    (inst / 'secrets' / 'vlm' / 'k').write_text('x')
    result = shimmed.run(
        ['--uninstall', '--purge-data', '--unattended', '--dir', 'inst'], OP_CONFIRM_PURGE=PROJECT
    )
    assert result.returncode == 0
    assert (inst / 'secrets' / 'vlm' / 'k').exists()
    result = shimmed.run(
        ['--uninstall', '--purge-data', '--unattended', '--dir', 'inst'],
        OP_CONFIRM_PURGE=PROJECT,
        OP_CONFIRM_PURGE_SECRETS=PROJECT,
    )
    assert result.returncode == 0
    assert not (inst / 'secrets').exists()


def test_remove_images_only_removes_this_installs_lock_images(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    reset_mutations(shimmed)
    result = shimmed.run(['--uninstall', '--remove-images', '--unattended', '--dir', 'inst'])
    assert result.returncode == 0, result.stderr
    rmis = [ln for ln in shimmed.mutating_docker_calls() if ln.startswith('docker rmi')]
    assert rmis
    lock_refs = {
        ln.split('=', 1)[1]
        for ln in (shimmed.root / 'inst' / 'images.lock').read_text().splitlines()
        if '=' in ln and not ln.startswith('#')
    }
    assert {ln.split()[-1] for ln in rmis} <= lock_refs


def test_dry_run_uninstall_removes_nothing(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    reset_mutations(shimmed)
    result = shimmed.run(
        ['--uninstall', '--purge-data', '--dry-run', '--unattended', '--dir', 'inst'],
        OP_CONFIRM_PURGE=PROJECT,
    )
    assert result.returncode == 0, result.stderr
    assert shimmed.mutating_docker_calls() == []
    assert (shimmed.root / 'inst' / 'models').exists()
    assert 'nothing was stopped or deleted' in result.stdout


def test_local_release_dir_and_local_image_tags_install_end_to_end(shimmed: Shimmed) -> None:
    # The pre-publication path: release assets built locally with
    # scripts/release/build_deploy_bundle.sh and images built under
    # local-only tags. Nothing is fetched from GitHub or Docker Hub.
    images = shimmed.state / 'images'
    images.mkdir()
    for name in (
        'openprocessor',
        'openprocessor-server',
        'openprocessor-export',
        'openprocessor-triton',
        'openprocessor-frame-engine',
        'openprocessor-media',
    ):
        (images / f'opinst_{name}_localtest').write_text(f'opinst/{name}@sha256:{"0" * 64}\n')
    assets = shimmed.release / 'assets' / RELEASE
    result = install(
        shimmed,
        '--release-dir',
        str(assets),
        '--image-tag',
        'localtest',
        OP_IMAGE_REPO='opinst',
        OP_ARTIFACT_BASE_URL='https://unreachable.invalid/x',
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert [
        ln for ln in shimmed.log_lines('curl') if 'release.test' in ln or 'unreachable' in ln
    ] == []
    assert not [ln for ln in shimmed.mutating_docker_calls() if ln.startswith('docker pull')]
    assert 'installed and healthy' in result.stdout


def test_release_dir_is_still_checksum_verified(shimmed: Shimmed, tmp_path: Path) -> None:
    assets = tmp_path / 'assets'
    shutil.copytree(shimmed.release / 'assets' / RELEASE, assets)
    tb = assets / f'openprocessor-deploy-{RELEASE}.tar.gz'
    tb.write_bytes(tb.read_bytes()[:-100])
    result = install(shimmed, '--release-dir', str(assets))
    assert result.returncode == 7
    assert not (shimmed.root / 'inst' / '.env').exists()


def test_release_dir_install_pins_and_enables_cropwright(shimmed: Shimmed, tmp_path: Path) -> None:
    out = tmp_path / 'assets'
    env = {**os.environ, 'ALLOW_UNPINNED_LOCK': '0'}
    built = subprocess.run(
        ['bash', str(BUNDLE), RELEASE, str(shimmed.release / 'raw' / RELEASE), str(out)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert built.returncode == 0, built.stderr
    result = install(shimmed, '--release-dir', str(out), '--no-start', tiers='cropwright')
    assert result.returncode == 0, result.stderr[-2000:]
    env_text = (shimmed.root / 'inst' / '.env').read_text()
    assert 'cropwright' in env_text.split('COMPOSE_PROFILES=')[1].splitlines()[0].split(',')
    assert f'OP_CROPWRIGHT_IMAGE=davidamacey/cropwright@{fake_digest("cropwright")}' in env_text
    assert not (shimmed.root / 'inst' / 'cropwright').exists()
    assert [ln for ln in shimmed.log_lines('curl') if 'cw.test' in ln] == []


def test_release_dir_needs_a_version(shimmed: Shimmed) -> None:
    result = shimmed.run(
        ['--dry-run', '--unattended', '--dir', 'inst', '--release-dir', str(shimmed.release)]
    )
    assert result.returncode == 2


def _rerun_args(shimmed: Shimmed, *extra: str) -> list[str]:
    return ['--unattended', '--dir', 'inst', '--project', PROJECT, '--no-start', *extra]


@pytest.mark.parametrize('action', [[], ['--repair']])
def test_rerun_and_repair_of_a_release_dir_install_reuse_the_installed_version(
    shimmed: Shimmed, action: list[str]
) -> None:
    assets = str(shimmed.release / 'assets' / RELEASE)
    assert install(shimmed, '--release-dir', assets, '--no-start').returncode == 0
    result = shimmed.run(
        _rerun_args(shimmed, '--release-dir', assets, *action), OP_HEALTH_TIMEOUT='1'
    )
    assert result.returncode == 0, result.stderr[-1500:]
    state = json.loads((shimmed.root / 'inst' / '.install' / 'state.json').read_text())
    assert state['version'] == RELEASE


def test_release_dir_with_an_explicit_version_still_wins(shimmed: Shimmed) -> None:
    assets = str(shimmed.release / 'assets' / RELEASE)
    assert install(shimmed, '--release-dir', assets, '--no-start').returncode == 0
    result = shimmed.run(
        _rerun_args(shimmed, '--release-dir', assets, '--version', 'v9.9.9'),
        OP_HEALTH_TIMEOUT='1',
    )
    assert result.returncode == 0, result.stderr[-1500:]
    state = json.loads((shimmed.root / 'inst' / '.install' / 'state.json').read_text())
    assert state['version'] == 'v9.9.9'


def test_install_refuses_a_project_flag_that_contradicts_the_install(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    reset_mutations(shimmed)
    result = shimmed.run(
        [
            '--unattended',
            '--dir',
            'inst',
            '--project',
            'openprocessor',
            '--version',
            RELEASE,
            '--tiers',
            'core',
        ]
    )
    assert result.returncode == 2
    assert shimmed.mutating_docker_calls() == []


def test_third_party_images_are_pinned_and_verified(shimmed: Shimmed) -> None:
    # K-3: our images are already local and correct; only the third-party
    # monitoring images are pulled, and their digests are checked like ours.
    images = shimmed.state / 'images'
    images.mkdir()
    for key, name in (
        ('api', 'openprocessor'),
        ('server', 'openprocessor-server'),
        ('export', 'openprocessor-export'),
        ('triton', 'openprocessor-triton'),
        ('frame_engine', 'openprocessor-frame-engine'),
        ('media', 'openprocessor-media'),
    ):
        ref = f'davidamacey/{name}@{fake_digest(key)}'
        (images / ref.replace('/', '_').replace(':', '_').replace('@', '_')).write_text(
            f'davidamacey/{name}@{fake_digest(key)}\n'
        )
    shimmed.flag('pull_bad_digest')
    result = install(shimmed, '--with-monitoring')
    assert result.returncode == 7
    pulls = [ln for ln in shimmed.mutating_docker_calls() if ln.startswith('docker pull')]
    assert pulls
    assert all('@sha256:' in ln for ln in pulls)
    assert f'digest mismatch for {pulls[0].removeprefix("docker pull ")}' in result.stderr


def test_upgrade_and_rollback_replace_running_scripts_by_rename(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    # A bash script that is rewritten in place while it runs continues from its
    # old byte offset in the new text and executes a fragment of it (a rollback
    # to another release once started the whole stack that way). Replacing the
    # file by rename leaves the running copy intact.
    _add_release(shimmed, tmp_path, 'v9.9.10')
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    scripts = [inst / 'setup-openprocessor.sh', inst / 'openprocessor']

    def inodes() -> list[int]:
        return [p.stat().st_ino for p in scripts]

    before = inodes()
    assert install(shimmed, '--version', 'v9.9.10', '--yes').returncode == 0
    after_upgrade = inodes()
    assert all(a != b for a, b in zip(before, after_upgrade, strict=True))
    result = shimmed.run(['--rollback', '--unattended', '--dir', 'inst'])
    assert result.returncode == 0, result.stderr[-2000:]
    assert all(a != b for a, b in zip(after_upgrade, inodes(), strict=True))


def test_rollback_with_no_start_restores_files_and_starts_nothing(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    assert install(shimmed, '--port-base', '4970').returncode == 0
    reset_mutations(shimmed)
    result = shimmed.run(['--rollback', '--unattended', '--no-start', '--dir', 'inst'])
    assert result.returncode == 0, result.stderr[-2000:]
    assert not [ln for ln in shimmed.mutating_docker_calls() if ' up ' in f'{ln} ']


def test_second_installer_run_in_the_same_dir_is_refused(shimmed: Shimmed) -> None:
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    reset_mutations(shimmed)
    with (inst / '.install' / 'lock').open('a') as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = shimmed.run(['--repair', '--unattended', '--dir', 'inst'])
    assert result.returncode == 3
    assert 'another installer run' in result.stderr
    assert not shimmed.mutating_docker_calls()
    assert shimmed.run(['--repair', '--unattended', '--dir', 'inst']).returncode == 0


def test_models_still_loading_at_the_bound_fail_the_install_as_loading_not_unhealthy(
    shimmed: Shimmed,
) -> None:
    # A slow engine load is a wait with progress that ends in a clear message and the health
    # exit code (the services keep loading), never a compose "unhealthy".
    shimmed.flag('api_not_ready')
    shimmed.flag(
        'ready_503_body',
        '{"status":"not_ready","services":{"models":{"ok":false,"not_ready":'
        '[{"name":"yolo","state":"LOADING","reason":""}],"required":7}}}',
    )
    result = install(shimmed)
    assert result.returncode == 8, result.stderr[-2000:]
    out = result.stdout + result.stderr
    assert 'models READY 6 of 7' in out
    assert 'still loading its models' in result.stderr
    assert 'unhealthy' not in out
    assert 'installed and healthy' not in result.stdout


def test_models_that_cannot_load_fail_the_install_with_the_repair_command(
    shimmed: Shimmed,
) -> None:
    shimmed.flag('api_not_ready')
    shimmed.flag(
        'ready_503_body',
        '{"status":"not_ready","services":{"models":{"ok":false,"not_ready":'
        '[{"name":"yolo","state":"MISSING","reason":"not in the Triton repository"}],"required":7}}}',
    )
    result = install(shimmed, OP_HEALTH_TIMEOUT='600')
    assert result.returncode == 8, result.stderr[-2000:]
    assert 'not in the Triton repository' in result.stdout + result.stderr
    assert 'a model cannot load' in result.stderr


def test_skip_models_is_not_a_failing_exit(shimmed: Shimmed) -> None:
    # Without models the API answers 503 by design: a deliberate skip must still exit 0,
    # start the stack without gating dependents on the API, and say so.
    shimmed.flag('api_not_ready')
    result = install(shimmed, '--skip-models')
    assert result.returncode == 0, result.stderr[-2000:]
    assert '--skip-models' in result.stdout
    assert 'installed and healthy (--skip-models' in result.stdout
    ups = [ln for ln in shimmed.mutating_docker_calls() if ' up ' in f'{ln} ']
    assert ups
    assert all('--no-deps' in ln for ln in ups if 'triton-server' not in ln)


def test_skip_models_still_fails_when_the_database_is_down(shimmed: Shimmed) -> None:
    shimmed.flag('api_not_ready')
    shimmed.flag(
        'ready_503_body',
        '{"status":"not_ready","services":{"triton":{"ok":false},"database":{"ok":false}}}',
    )
    result = install(shimmed, '--skip-models')
    assert result.returncode == 8
    assert 'API /health' in result.stderr
