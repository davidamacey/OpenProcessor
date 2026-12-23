"""A 0.7.0 ``.env`` is upgraded in place: Triton-era names renamed, retired ones stripped, a backup kept.

The upgrade is the installer's re-run (``setup-openprocessor.sh``, which ``./openprocessor upgrade``
runs). The names come from the one list the refusal uses, ``scripts/lib/retired_env.sh``, so what is
migrated is exactly what would otherwise be refused. The test of the result is the refusal itself: the
upgraded file passes ``refuse_retired_env`` and the Python guard.
"""

from __future__ import annotations

import os
import stat
import subprocess
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, dry
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

V070_ENV = """\
# a 0.7.0 install
COMPOSE_PROJECT_NAME=openprocessor
OP_TRITON_PRELOAD=yolov11_small_trt_end2end,pe_image_encoder
OP_TRITON_ON_DEMAND=true
OP_MODEL_ON_DEMAND=false
OP_TRITON_IDLE_UNLOAD_S=300
OP_TRITON_MODEL_REPO=/models
OP_TRITON_IMAGE=registry.example/triton:custom
OP_TRITON_HTTP_URL=http://triton-server:8000
OP_HOME_TRITON_MEM_RESERVATION=2g
TRITON_GPU_ID=1
PUBLIC_TRITON_API_URL=http://localhost:4603
TRITON_HTTP_PORT=4600
TRITON_GRPC_PORT=4601
TRITON_METRICS_PORT=4602
SEGMENTER_INSTANCES=2
SEGMENTER_SHARED_WEIGHTS=1
SEGMENTER_COMPILE=0
SEGMENTER_ENABLE_MASKS=1
SEGMENTER_DEVICE=cuda:0
SEGMENTER_GPU_ID=0
OP_FRAME_ENGINE_REGION_MIB=512
OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS=20
OP_FRAME_ENGINE_TRITON_URL=triton-server:8001
OP_FRAME_ENGINE_TRITON_CHANNELS=4
OP_FRAME_ENGINE_TRITON_DEVICE_ID=0
OP_FRAME_ENGINE_TRANSPORT=cuda
OP_FRAME_ENGINE_INSTANCE=fe0
OP_FRAME_ENGINE_NATIVE_FAMILIES=yolo,pe,clip,plate,faces,ocr
OP_INGEST_PRIMARY_DETECTOR_OUTPUT=fused
OP_INGEST_SECONDARY_DETECTOR_OUTPUT=raw
OP_TRT_BUILD_TARGET=small
OP_TRT_WORKSPACE_GB=4
GPU_ID=0
OP_EMBEDDING_DIM=512
OP_ENCODER_EMBEDDING_DIM=1024
OP_PE_TEXT_TRITON_MODEL=pe_text_v2
# OP_TRITON_PRELOAD=a-comment-is-left-alone
"""

RENAMED = {
    'OP_TRITON_PRELOAD': 'OP_MODEL_PRELOAD',
    'OP_TRITON_IDLE_UNLOAD_S': 'OP_MODEL_IDLE_UNLOAD_S',
    'OP_TRITON_MODEL_REPO': 'OP_MODEL_REPO',
    'OP_HOME_TRITON_MEM_RESERVATION': 'OP_HOME_ENGINE_MEM_RESERVATION',
    'TRITON_GPU_ID': 'FRAME_ENGINE_GPU_ID',
    'PUBLIC_TRITON_API_URL': 'PUBLIC_API_URL',
    'OP_FRAME_ENGINE_REGION_MIB': 'OP_FRAME_ENGINE_INPUT_MIB',
    'OP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS': 'OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS',
    'OP_PE_TEXT_TRITON_MODEL': 'PE_TEXT_MODEL',
}
STRIPPED = (
    'OP_TRITON_ON_DEMAND',
    'OP_MODEL_ON_DEMAND',
    'OP_TRITON_IMAGE',
    'OP_TRITON_HTTP_URL',
    'TRITON_HTTP_PORT',
    'TRITON_GRPC_PORT',
    'TRITON_METRICS_PORT',
    'SEGMENTER_INSTANCES',
    'SEGMENTER_SHARED_WEIGHTS',
    'SEGMENTER_COMPILE',
    'SEGMENTER_ENABLE_MASKS',
    'SEGMENTER_DEVICE',
    'OP_FRAME_ENGINE_TRITON_URL',
    'OP_FRAME_ENGINE_TRITON_CHANNELS',
    'OP_FRAME_ENGINE_TRITON_DEVICE_ID',
    'OP_FRAME_ENGINE_TRANSPORT',
    'OP_FRAME_ENGINE_INSTANCE',
    'OP_FRAME_ENGINE_NATIVE_FAMILIES',
    'OP_INGEST_PRIMARY_DETECTOR_OUTPUT',
    'OP_INGEST_SECONDARY_DETECTOR_OUTPUT',
    'OP_TRT_BUILD_TARGET',
    'OP_TRT_WORKSPACE_GB',
    'GPU_ID',
    'OP_EMBEDDING_DIM',
    'OP_ENCODER_EMBEDDING_DIM',
)


def _sh(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', f'source {REPO_ROOT}/scripts/lib/retired_env.sh; {script}', 'x', *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _shell_list(name: str) -> dict[str, str]:
    """An array of ``retired_env.sh`` as NAME -> what follows the ``|`` (empty for a bare name)."""
    done = _sh(f'printf "%s\\n" "${{{name}[@]}}"')
    assert done.returncode == 0, done.stderr
    return {
        line.split('|', 1)[0]: line.partition('|')[2] for line in done.stdout.splitlines() if line
    }


def _keys(path: Path) -> dict[str, str]:
    """The assignments an install's ``.env`` has, over the ones of ``.install/managed.env`` beside it."""
    out: dict[str, str] = {}
    managed = path.parent / '.install' / 'managed.env'
    text = (
        managed.read_text() + '\n' if path.name == '.env' and managed.is_file() else ''
    ) + path.read_text()
    for line in text.splitlines():
        if '=' in line and not line.startswith('#'):
            k, v = line.split('=', 1)
            out[k] = v
    return out


def test_a_v070_env_is_refused_before_and_clean_after_the_migration(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text(V070_ENV)
    assert _sh('refuse_retired_env "$1"', str(env)).returncode == 2
    done = _sh('migrate_retired_env "$1"', str(env))
    assert done.returncode == 0, done.stderr
    keys = _keys(env)
    for old, new in RENAMED.items():
        assert old not in keys
        assert new in keys
    assert keys['OP_MODEL_PRELOAD'] == 'yolov11_small_trt_end2end,pe_image_encoder'
    assert keys['FRAME_ENGINE_GPU_ID'] == '1'
    assert keys['PE_TEXT_MODEL'] == 'pe_text_v2'
    for gone in STRIPPED:
        assert gone not in keys
    assert keys['SEGMENTER_GPU_ID'] == '0'
    assert '# OP_TRITON_PRELOAD=a-comment-is-left-alone' in env.read_text()
    assert _sh('refuse_retired_env "$1"', str(env)).returncode == 0


def test_a_stale_engine_size_is_carried_to_its_new_name_not_dropped(tmp_path: Path) -> None:
    """The input region and the call timeout keep the value the person chose (v0.8.0 renames)."""
    env = tmp_path / '.env'
    env.write_text('OP_FRAME_ENGINE_REGION_MIB=512\nOP_FRAME_ENGINE_TRITON_TIMEOUT_SECONDS=20\n')
    refused = _sh('refuse_retired_env "$1"', str(env))
    assert refused.returncode == 2
    assert 'OP_FRAME_ENGINE_REGION_MIB was renamed to OP_FRAME_ENGINE_INPUT_MIB' in refused.stderr
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    assert _keys(env) == {
        'OP_FRAME_ENGINE_INPUT_MIB': '512',
        'OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS': '20',
    }
    assert _sh('refuse_retired_env "$1"', str(env)).returncode == 0


def test_the_migrated_env_passes_the_python_guard(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text(V070_ENV)
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    code = 'from src.config.retired_env import reject_retired_env; reject_retired_env(); print("clean")'
    done = subprocess.run(
        [str(REPO_ROOT / '.venv/bin/python'), '-c', code],
        cwd=REPO_ROOT,
        env={**{k: v for k, v in os.environ.items() if k in ('PATH', 'HOME')}, **_keys(env)},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert 'clean' in done.stdout


def test_the_gpu_clustering_setting_of_v070_is_deleted_by_the_upgrade(tmp_path: Path) -> None:
    """0.7.0 passed it to the GPU clustering overlay, which is gone with the clustering code that used a GPU."""
    env = tmp_path / '.env'
    env.write_text('OP_CLUSTER_GPU_DEVICE=1\n')
    assert _sh('refuse_retired_env "$1"', str(env)).returncode == 2
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    assert _keys(env) == {}


def test_the_old_env_is_kept_as_a_private_backup(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text(V070_ENV)
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    backup = tmp_path / '.env.pre-0.8.0'
    assert backup.read_text() == V070_ENV
    assert stat.S_IMODE(backup.stat().st_mode) == 0o600


def test_a_second_run_changes_nothing_and_keeps_the_first_backup(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text(V070_ENV)
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    once = env.read_text()
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    assert env.read_text() == once
    assert (tmp_path / '.env.pre-0.8.0').read_text() == V070_ENV


def test_a_value_already_under_the_new_name_wins(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text('OP_TRITON_PRELOAD=old\nOP_MODEL_PRELOAD=new\n')
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    assert _keys(env) == {'OP_MODEL_PRELOAD': 'new'}


def test_a_clean_env_is_not_touched_and_gets_no_backup(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text('OP_MODEL_PRELOAD=a\n')
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    assert env.read_text() == 'OP_MODEL_PRELOAD=a\n'
    assert not (tmp_path / '.env.pre-0.8.0').exists()


def test_a_name_with_no_safe_migration_is_still_refused(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text('OP_TRITON_PRELOAD=a\nOP_VIDEO_TRACKER=sort\n')
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    refused = _sh('refuse_retired_env "$1"', str(env))
    assert refused.returncode == 2
    assert 'OP_VIDEO_TRACKER was removed' in refused.stderr
    assert 'OP_TRITON_PRELOAD' not in refused.stderr


def test_the_installer_rerun_upgrades_a_v070_env_and_starts_clean(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    env = shimmed.root / 'inst' / '.env'
    env.write_text(env.read_text() + V070_ENV.split('\n', 2)[2])
    assert dry(shimmed).returncode == 0
    assert 'OP_TRITON_PRELOAD' in env.read_text(), 'a dry run must not rewrite the file'
    done = configure(shimmed)
    assert done.returncode == 0, done.stderr
    keys = _keys(env)
    assert 'OP_TRITON_PRELOAD' not in keys
    assert 'OP_MODEL_ON_DEMAND' not in keys
    assert 'OP_TRITON_ON_DEMAND' not in keys
    assert 'SEGMENTER_INSTANCES' not in keys
    assert (shimmed.root / 'inst' / '.env.pre-0.8.0').is_file()


@pytest.mark.parametrize('command', ['upgrade', 'repair'])
def test_the_cli_does_not_refuse_the_commands_that_run_the_upgrade(
    shimmed: Shimmed, command: str
) -> None:
    assert configure(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    (inst / '.env').write_text((inst / '.env').read_text() + 'OP_TRITON_PRELOAD=a\n')
    done = subprocess.run(
        [str(inst / 'openprocessor'), command, '--help'],
        check=False,
        cwd=str(shimmed.root),
        env=shimmed.env(),
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )
    assert 'retired env' not in done.stdout + done.stderr
    assert 'was renamed to' not in done.stdout + done.stderr


def test_the_gpu_id_is_carried_over_only_when_the_engine_has_none(tmp_path: Path) -> None:
    unset = tmp_path / 'unset.env'
    unset.write_text('TRITON_GPU_ID=2\n')
    assert _sh('migrate_retired_env "$1"', str(unset)).returncode == 0
    assert _keys(unset) == {'FRAME_ENGINE_GPU_ID': '2'}
    set_already = tmp_path / 'set.env'
    set_already.write_text('TRITON_GPU_ID=2\nFRAME_ENGINE_GPU_ID=0\n')
    assert _sh('migrate_retired_env "$1"', str(set_already)).returncode == 0
    assert _keys(set_already) == {'FRAME_ENGINE_GPU_ID': '0'}


# What a v0.7.0 installer wrote for a tiny or small footprint: the two merged workers and api-py had a
# memory limit and a stop grace each, and the compose side read the curation queues from the shell.
SPLIT_HOME_KEYS = (
    'OP_STOP_GRACE_HOME',
    'OP_HOME_BULK_MEM_LIMIT',
    'OP_HOME_FAST_MEM_LIMIT',
    'OP_HOME_API_MEM_LIMIT',
    'OP_HOME_CURATION_QUEUES',
)
V070_TINY_ENV = """\
OP_FOOTPRINT=tiny
OP_HOME_BULK_CONCURRENCY=1
OP_HOME_FAST_CONCURRENCY=3
OP_HOME_MAX_MEMORY_PER_CHILD_KB=1200000
OP_STOP_GRACE_HOME=210
OP_HOME_BULK_MEM_LIMIT=1536m
OP_HOME_FAST_MEM_LIMIT=1g
OP_HOME_API_MEM_LIMIT=1g
OP_HOME_ENGINE_MEM_RESERVATION=1g
OP_HOME_CURATION_QUEUES=cluster,autolabel,assist_loop
"""


@pytest.mark.parametrize('name', SPLIT_HOME_KEYS)
def test_a_split_home_key_that_v070_shipped_is_retired_in_every_list(name: str) -> None:
    """The combined container has one memory limit and one stop grace; the keys of the replaced
    services shipped in 0.7.0, so a leftover value is refused with words that say what replaced it."""
    import json

    from src.config.retired_env import RETIRED_ENV

    assert name in RETIRED_ENV
    contract = {
        e['name']: e['was']
        for e in json.loads((REPO_ROOT / 'contracts/json/retired_env.json').read_text())['retired']
    }
    assert contract[name] == RETIRED_ENV[name]
    assert f'"{name}|' in (REPO_ROOT / 'scripts/lib/retired_env.sh').read_text()


def test_the_upgrade_strips_the_split_home_keys_and_keeps_the_ones_that_stay(
    tmp_path: Path,
) -> None:
    env = tmp_path / '.env'
    env.write_text(V070_TINY_ENV)
    assert _sh('refuse_retired_env "$1"', str(env)).returncode == 2
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    keys = _keys(env)
    for gone in SPLIT_HOME_KEYS:
        assert gone not in keys
    assert keys['OP_HOME_BULK_CONCURRENCY'] == '1'
    assert keys['OP_HOME_ENGINE_MEM_RESERVATION'] == '1g'
    assert _sh('refuse_retired_env "$1"', str(env)).returncode == 0


def test_the_installer_rerun_gives_a_v070_home_install_its_layout_and_its_new_limits(
    shimmed: Shimmed,
) -> None:
    """A tiny v0.7.0 .env carries the split home keys and no layout: the re-run strips the keys, derives `home`
    (decision D2) and writes the combined container's one limit."""
    shimmed.gpus('0, NVIDIA Test Card, 4096, 600, 8.6\n')
    host = {'OP_HOST_MEM_MB': '15900', 'OP_NPROC': '8', 'OP_LAYOUT': ''}
    first = configure(shimmed, '--footprint', 'tiny', '--encoder', 'mobileclip', tiers=None, **host)
    assert first.returncode == 0, first.stdout + first.stderr
    env = shimmed.root / 'inst' / '.env'
    kept = [ln for ln in env.read_text().splitlines() if not ln.startswith('OP_LAYOUT=')]
    env.write_text('\n'.join(kept) + '\n' + V070_TINY_ENV.split('OP_FOOTPRINT=tiny\n', 1)[1])
    done = configure(shimmed, '--encoder', 'mobileclip', tiers=None, OP_FOOTPRINT='', **host)
    assert done.returncode == 0, done.stdout + done.stderr
    keys = _keys(env)
    assert keys['OP_LAYOUT'] == 'home'
    for gone in SPLIT_HOME_KEYS:
        assert gone not in keys
    assert keys['OP_HOME_APP_MEM_LIMIT'] == '4352m'
    assert keys['OP_HOME_BACKUP_MEM_LIMIT'] == '768m'


def test_every_name_retired_since_v070_is_carried_or_refused_by_the_upgrade() -> None:
    """The app refuses to start with any name of ``RETIRED_ENV``. A name a 0.7.0 install may still set must be
    renamed or removed by the upgrade, or refused by the installer before it starts anything: otherwise the upgrade
    runs to the end and the new containers stop on the setting."""
    from src.config.retired_env import RETIRED_ENV

    renamed = _shell_list('RETIRED_RENAMED_ENV')
    stripped = set(_shell_list('RETIRED_STRIPPED_ENV'))
    refused = set(_shell_list('RETIRED_REMOVED_ENV'))
    moved = set(_shell_list('RETIRED_MOVED_ENV')) | set(_shell_list('RETIRED_SECRET_ENV'))
    moved_prefixes = tuple(_shell_list('RETIRED_MOVED_ENV_PREFIXES'))
    for name, was in RETIRED_ENV.items():
        # A moved setting is imported into the app and removed from .env by migrate_retired_env, which
        # tests/installer/test_retired_env_moved.py proves; its value is where it went, not a new name.
        if name in moved or name.startswith(moved_prefixes):
            continue
        if was.startswith('removed:'):
            assert name in stripped | refused | moved, (
                f'{name}: neither removed by the upgrade, imported nor refused'
            )
        else:
            assert renamed.get(name) == was, f'{name}: the upgrade does not rename it to {was}'
    assert stripped <= refused, 'a name the upgrade removes is still refused when left by hand'


def test_the_region_detection_settings_of_v070_are_carried_not_dropped(tmp_path: Path) -> None:
    """0.7.0 read both through the region detection settings (``OP_REGION_DETECTION_<FIELD>``); 0.8.0 renamed the
    plate flag and dropped the output field, so without the upgrade the first would silently do nothing."""
    env = tmp_path / '.env'
    env.write_text(
        'OP_REGION_DETECTION_IDENTITY_TEXT=true\nOP_REGION_DETECTION_DETECTOR_OUTPUT=fused\n'
    )
    assert _sh('refuse_retired_env "$1"', str(env)).returncode == 2
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    assert _keys(env) == {}
    imported = _keys(tmp_path / '.install' / 'settings-import.env')
    assert imported == {'OP_REGION_DETECTION_PLATE_TEXT': 'true'}
    assert _sh('refuse_retired_env "$1"', str(env)).returncode == 0


def test_a_prefix_or_tag_set_to_its_constant_is_removed_by_the_upgrade(tmp_path: Path) -> None:
    """The API prefix, Cropwright's twin of it and the OpenAPI tag are constants now: a line that holds the
    constant (quoted or not) loses nothing when it goes, and a comment about it stays."""
    env = tmp_path / '.env'
    env.write_text(
        'OP_API_PREFIX=/curation\nPUBLIC_API_PREFIX="/curation"\nOP_API_TAG=Curation\n'
        '# OP_API_PREFIX=/kept-comment\nOP_MODEL_PRELOAD=a\n'
    )
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    assert env.read_text() == '# OP_API_PREFIX=/kept-comment\nOP_MODEL_PRELOAD=a\n'
    assert _sh('refuse_retired_env "$1"', str(env)).returncode == 0


def test_a_prefix_set_to_another_value_is_refused_not_dropped(tmp_path: Path) -> None:
    env = tmp_path / '.env'
    env.write_text('OP_API_PREFIX=/v2\nOP_API_TAG=Curation\n')
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    assert env.read_text() == 'OP_API_PREFIX=/v2\n'
    refused = _sh('refuse_retired_env "$1"', str(env))
    assert refused.returncode == 2
    assert (
        'OP_API_PREFIX was removed: the curation routes are always under /curation'
        in refused.stderr
    )
    assert 'OP_API_TAG' not in refused.stderr


def test_the_python_guard_refuses_the_prefix_and_tag_names(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.config.retired_env import reject_retired_env

    for name in ('OP_API_PREFIX', 'PUBLIC_API_PREFIX', 'OP_API_TAG'):
        monkeypatch.setenv(name, '/curation')
        with pytest.raises(RuntimeError, match=name):
            reject_retired_env()
        monkeypatch.delenv(name)


UPGRADE_PHASES = REPO_ROOT / 'scripts' / 'release' / 'acceptance_phases_upgrade.sh'


def _managed(tmp_path: Path, text: str) -> Path:
    managed = tmp_path / '.install' / 'managed.env'
    managed.parent.mkdir(exist_ok=True)
    managed.write_text(text)
    return managed


def _lines_of(path: Path, name: str) -> list[str]:
    return [ln for ln in path.read_text().splitlines() if ln.startswith(f'{name}=')]


def test_a_persons_start_list_is_kept_on_upgrade(tmp_path: Path) -> None:
    """The upgrade seed's own lines: a person added the legacy models to the list in ``.env``, while
    ``.install/managed.env`` holds the list 0.7.0 computed."""
    env = tmp_path / '.env'
    env.write_text('OP_FOOTPRINT=standard\n')
    (tmp_path / 'docker-compose.yml').write_text(
        '      - OP_TRITON_PRELOAD=${OP_TRITON_PRELOAD:-det,face_a}\n'
    )
    computed = subprocess.run(
        [
            'bash', '-c',
            ('INSTALL_DIR="$1"; source "$2"; '
             'list="$(up_preload_default)"; '
             'env_list_add OP_TRITON_PRELOAD "$list" "${UP_LEGACY_MODELS[@]}"; '
             'printf %s "$list"'),
            'x', str(tmp_path), str(UPGRADE_PHASES),
        ],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout  # fmt: skip
    managed = _managed(tmp_path, f'OP_TRITON_PRELOAD={computed}\n')
    seeded = _lines_of(env, 'OP_TRITON_PRELOAD')[0].split('=', 1)[1]
    assert seeded != computed
    assert _sh('migrate_retired_env "$1"', str(env)).returncode == 0
    assert _lines_of(env, 'OP_MODEL_PRELOAD') == [f'OP_MODEL_PRELOAD={seeded}']
    assert _lines_of(managed, 'OP_MODEL_PRELOAD') == [f'OP_MODEL_PRELOAD={computed}']
    assert _sh('refuse_retired_env "$1"', str(env)).returncode == 0


def test_a_computed_start_list_is_replaced_not_kept(tmp_path: Path) -> None:
    """0.7.0 wrote a computed list into both files. In ``.env`` it would win over the next computed one."""
    env = tmp_path / '.env'
    env.write_text(
        'OP_TRITON_PRELOAD=yolov11_small_trt_end2end,pe_image_encoder\nSEGMENTER_GPU_ID=0\n'
    )
    managed = _managed(tmp_path, 'OP_TRITON_PRELOAD=yolov11_small_trt_end2end,pe_image_encoder\n')
    done = _sh('migrate_retired_env "$1"', str(env))
    assert done.returncode == 0, done.stderr
    assert env.read_text() == 'SEGMENTER_GPU_ID=0\n'
    assert _lines_of(managed, 'OP_MODEL_PRELOAD') == [
        'OP_MODEL_PRELOAD=yolov11_small_trt_end2end,pe_image_encoder'
    ]
    assert 'is computed again' in done.stderr


def test_the_installer_rerun_computes_a_computed_start_list_again(shimmed: Shimmed) -> None:
    shimmed.gpus('0, NVIDIA Test Card, 4096, 600, 8.6\n')
    host = {'OP_HOST_MEM_MB': '15900', 'OP_NPROC': '8', 'OP_LAYOUT': ''}
    first = configure(shimmed, '--footprint', 'tiny', '--encoder', 'mobileclip', tiers=None, **host)
    assert first.returncode == 0, first.stdout + first.stderr
    env = shimmed.root / 'inst' / '.env'
    managed = shimmed.root / 'inst' / '.install' / 'managed.env'
    current = _lines_of(managed, 'OP_MODEL_PRELOAD')
    assert current, 'the tiny footprint computes a start list'
    old = 'OP_TRITON_PRELOAD=old_computed_model\n'
    env.write_text(env.read_text() + old)
    kept = [ln for ln in managed.read_text().splitlines() if not ln.startswith('OP_MODEL_PRELOAD=')]
    managed.write_text('\n'.join(kept) + '\n' + old)
    done = configure(shimmed, '--encoder', 'mobileclip', tiers=None, OP_FOOTPRINT='', **host)
    assert done.returncode == 0, done.stdout + done.stderr
    assert _lines_of(env, 'OP_MODEL_PRELOAD') == []
    assert _lines_of(managed, 'OP_MODEL_PRELOAD') == current
    assert 'start list' not in done.stdout


def test_the_install_summary_prints_a_persons_start_list(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    env = shimmed.root / 'inst' / '.env'
    env.write_text(env.read_text() + 'OP_TRITON_PRELOAD=pe_image_encoder,my_detector\n')
    done = configure(shimmed)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (
        'start list  : pe_image_encoder,my_detector (your line in .env); '
        'every other model loads on first use'
    ) in done.stdout
