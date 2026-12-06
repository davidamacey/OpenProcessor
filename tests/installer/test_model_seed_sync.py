"""The upgrade copies changed model files into an installed model repository (#377).

``cp -rn`` kept the old files of a Python-backend model (the GPU decode model of 0.6.0), so a
fixed model stayed broken after an upgrade. A model directory that carries a ``MODEL_VERSION`` file is replaced when the seed's version
is newer; everything else is still only added when missing.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

SCRIPT = REPO_ROOT / 'export' / 'sync_model_seed.py'


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location('sync_model_seed', SCRIPT)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def repos(tmp_path: Path) -> tuple[Path, Path]:
    seed, dest = tmp_path / 'seed', tmp_path / 'models'
    dest.mkdir()
    return seed, dest


def test_a_newer_seed_version_replaces_the_model_files(repos: tuple[Path, Path]) -> None:
    seed, dest = repos
    _write(seed, 'm/MODEL_VERSION', '2\n')
    _write(seed, 'm/1/model.py', 'new')
    _write(seed, 'm/config.pbtxt', 'new config')
    _write(dest, 'm/1/model.py', 'old')
    _write(dest, 'm/config.pbtxt', 'old config')
    updated = _load().sync(seed, dest).updated
    assert updated == ['m']
    assert (dest / 'm/1/model.py').read_text() == 'new'
    assert (dest / 'm/config.pbtxt').read_text() == 'new config'
    assert (dest / 'm/MODEL_VERSION').read_text().strip() == '2'


def test_an_install_without_a_version_file_is_version_zero(repos: tuple[Path, Path]) -> None:
    seed, dest = repos
    _write(seed, 'm/MODEL_VERSION', '1')
    _write(seed, 'm/1/model.py', 'new')
    _write(dest, 'm/1/model.py', 'old')
    assert _load().sync(seed, dest).updated == ['m']
    assert (dest / 'm/1/model.py').read_text() == 'new'


def test_the_same_or_a_newer_installed_version_is_left_alone(repos: tuple[Path, Path]) -> None:
    seed, dest = repos
    _write(seed, 'm/MODEL_VERSION', '2')
    _write(seed, 'm/1/model.py', 'seed')
    _write(dest, 'm/MODEL_VERSION', '2')
    _write(dest, 'm/1/model.py', 'edited')
    assert _load().sync(seed, dest).updated == []
    assert (dest / 'm/1/model.py').read_text() == 'edited'


def test_unversioned_files_are_only_added_never_replaced(repos: tuple[Path, Path]) -> None:
    seed, dest = repos
    _write(seed, 'plain/config.pbtxt', 'seed')
    _write(seed, 'plain/labels.txt', 'seed labels')
    _write(dest, 'plain/config.pbtxt', 'profile-edited')
    assert _load().sync(seed, dest).updated == []
    assert (dest / 'plain/config.pbtxt').read_text() == 'profile-edited'
    assert (dest / 'plain/labels.txt').read_text() == 'seed labels'


def test_built_engines_beside_replaced_files_survive(repos: tuple[Path, Path]) -> None:
    seed, dest = repos
    _write(seed, 'm/MODEL_VERSION', '3')
    _write(seed, 'm/1/model.py', 'new')
    _write(dest, 'm/MODEL_VERSION', '1')
    _write(dest, 'm/1/model.plan', 'engine')
    _load().sync(seed, dest)
    assert (dest / 'm/1/model.plan').read_text() == 'engine'


def test_the_command_line_entry_point_reports_updated_models(repos: tuple[Path, Path]) -> None:
    seed, dest = repos
    _write(seed, 'm/MODEL_VERSION', '1')
    _write(seed, 'm/1/model.py', 'new')
    done = subprocess.run(
        ['python3', str(SCRIPT), str(seed), str(dest)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    assert 'updated model files: m' in done.stdout


def test_the_preflight_group_syncs_instead_of_cp_rn() -> None:
    script = (
        f'source {REPO_ROOT}/scripts/lib/model_setup.sh; '
        'runner() { local n=$1; shift; echo "STEP $n $*"; }; '
        '_ms_run_group_steps preflight runner'
    )
    done = subprocess.run(
        ['bash', '-c', script], capture_output=True, text=True, check=False, timeout=30
    )
    assert done.returncode == 0, done.stderr
    seed = next(ln for ln in done.stdout.splitlines() if ln.startswith('STEP preflight_seed'))
    assert '/app/export/sync_model_seed.py /opt/openprocessor/model_repo_seed /app/models' in seed
    assert '-rn' not in seed


def test_a_retired_model_directory_is_removed_from_the_install(repos: tuple[Path, Path]) -> None:
    """0.7.0 replaced the gpu_image_prep Triton model with the frame engine service; an upgraded
    install must not keep its directory (Triton would list it, and its built files are dead)."""
    seed, dest = repos
    _write(seed, 'kept/config.pbtxt', 'seed')
    _write(dest, 'gpu_image_prep/1/model.py', 'old')
    _write(dest, 'gpu_image_prep/config.pbtxt', 'old')
    _write(dest, 'my_custom_model/config.pbtxt', 'mine')  # not in the seed, not retired: kept
    sync = _load()
    sync.sync(seed, dest)
    assert sync.remove_retired(dest) == ['gpu_image_prep']
    assert not (dest / 'gpu_image_prep').exists()
    assert (dest / 'my_custom_model' / 'config.pbtxt').read_text() == 'mine'
    assert (dest / 'kept' / 'config.pbtxt').exists()
    assert 'gpu_image_prep' in sync.RETIRED_MODELS


def test_the_command_line_entry_point_reports_removed_models(repos: tuple[Path, Path]) -> None:
    seed, dest = repos
    seed.mkdir()
    _write(dest, 'gpu_image_prep/config.pbtxt', 'old')
    done = subprocess.run(
        ['python3', str(SCRIPT), str(seed), str(dest)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    assert 'removed retired models: gpu_image_prep' in done.stdout


CONFIG_TEMPLATE = (
    'name: "m"\nmax_batch_size: {batch}\ninput [ {{ name: "images" dims: [ 3, 640, 640 ] }} ]\n'
    'dynamic_batching {{\n  preferred_batch_size: [ {batch} ]\n}}\n'
    'instance_group [\n  {{\n    count: {count}\n    kind: KIND_GPU\n    gpus: [ {gpu} ]\n  }}\n]\n'
)


def _config(batch: int = 8, count: int = 2, gpu: int = 0, extra: str = '') -> str:
    return CONFIG_TEMPLATE.format(batch=batch, count=count, gpu=gpu) + extra


def test_a_changed_shipped_config_replaces_an_untouched_install_without_a_ledger(
    repos: tuple[Path, Path],
) -> None:
    """The plate detector shipped max_batch_size 32, then 8: the install kept 32 and its export
    refused to build (the upgrade left the old file because only a missing file was copied)."""
    seed, dest = repos
    _write(seed, 'm/config.pbtxt', _config(batch=8))
    _write(dest, 'm/config.pbtxt', _config(batch=32))
    report = _load().sync(seed, dest)
    assert (dest / 'm/config.pbtxt').read_text() == _config(batch=8)
    assert report.refreshed == ['m']
    assert report.kept == []


def test_a_refreshed_config_keeps_the_installed_instance_placement(
    repos: tuple[Path, Path],
) -> None:
    seed, dest = repos
    _write(seed, 'm/config.pbtxt', _config(batch=8, count=2, gpu=0))
    _write(dest, 'm/config.pbtxt', _config(batch=32, count=4, gpu=2))
    _load().sync(seed, dest)
    assert (dest / 'm/config.pbtxt').read_text() == _config(batch=8, count=4, gpu=2)


def test_an_edited_config_is_kept_with_the_shipped_one_beside_it(repos: tuple[Path, Path]) -> None:
    seed, dest = repos
    sync = _load()
    _write(seed, 'm/config.pbtxt', _config(batch=32))
    sync.sync(seed, dest)  # the first install records what shipped
    edited = _config(batch=32, extra='parameters { key: "mine" value: { string_value: "1" } }\n')
    _write(dest, 'm/config.pbtxt', edited)
    _write(seed, 'm/config.pbtxt', _config(batch=8))
    report = sync.sync(seed, dest)
    assert (dest / 'm/config.pbtxt').read_text() == edited
    assert (dest / 'm/config.pbtxt.dist').read_text() == _config(batch=8)
    assert report.kept == ['m']
    assert report.refreshed == []
    assert sync.sync(seed, dest).kept == []  # the notice is given once


def test_profile_edits_do_not_count_as_user_edits_once_the_ledger_exists(
    repos: tuple[Path, Path],
) -> None:
    seed, dest = repos
    sync = _load()
    _write(seed, 'm/config.pbtxt', _config(batch=32, count=2, gpu=0))
    sync.sync(seed, dest)
    _write(
        dest, 'm/config.pbtxt', _config(batch=16, count=6, gpu=1)
    )  # what the profile step writes
    _write(seed, 'm/config.pbtxt', _config(batch=8, count=2, gpu=0))
    report = sync.sync(seed, dest)
    assert report.refreshed == ['m']
    assert (dest / 'm/config.pbtxt').read_text() == _config(batch=8, count=6, gpu=1)


def test_an_unchanged_shipped_config_leaves_every_install_edit_alone(
    repos: tuple[Path, Path],
) -> None:
    seed, dest = repos
    sync = _load()
    _write(seed, 'm/config.pbtxt', _config(batch=8))
    sync.sync(seed, dest)
    edited = _config(batch=4, extra='# mine\nmodel_warmup []\n')
    _write(dest, 'm/config.pbtxt', edited)
    report = sync.sync(seed, dest)
    assert (dest / 'm/config.pbtxt').read_text() == edited
    assert (report.refreshed, report.kept) == ([], [])
    assert not (dest / 'm/config.pbtxt.dist').exists()


def test_a_legacy_edited_config_without_a_ledger_is_kept_with_a_notice(
    repos: tuple[Path, Path],
) -> None:
    seed, dest = repos
    _write(seed, 'm/config.pbtxt', _config(batch=8))
    edited = _config(batch=32, extra='model_warmup []\n')
    _write(dest, 'm/config.pbtxt', edited)
    report = _load().sync(seed, dest)
    assert (dest / 'm/config.pbtxt').read_text() == edited
    assert report.kept == ['m']


def test_the_command_line_entry_point_reports_refreshed_and_kept_configs(
    repos: tuple[Path, Path],
) -> None:
    seed, dest = repos
    _write(seed, 'a/config.pbtxt', _config(batch=8))
    _write(dest, 'a/config.pbtxt', _config(batch=32))
    _write(seed, 'b/config.pbtxt', _config(batch=8))
    _write(dest, 'b/config.pbtxt', _config(batch=32, extra='model_warmup []\n'))
    done = subprocess.run(
        ['python3', str(SCRIPT), str(seed), str(dest)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    assert 'refreshed model configs: a' in done.stdout
    assert 'kept your edited model configs: b' in done.stdout
    assert 'config.pbtxt.dist' in done.stdout


def test_the_live_upgrade_case_the_plate_detector_config_batch_32_becomes_8(
    repos: tuple[Path, Path],
) -> None:
    shipped = (REPO_ROOT / 'models/identity_text_detector/config.pbtxt').read_text()
    assert 'max_batch_size: 8' in shipped
    seed, dest = repos
    _write(seed, 'identity_text_detector/config.pbtxt', shipped)
    _write(seed, 'identity_text_detector/MODEL_VERSION', '1')
    _write(
        dest,
        'identity_text_detector/config.pbtxt',
        shipped.replace('max_batch_size: 8', 'max_batch_size: 32'),
    )
    _write(dest, 'identity_text_detector/MODEL_VERSION', '1')
    report = _load().sync(seed, dest)
    assert report.refreshed == ['identity_text_detector']
    assert (dest / 'identity_text_detector/config.pbtxt').read_text() == shipped
