"""`--model-cache DIR` (OP_MODEL_CACHE_DIR) and `--offline-models`: the model cache plan (chapter 6, card P4).

The setting names the one host folder that holds the Hugging Face hub cache, the vLLM cache and the
source weights; compose mounts it (tests/compose/test_model_cache_mounts.py). Folders are made by the
invoking user, never by Docker.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from _setup_dry_run_helpers import configure, dry, env_file
from installer_harness import REPO_ROOT, SCRIPT, run_bash
from test_cli_project import cli


if TYPE_CHECKING:
    import subprocess
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst
LIB = REPO_ROOT / 'scripts' / 'lib' / 'bind_dirs.sh'
SUBDIRS = ('huggingface', 'vllm', 'pytorch_models')


def test_the_option_is_written_to_env_and_the_folders_are_made(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    cache = tmp_path / 'shared' / 'models'
    done = configure(shimmed, '--model-cache', str(cache))
    assert done.returncode == 0, done.stderr
    assert env_file(shimmed)['OP_MODEL_CACHE_DIR'] == str(cache)
    for sub in SUBDIRS:
        assert (cache / sub).is_dir(), sub
        assert (cache / sub).stat().st_uid == os.getuid()


def test_the_setting_from_the_environment_is_the_same_as_the_option(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    cache = tmp_path / 'envcache'
    done = configure(shimmed, OP_MODEL_CACHE_DIR=str(cache))
    assert done.returncode == 0, done.stderr
    assert env_file(shimmed)['OP_MODEL_CACHE_DIR'] == str(cache)
    assert (cache / 'huggingface').is_dir()


def test_a_relative_folder_is_kept_as_given_and_made_beside_the_install(
    shimmed: Shimmed,
) -> None:
    done = configure(shimmed, '--model-cache', 'weights')
    assert done.returncode == 0, done.stderr
    assert env_file(shimmed)['OP_MODEL_CACHE_DIR'] == 'weights'
    for sub in SUBDIRS:
        assert (shimmed.root / 'inst' / 'weights' / sub).is_dir(), sub


def test_no_option_leaves_the_default_layout(shimmed: Shimmed) -> None:
    done = configure(shimmed)
    assert done.returncode == 0, done.stderr
    assert not env_file(shimmed).get('OP_MODEL_CACHE_DIR')
    root = shimmed.root / 'inst'
    assert (root / 'cache' / 'huggingface').is_dir()
    assert (root / 'cache' / 'vllm').is_dir()
    assert (root / 'cache' / 'pytorch_models').is_dir()


def test_a_later_run_without_the_option_keeps_the_folder(shimmed: Shimmed, tmp_path: Path) -> None:
    cache = tmp_path / 'kept'
    assert configure(shimmed, '--model-cache', str(cache)).returncode == 0
    again = configure(shimmed)
    assert again.returncode == 0, again.stderr
    assert env_file(shimmed)['OP_MODEL_CACHE_DIR'] == str(cache)


def test_a_path_that_is_a_file_is_refused_and_nothing_is_written(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    target = tmp_path / 'a-file'
    target.write_text('x')
    done = dry(shimmed, '--model-cache', str(target))
    assert done.returncode != 0
    assert '--model-cache' in done.stderr
    assert 'is a file' in done.stderr
    assert target.read_text() == 'x'


@pytest.mark.skipif(os.getuid() == 0, reason='root can write anywhere')
@pytest.mark.parametrize('nested', [False, True])
def test_a_folder_the_user_cannot_write_is_refused(
    shimmed: Shimmed, tmp_path: Path, nested: bool
) -> None:
    locked = tmp_path / 'locked'
    locked.mkdir()
    locked.chmod(0o500)
    try:
        target = locked / 'models' if nested else locked
        done = dry(shimmed, '--model-cache', str(target))
        assert done.returncode != 0
        assert 'not writable' in done.stderr
        assert not (locked / 'models').exists()
    finally:
        locked.chmod(0o700)


def test_a_dry_run_makes_no_cache_folder(shimmed: Shimmed, tmp_path: Path) -> None:
    cache = tmp_path / 'dry-cache'
    done = dry(shimmed, '--model-cache', str(cache))
    assert done.returncode == 0, done.stderr
    assert not cache.exists()


def test_offline_models_sets_the_hub_offline_switch(shimmed: Shimmed) -> None:
    done = configure(shimmed, '--offline-models')
    assert done.returncode == 0, done.stderr
    assert env_file(shimmed)['HF_HUB_OFFLINE'] == '1'


def test_offline_is_off_by_default(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    assert env_file(shimmed).get('HF_HUB_OFFLINE', '0') != '1'


def test_start_makes_the_folders_of_the_setting_as_the_invoking_user(
    shimmed: Shimmed, inst: Path, tmp_path: Path
) -> None:
    shimmed.flag('allow_mutations')
    cache = tmp_path / 'cli-cache'
    with (inst / '.env').open('a') as fh:
        fh.write(f'OP_MODEL_CACHE_DIR={cache}\n')
    done = cli(shimmed, inst, 'start')
    assert done.returncode == 0, done.stderr
    for sub in SUBDIRS:
        assert (cache / sub).is_dir(), sub
        assert (cache / sub).stat().st_uid == os.getuid()


@pytest.mark.parametrize(
    ('env_line', 'expect_hf', 'expect_weights'),
    [
        ('', 'ROOT/cache/huggingface', 'ROOT/cache/pytorch_models'),
        ('OP_MODEL_CACHE_DIR=', 'ROOT/cache/huggingface', 'ROOT/cache/pytorch_models'),
        ('OP_MODEL_CACHE_DIR=/srv/m', '/srv/m/huggingface', '/srv/m/pytorch_models'),
        ('OP_MODEL_CACHE_DIR=rel', 'ROOT/rel/huggingface', 'ROOT/rel/pytorch_models'),
    ],
)
def test_the_resolved_folders_follow_the_compose_defaults(
    tmp_path: Path, env_line: str, expect_hf: str, expect_weights: str
) -> None:
    (tmp_path / '.env').write_text(env_line + '\n')
    root = str(tmp_path)
    done = run_bash(f'source {LIB}; model_cache_hub_dir "{root}"; model_cache_weights_dir "{root}"')
    assert done.returncode == 0, done.stderr
    hub, weights = done.stdout.split()
    assert hub == expect_hf.replace('ROOT', root)
    assert weights == expect_weights.replace('ROOT', root)


def _preflight(tmp_path: Path, cache_fs: str, cache_free_kib: int) -> subprocess.CompletedProcess:
    """disk_preflight for a new install whose model cache sits on its own (stubbed) filesystem."""
    (tmp_path / 'inst').mkdir(parents=True)
    (tmp_path / 'nas').mkdir()
    stub = (
        f'_df_row() {{ case "$1" in "{tmp_path}/nas"*) echo "{cache_fs}|/nas|{cache_free_kib}";; '
        '*) echo "rootfs|/|1073741824";; esac; }; '
        'docker() { return 1; }; '
    )
    return run_bash(
        f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; {stub}'
        f'OP_REAL_DIR="{tmp_path}/inst" DIR_STATE=fresh OP_FORCE=0 ENV_FILE=/nonexistent '
        f'OP_MODEL_CACHE_DIR="{tmp_path}/nas/cache"; disk_preflight "core"'
    )


def test_the_disk_check_reads_the_free_space_of_a_cache_on_another_filesystem(
    tmp_path: Path,
) -> None:
    refused = _preflight(tmp_path, 'nasfs', 5 * 1024 * 1024)
    assert refused.returncode != 0
    assert 'model cache' in refused.stderr
    assert 'nas' in refused.stderr


def test_a_roomy_cache_or_one_on_the_install_filesystem_passes_the_disk_check(
    tmp_path: Path,
) -> None:
    roomy = _preflight(tmp_path / 'a', 'nasfs', 500 * 1024 * 1024)
    assert roomy.returncode == 0, roomy.stderr
    same = _preflight(tmp_path / 'b', 'rootfs', 5 * 1024 * 1024)
    assert same.returncode == 0, same.stderr


def test_the_mobileclip_weights_download_names_a_commit_not_a_branch() -> None:
    """MobileCLIP2-S2 must work in a library-only install: its weights land in pytorch_models (the
    cache folder's share) and are fetched from Apple's repo at one pinned commit, the file the
    ``mobileclip`` package reads (not the OpenCLIP repackaging)."""
    import importlib
    import sys

    sys.path.insert(0, str(REPO_ROOT / 'export'))
    source = importlib.import_module('model_sources').MOBILECLIP2_S2
    assert re.fullmatch(
        r'https://huggingface\.co/apple/MobileCLIP2-S2/resolve/[0-9a-f]{40}/mobileclip2_s2\.pt',
        source.urls[0],
    ), source.urls
