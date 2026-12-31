"""`--model-cache DIR` (OP_MODEL_CACHE_DIR) and `--offline-models`: the model cache plan (chapter 6, card P4).

The setting names the one host folder that holds the Hugging Face hub cache, the vLLM cache and the
source weights; compose mounts it (tests/compose/test_model_cache_mounts.py). Folders are made by the
invoking user, never by Docker.

`--model-store DIR` (OP_MODEL_STORE_DIR) takes the downloaded files from a read-only host folder instead:
nothing makes, changes or removes anything in it, and a file it lacks is a refusal.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import test_cli_project
from _setup_dry_run_helpers import configure, dry, env_file
from installer_harness import PROJECT, REPO_ROOT, SCRIPT, install, run_bash
from test_cli_project import cli


if TYPE_CHECKING:
    import subprocess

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


# --- the model store: OP_MODEL_STORE_DIR --------------------------------------

STORE_SUBDIRS = ('pytorch_models', 'huggingface', 'vllm', 'sam3')


def _store(tmp_path: Path, *, without: str | None = None) -> Path:
    store = tmp_path / 'store'
    for sub in STORE_SUBDIRS:
        if sub != without:
            (store / sub).mkdir(parents=True)
            (store / sub / 'held').write_text('a published file')
    return store


def _state(folder: Path) -> dict[str, tuple[int, int, int]]:
    """Every path under ``folder`` with its owner, mode and change time: a write, chown, chmod or removal
    moves one of them."""
    return {
        str(p.relative_to(folder)): (p.lstat().st_uid, p.lstat().st_mode, p.lstat().st_ctime_ns)
        for p in [folder, *folder.rglob('*')]
    }


def test_the_store_is_written_to_env_and_nothing_is_done_to_it(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    store, cache = _store(tmp_path), tmp_path / 'cache'
    before = _state(store)
    # not uid 1000: the installer then hands folders to the container user
    (shimmed.bin / 'id').write_text(
        '#!/bin/bash\ncase "$*" in -u) echo 4321 ;; -g) echo 4322 ;; *) exec /usr/bin/id "$@" ;; esac\n'
    )

    done = configure(shimmed, '--model-store', str(store), '--model-cache', str(cache))

    assert done.returncode == 0, done.stderr
    assert env_file(shimmed)['OP_MODEL_STORE_DIR'] == str(store)
    assert _state(store) == before
    assert sorted(p.name for p in cache.iterdir()) == [
        'engines',
        'prepared',
        'pytorch_models',
        'tensorrt_timing',
    ]
    chowns = [ln for ln in shimmed.mutating_docker_calls() if '--entrypoint chown' in ln]
    assert chowns
    assert not [ln for ln in chowns if str(store) in ln or '/w/huggingface' in ln]


def test_uninstall_with_purge_leaves_the_store(shimmed: Shimmed, tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert install(shimmed, '--model-store', str(store)).returncode == 0
    before = _state(store)

    done = shimmed.run(
        ['--uninstall', '--purge-data', '--unattended', '--dir', 'inst'], OP_CONFIRM_PURGE=PROJECT
    )

    assert done.returncode == 0, done.stderr
    assert _state(store) == before
    assert not [ln for ln in shimmed.mutating_docker_calls() if str(store) in ln]


def test_a_later_run_without_the_option_keeps_the_store(shimmed: Shimmed, tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert configure(shimmed, '--model-store', str(store)).returncode == 0
    again = configure(shimmed)
    assert again.returncode == 0, again.stderr
    assert env_file(shimmed)['OP_MODEL_STORE_DIR'] == str(store)


def test_no_store_option_writes_no_setting(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    assert not env_file(shimmed).get('OP_MODEL_STORE_DIR')


@pytest.mark.parametrize('missing', STORE_SUBDIRS)
def test_a_store_without_one_of_its_folders_is_refused_and_not_filled_in(
    shimmed: Shimmed, tmp_path: Path, missing: str
) -> None:
    store = _store(tmp_path, without=missing)

    done = configure(shimmed, '--model-store', str(store))

    assert done.returncode != 0
    assert str(store) in done.stderr
    assert f'{missing}/' in done.stderr
    assert not (store / missing).exists()
    assert not (shimmed.root / 'inst' / '.env').exists(), 'refused before anything was installed'
    assert not shimmed.mutating_docker_calls()


@pytest.mark.parametrize(
    ('where', 'why'),
    [
        ('relative/store', 'relative/store is not an absolute path'),
        ('/nonexistent/store', 'the model store /nonexistent/store has no readable folder'),
    ],
)
def test_a_store_path_that_cannot_be_the_store_is_refused(
    shimmed: Shimmed, where: str, why: str
) -> None:
    done = dry(shimmed, '--model-store', where)
    assert done.returncode != 0
    assert why in done.stderr


@pytest.mark.parametrize(
    ('store', 'cache'),
    [
        ('{root}/inst/cache', ''),
        ('{tmp}/shared', '{tmp}/shared'),
        ('{tmp}/shared/store', '{tmp}/shared'),
        ('{tmp}/shared', '{tmp}/shared/cache'),
    ],
)
def test_a_store_the_install_would_write_in_is_refused(
    tmp_path: Path, store: str, cache: str
) -> None:
    root = tmp_path / 'inst'
    places = {'root': tmp_path, 'tmp': tmp_path}
    held = Path(store.format(**places))
    for sub in STORE_SUBDIRS:
        (held / sub).mkdir(parents=True)
    root.mkdir(exist_ok=True)
    (root / '.env').write_text(
        f'OP_MODEL_STORE_DIR={held}\nOP_MODEL_CACHE_DIR={cache.format(**places)}\n'
    )

    done = run_bash(
        f'log_error() {{ echo "$@" >&2; }}; source {LIB}; model_cache_make_dirs "{root}"'
    )

    assert done.returncode != 0
    assert 'outside' in done.stderr
    assert sorted(p.name for p in held.iterdir() if p.name in STORE_SUBDIRS) == sorted(
        STORE_SUBDIRS
    )


def test_the_downloaded_folders_resolve_to_the_store_and_the_weights_stay_in_the_cache(
    tmp_path: Path,
) -> None:
    (tmp_path / '.env').write_text('OP_MODEL_STORE_DIR=/srv/store\nOP_MODEL_CACHE_DIR=/srv/cache\n')
    root = str(tmp_path)
    done = run_bash(
        f'source {LIB}; model_cache_hub_dir "{root}"; model_cache_vllm_dir "{root}"; '
        f'model_cache_sam3_dir "{root}"; model_cache_weights_dir "{root}"'
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == [
        '/srv/store/huggingface',
        '/srv/store/vllm',
        '/srv/store/sam3',
        '/srv/cache/pytorch_models',
    ]


@pytest.mark.parametrize('missing', STORE_SUBDIRS)
def test_start_refuses_a_store_without_one_of_its_folders(
    shimmed: Shimmed, inst: Path, tmp_path: Path, missing: str
) -> None:
    shimmed.flag('allow_mutations')
    store = _store(tmp_path, without=missing)
    with (inst / '.env').open('a') as fh:
        fh.write(f'OP_MODEL_STORE_DIR={store}\n')

    done = cli(shimmed, inst, 'start')

    assert done.returncode != 0
    assert str(store) in done.stderr + done.stdout
    assert not (store / missing).exists()
    assert not [ln for ln in shimmed.mutating_docker_calls() if ' up ' in ln]


def test_the_segmenter_tier_refuses_a_store_without_the_sam3_files(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    store = _store(tmp_path)
    before = _state(store)

    done = configure(
        shimmed, '--model-store', str(store), tiers='core,segmenter', HF_TOKEN='hf_test'
    )

    assert done.returncode != 0
    assert f'{store}/sam3/model.safetensors' in done.stderr
    assert 'model store' in done.stderr
    assert _state(store) == before
    assert not [ln for ln in shimmed.log_lines('curl') if '/resolve/' in ln]


@pytest.mark.parametrize(
    ('files', 'good'),
    [
        ({'a.bin': b'pinned'}, True),
        ({'a.bin': b'other!'}, False),
        ({}, False),
    ],
)
def test_the_stores_sam3_files_are_checked_against_the_pins(
    tmp_path: Path, files: dict[str, bytes], good: bool
) -> None:
    folder = tmp_path / 'sam3'
    folder.mkdir()
    for name, content in files.items():
        (folder / name).write_bytes(content)
    before = _state(folder)
    pin = f'a.bin|{hashlib.sha256(b"pinned").hexdigest()}|6'
    done = run_bash(
        'log_error() { echo "$@" >&2; }; '
        f'source {REPO_ROOT / "scripts/lib/segmenter_weights.sh"}; SAM3_FILES=("{pin}"); '
        f'segmenter_weights_in_store "{folder}"'
    )
    assert (done.returncode == 0) is good, done.stderr
    assert (f'{folder}/a.bin' in done.stderr) is not good
    assert _state(folder) == before


def _vlm_row(catalog_id: str) -> dict[str, str]:
    rows = [
        line.split('\t')
        for line in (REPO_ROOT / 'examples/vlm/catalog.tsv').read_text().splitlines()
        if line and not line.startswith('#')
    ]
    return next(dict(zip(rows[0], row, strict=False)) for row in rows[1:] if row[0] == catalog_id)


def _vlm_snapshot(store: Path, row: dict[str, str]) -> Path:
    repo = row['hf_repo'].replace('/', '--')
    return store / 'vllm' / 'hub' / f'models--{repo}' / 'snapshots' / row['revision']


VLM_ID = 'qwen3-vl-4b'


@pytest.mark.parametrize(
    ('held', 'lacking'),
    [
        ((), 'config.json'),
        (('config.json',), 'model.safetensors'),
        (('config.json', 'model.safetensors.index.json', 'one.safetensors'), 'two.safetensors'),
        (('config.json', 'model.safetensors'), None),
        (
            ('config.json', 'model.safetensors.index.json', 'one.safetensors', 'two.safetensors'),
            None,
        ),
    ],
)
def test_the_vlm_tier_takes_its_model_from_the_store_or_refuses(
    shimmed: Shimmed, tmp_path: Path, held: tuple[str, ...], lacking: str | None
) -> None:
    store = _store(tmp_path)
    snapshot = _vlm_snapshot(store, _vlm_row(VLM_ID))
    snapshot.mkdir(parents=True)
    index = {'weight_map': {'a': 'one.safetensors', 'b': 'two.safetensors'}}
    for name in held:
        (snapshot / name).write_text(json.dumps(index) if name.endswith('.index.json') else 'x')

    done = configure(
        shimmed,
        '--model-store',
        str(store),
        '--vlm-model-id',
        VLM_ID,
        tiers='core,curation,vlm',
    )

    if lacking is None:
        assert done.returncode == 0, done.stderr
    else:
        assert done.returncode != 0
        assert f'{snapshot}/{lacking}' in done.stderr
        assert 'model store' in done.stderr
