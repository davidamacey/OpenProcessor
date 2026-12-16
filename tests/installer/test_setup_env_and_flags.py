"""The written .env and summary, tier selection, flag validation and exit codes."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, dry, env_file, env_only
from installer_harness import GPU_HOST, PROJECT, RELEASE


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

FACE_MODELS = {
    'scrfd_10g_bnkps',
    'arcface_w600k_r50',
    'scrfd_10g_bnkps_uint8',
    'arcface_w600k_r50_uint8',
}


# --- .env content ------------------------------------------------------------------


def test_summary_names_no_search_service_heap(shimmed: Shimmed) -> None:
    result = configure(shimmed)
    assert result.returncode == 0, result.stderr
    assert 'OpenSearch' not in result.stdout
    assert 'heap' not in result.stdout
    assert 'shard budget' not in result.stdout


def test_rerun_is_idempotent_and_keeps_user_values(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    env_path = shimmed.root / 'inst' / '.env'
    first = env_path.read_text()
    assert configure(shimmed).returncode == 0
    assert env_path.read_text() == first, 'a re-run changed .env'
    assert list((shimmed.root / 'inst' / 'backups').iterdir()), 'a re-run must back up first'


def test_vlm_tier_writes_the_catalog_keys(shimmed: Shimmed) -> None:
    result = configure(shimmed, tiers='vlm')
    assert result.returncode == 0, result.stderr
    env = env_file(shimmed)
    lock = dict(
        ln.split('=', 1)
        for ln in (shimmed.root / 'inst' / 'images.lock').read_text().splitlines()
        if ln and not ln.startswith('#')
    )
    assert env['VLM_SERVED_MODEL_NAME'] == 'local-vlm'
    assert re.fullmatch(r'[0-9a-f]{40}', env['VLM_REVISION'])
    assert env['OP_VLM_MODEL'] == 'local-vlm'
    # the model's serving arguments are written too, so an earlier model's can never outlive the switch
    assert {'VLM_REASONING_PARSER', 'VLM_CHAT_TEMPLATE', 'VLM_EXTRA_ARGS'} <= set(env)
    assert env['OP_VLM_URL'] == 'http://vlm:8000/v1'
    assert env['VLM_IMAGE'] == lock['vlm_gemma4']
    assert env['VLM_GPU_MEMORY_UTILIZATION'] == '0.42'
    assert env['VLM_LIMIT_MM_IMAGES'] == env['OP_VLM_MAX_IMAGES_PER_CALL'] == '8'
    assert 'vlm' in env['COMPOSE_PROFILES'].split(',')


def test_render_tier_turns_on_the_render_profile_and_pins_the_render_image(
    shimmed: Shimmed,
) -> None:
    """The slideshow worker is in compose profile `render`; the tier is how an install gets it."""
    result = configure(shimmed, tiers='render')
    assert result.returncode == 0, result.stderr
    env = env_file(shimmed)
    profiles = env['COMPOSE_PROFILES'].split(',')
    assert 'render' in profiles
    assert 'curation' not in profiles, 'render needs the core services only'
    assert env['OP_LIBRARY_RENDER_IMAGE'].startswith('davidamacey/openprocessor-library-render@')


def test_a_core_install_has_no_render_profile(shimmed: Shimmed) -> None:
    assert configure(shimmed, tiers='core').returncode == 0
    assert 'render' not in env_file(shimmed)['COMPOSE_PROFILES'].split(',')


def test_the_help_and_the_unknown_tier_message_name_the_render_tier(shimmed: Shimmed) -> None:
    result = dry(shimmed, tiers='nonesuch')
    assert result.returncode == 2
    assert 'render' in result.stderr.split('known:')[1]
    assert 'cropwright,render' in shimmed.run(['--help']).stdout


def test_vlm_tier_refused_where_no_tested_entry_fits(shimmed: Shimmed) -> None:
    shimmed.gpus('0, NVIDIA GeForce RTX 4090, 24564, 0, 8.9\n')
    result = dry(shimmed, tiers='vlm')
    assert result.returncode == 4
    assert 'no tested catalog entry fits' in result.stderr


def test_unverified_vlm_only_by_explicit_id_and_force(shimmed: Shimmed) -> None:
    shimmed.gpus('0, NVIDIA GeForce RTX 4090, 24564, 0, 8.9\n')
    assert dry(shimmed, '--vlm-model-id', 'qwen2.5-vl-7b-awq', tiers='vlm').returncode == 4
    result = configure(shimmed, '--vlm-model-id', 'qwen2.5-vl-7b-awq', '--force', tiers='vlm')
    assert result.returncode == 0, result.stderr
    assert 'unverified/experimental' in result.stderr
    assert env_file(shimmed)['VLM_CATALOG_ID'] == 'qwen2.5-vl-7b-awq'


def test_host_shaped_three_gpus_write_the_placement(shimmed: Shimmed, tmp_path: Path) -> None:
    shimmed.gpus(GPU_HOST)
    tok = tmp_path / 'tok'
    tok.write_text('hf_TESTSECRET1234567890\n')
    tok.chmod(0o600)
    result = configure(
        shimmed, '--skip-models', tiers='segmenter,vlm,trainer', HF_TOKEN_FILE=str(tok)
    )
    assert result.returncode == 0, result.stderr
    env = env_file(shimmed)
    assert env['FRAME_ENGINE_GPU_ID'] == env['API_GPU_ID'] == '1'
    assert env['VLM_GPU_ID'] == '0'
    assert env['SEGMENTER_GPU_ID'] == env['OP_TRAIN_GPU_ORDER'] == env['EVALUATOR_GPU_ID'] == '2'
    assert env['MEDIA_GPU_ID'] == '2'
    assert env['OP_GPU_ALLOWED_IDS'] == '0,1,2'
    assert env['OP_GPU_LABELS'].startswith('0=NVIDIA RTX A6000,1=NVIDIA GeForce RTX 3080 Ti')


def test_segmenter_tier_sets_api_segmenter_url(shimmed: Shimmed, tmp_path: Path) -> None:
    # /models/status builds the sam3 row from OP_SEGMENTER_URL only (#113).
    shimmed.gpus(GPU_HOST)
    tok = tmp_path / 'tok'
    tok.write_text('hf_TESTSECRET1234567890\n')
    tok.chmod(0o600)
    result = configure(shimmed, '--skip-models', tiers='segmenter', HF_TOKEN_FILE=str(tok))
    assert result.returncode == 0, result.stderr
    assert env_file(shimmed)['OP_SEGMENTER_URL'] == 'http://segmenter:8000'


def test_no_segmenter_tier_leaves_segmenter_url_unset(shimmed: Shimmed) -> None:
    result = configure(shimmed)
    assert result.returncode == 0, result.stderr
    assert not env_file(shimmed).get('OP_SEGMENTER_URL')


# --- HF token ----------------------------------------------------------------------


def test_gated_tier_without_token_exits_6(shimmed: Shimmed) -> None:
    result = dry(shimmed, tiers='segmenter')
    assert result.returncode == 6
    assert 'HF_TOKEN_FILE' in result.stderr


def test_rejected_token_exits_6_with_licence_hint(shimmed: Shimmed, tmp_path: Path) -> None:
    tok = tmp_path / 'tok'
    tok.write_text('hf_TESTSECRET1234567890\n')
    tok.chmod(0o600)
    shimmed.flag('hf_code', '403')
    result = dry(shimmed, tiers='segmenter', HF_TOKEN_FILE=str(tok))
    assert result.returncode == 6
    assert 'accept the license at https://huggingface.co/facebook/sam3' in result.stderr


def test_core_never_asks_for_a_token(shimmed: Shimmed) -> None:
    result = dry(shimmed)
    assert result.returncode == 0
    assert 'no HuggingFace token needed' in result.stdout
    assert not [ln for ln in shimmed.log_lines('curl') if 'huggingface.co' in ln]


# --- flags -------------------------------------------------------------------------


def test_unknown_flag_exits_2(shimmed: Shimmed) -> None:
    assert shimmed.run(['--not-a-real-flag']).returncode == 2


def test_missing_flag_value_exits_2_with_a_message(shimmed: Shimmed) -> None:
    result = shimmed.run(['--dir'])
    assert result.returncode == 2
    assert '--dir needs a value' in result.stderr
    assert 'unbound variable' not in result.stderr


def test_invalid_values_exit_2(shimmed: Shimmed) -> None:
    for args in (
        ['--project', 'Bad Name'],
        ['--port-base', 'abc'],
        ['--profile', 'huge'],
        ['--bind', 'example.com'],
        ['--bind', '::1'],
        ['--image-tag', 'latest'],
        ['--purge-data'],
    ):
        assert shimmed.run(['--dry-run', *args]).returncode == 2, args


def test_unattended_truthy_values(shimmed: Shimmed) -> None:
    for value in ('true', 'yes', '1'):
        result = shimmed.run(
            [
                '--dry-run',
                '--dir',
                'inst',
                '--project',
                PROJECT,
                '--version',
                RELEASE,
                '--tiers',
                'core',
                '--bind',
                '0.0.0.0',
            ],
            OP_UNATTENDED=value,
        )
        assert 'OP_ALLOW_PUBLIC_BIND=1' in result.stderr, value


def test_cpu_exits_4_with_the_honest_message(shimmed: Shimmed) -> None:
    result = dry(shimmed, '--cpu')
    assert result.returncode == 4
    assert 'no CPU inference path' in result.stderr


def test_no_gpu_exits_4(shimmed: Shimmed) -> None:
    shimmed.gpus(None)
    assert dry(shimmed).returncode == 4


# --- messages a first-time user reads -----------------------------------------------


def test_cpu_alone_says_so_instead_of_claiming_no_gpu(shimmed: Shimmed) -> None:
    result = dry(shimmed, '--cpu')
    assert result.returncode == 4
    assert '--cpu on its own' in result.stderr
    assert 'No usable NVIDIA GPU' not in result.stderr


def test_bad_version_is_refused_before_any_preflight(shimmed: Shimmed) -> None:
    result = dry(shimmed, '--version', '1.2')
    assert result.returncode == 2
    assert 'Preflight' not in result.stdout


def test_a_default_install_summary_keeps_the_plain_health_url(shimmed: Shimmed) -> None:
    result = configure(shimmed)
    assert result.returncode == 0, result.stderr
    health = [ln for ln in result.stdout.splitlines() if ln.startswith('    API health')]
    assert health
    assert '503' not in health[0]


def test_low_disk_error_names_the_install_dir_even_in_a_dry_run(shimmed: Shimmed) -> None:
    shimmed.flag('low_disk')
    result = dry(shimmed)
    assert result.returncode != 0
    assert str(shimmed.root / 'inst') in result.stderr
    assert 'have 4 GB' in result.stderr


def test_a_fresh_dir_needs_the_full_estimate(shimmed: Shimmed) -> None:
    shimmed.flag('free_kib', str(30 * 1024 * 1024))
    shimmed.flag('du_kib', str(15 * 1024 * 1024))
    result = dry(shimmed)
    assert result.returncode != 0
    assert 'need ~67 GB' in result.stderr
    assert 'already installed' not in result.stderr


def test_an_upgrade_gets_credit_for_what_the_install_already_holds(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    shimmed.flag('free_kib', str(30 * 1024 * 1024))
    # the du shim answers per directory; three install dirs exist (models, data, cache; the weights are in cache/ since 0.8.0)
    shimmed.flag('du_kib', str(2 * 1024 * 1024))
    low = dry(shimmed)
    assert low.returncode != 0
    assert 'estimate 67 GB, already installed 6 GB' in low.stderr
    shimmed.flag('du_kib', str(15 * 1024 * 1024))
    ok = dry(shimmed)
    assert ok.returncode == 0, ok.stderr


def test_a_dry_run_checks_free_disk_on_the_target_filesystem(shimmed: Shimmed) -> None:
    # The dry run works on a scratch copy under TMPDIR; the free space that
    # matters is the install dir's own filesystem (#363).
    import shutil
    import tempfile

    scratch_parent = tempfile.mkdtemp(prefix='op-dry-tmp-')
    try:
        (shimmed.state / 'low_disk_path').write_text(str(shimmed.root))
        result = dry(shimmed, TMPDIR=scratch_parent)
    finally:
        shutil.rmtree(scratch_parent, ignore_errors=True)
    assert result.returncode != 0
    assert str(shimmed.root / 'inst') in result.stderr
    assert 'have 4 GB' in result.stderr


def test_install_creates_every_bind_mount_source_as_the_user(shimmed: Shimmed) -> None:
    # Docker creates a missing bind source root-owned on the first `up`, which
    # later blocks `openprocessor vlm key set` and removing the install dir.
    assert configure(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    assert (inst / 'secrets' / 'vlm').is_dir()
    assert oct((inst / 'secrets').stat().st_mode & 0o777) == '0o700'
    assert (inst / 'data' / 'source').is_dir()


def test_no_faces_writes_the_switch_and_drops_the_face_models(shimmed: Shimmed) -> None:
    result = configure(shimmed, '--no-faces')
    assert result.returncode == 0, result.stderr
    env = env_file(shimmed)
    assert env['OP_FACES_ENABLED'] == 'false'
    required = env['OP_REQUIRED_MODELS'].split(',')
    assert 'yolov11_small_trt_end2end' in required
    assert not FACE_MODELS & set(required)


def test_without_no_faces_the_env_does_not_carry_the_switch(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    assert 'OP_FACES_ENABLED' not in env_file(shimmed)


@pytest.mark.parametrize(
    ('cpus', 'workers'), [('1', '1'), ('12', '12'), ('32', '32'), ('96', '32')]
)
def test_api_workers_is_min_of_nproc_and_32(shimmed: Shimmed, cpus: str, workers: str) -> None:
    result = configure(shimmed, OP_NPROC=cpus)
    assert result.returncode == 0, result.stderr
    assert env_file(shimmed)['API_WORKERS'] == workers


def test_api_workers_the_user_set_is_kept_on_rerun(shimmed: Shimmed) -> None:
    assert configure(shimmed, OP_NPROC='12').returncode == 0
    env_path = shimmed.root / 'inst' / '.env'
    env_path.write_text(env_path.read_text() + 'API_WORKERS=3\n')
    assert configure(shimmed, OP_NPROC='12').returncode == 0
    assert env_file(shimmed)['API_WORKERS'] == '3'


# --- the retired --control-plane-only mode -------------------------------------------


def test_the_control_plane_only_flag_is_refused_and_says_what_to_do(shimmed: Shimmed) -> None:
    shimmed.gpus(None)
    result = dry(shimmed, '--cpu', '--control-plane-only')
    assert result.returncode == 2
    assert 'Preflight' not in result.stdout
    assert 'no longer exists' in result.stderr
    assert 'without the engine' in result.stderr
    assert 'NVIDIA GPU' in result.stderr


def test_the_control_plane_only_variable_is_refused_too(shimmed: Shimmed) -> None:
    result = dry(shimmed, OP_CONTROL_PLANE_ONLY='1')
    assert result.returncode == 2
    assert 'no longer exists' in result.stderr


def _installed_as_0_6_0_control_plane_only(shimmed: Shimmed, how: str) -> Path:
    inst = shimmed.root / 'inst'
    assert configure(shimmed).returncode == 0
    if how == 'state':
        state = inst / '.install' / 'state.json'
        # the 0.6.0 installer recorded this key; state_get reads the file line by line
        state.write_text(state.read_text().replace('{\n', '{\n  "control_plane_only": "1",\n', 1))
    else:
        (inst / 'docker-compose.cpu.yml').write_text('services: {}\n')
    return inst


@pytest.mark.parametrize('how', ['state', 'overlay'])
def test_an_upgrade_of_a_control_plane_only_install_refuses_before_touching_anything(
    shimmed: Shimmed, how: str
) -> None:
    inst = _installed_as_0_6_0_control_plane_only(shimmed, how)
    result = configure(shimmed)
    assert result.returncode == 2
    assert 'control-plane-only' in result.stderr
    assert 'without the engine' in result.stderr
    assert not (inst / 'backups').exists()


# --- --data-dir and --source-root --------------------------------------------------


def _managed(shimmed: Shimmed) -> str:
    return (shimmed.root / 'inst' / '.install' / 'managed.env').read_text()


def test_data_dir_and_source_root_flags_write_the_env_and_managed_lines(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    fast, photos = tmp_path / 'fast', tmp_path / 'photos'
    photos.mkdir()
    result = configure(shimmed, '--data-dir', str(fast), '--source-root', str(photos))
    assert result.returncode == 0, result.stderr
    env = env_file(shimmed)
    assert env['OP_DATA_DIR'] == str(fast)
    assert env['OP_SOURCE_ROOT_HOST'] == str(photos)
    # both are starter names of env.template: they live in .env, never in managed.env
    assert env_only(shimmed)['OP_DATA_DIR'] == str(fast)
    assert env_only(shimmed)['OP_SOURCE_ROOT_HOST'] == str(photos)
    assert 'OP_DATA_DIR' not in _managed(shimmed)
    for sub in ('postgres', 'valkey', 'store', 'store/landing'):
        assert (fast / sub).is_dir(), sub


def test_the_env_vars_do_what_the_flags_do(shimmed: Shimmed, tmp_path: Path) -> None:
    fast, photos = tmp_path / 'fast', tmp_path / 'photos'
    result = configure(shimmed, OP_DATA_DIR=str(fast), OP_SOURCE_ROOT_HOST=str(photos))
    assert result.returncode == 0, result.stderr
    env = env_file(shimmed)
    assert (env['OP_DATA_DIR'], env['OP_SOURCE_ROOT_HOST']) == (str(fast), str(photos))
    assert (fast / 'store' / 'landing').is_dir()


@pytest.mark.parametrize('flag', ['--data-dir', '--source-root'])
def test_a_relative_path_is_refused_before_anything_is_written(shimmed: Shimmed, flag: str) -> None:
    result = configure(shimmed, flag, 'relative/dir')
    assert result.returncode == 2
    assert 'absolute' in result.stderr
    assert not (shimmed.root / 'inst' / '.env').exists()


def test_a_rerun_without_the_flags_keeps_the_values(shimmed: Shimmed, tmp_path: Path) -> None:
    fast, photos = tmp_path / 'fast', tmp_path / 'photos'
    assert configure(shimmed, '--data-dir', str(fast), '--source-root', str(photos)).returncode == 0
    assert configure(shimmed).returncode == 0
    env = env_file(shimmed)
    assert (env['OP_DATA_DIR'], env['OP_SOURCE_ROOT_HOST']) == (str(fast), str(photos))


def test_a_flag_wins_over_the_value_already_there_and_a_users_own_value_survives_without_it(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    mine, other = tmp_path / 'mine', tmp_path / 'other'
    assert configure(shimmed).returncode == 0
    env_path = shimmed.root / 'inst' / '.env'
    env_path.write_text(
        env_path.read_text().replace('OP_SOURCE_ROOT_HOST=./data', f'OP_SOURCE_ROOT_HOST={mine}')
    )
    assert configure(shimmed).returncode == 0
    assert env_file(shimmed)['OP_SOURCE_ROOT_HOST'] == str(mine)
    assert configure(shimmed, '--source-root', str(other)).returncode == 0
    assert env_file(shimmed)['OP_SOURCE_ROOT_HOST'] == str(other)


# --- --backup-dir ------------------------------------------------------------------


def test_backup_dir_flag_and_env_var_are_written_to_the_env_and_the_folder_is_made(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    flagged, from_env = tmp_path / 'flagged', tmp_path / 'from-env'
    result = configure(shimmed, '--backup-dir', str(flagged))
    assert result.returncode == 0, result.stderr
    assert env_file(shimmed)['OP_BACKUP_DIR'] == str(flagged)
    assert f'OP_BACKUP_DIR={flagged}' in _managed(shimmed)
    assert flagged.is_dir()
    result = configure(shimmed, OP_BACKUP_DIR=str(from_env))
    assert result.returncode == 0, result.stderr
    assert env_file(shimmed)['OP_BACKUP_DIR'] == str(from_env)
    assert from_env.is_dir()


def test_a_rerun_without_the_backup_dir_keeps_the_installed_one(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    mine = tmp_path / 'mine'
    assert configure(shimmed, '--backup-dir', str(mine)).returncode == 0
    assert configure(shimmed).returncode == 0
    assert env_file(shimmed)['OP_BACKUP_DIR'] == str(mine)


def test_a_relative_backup_dir_is_refused_before_anything_is_written(shimmed: Shimmed) -> None:
    result = configure(shimmed, '--backup-dir', 'relative/dir')
    assert result.returncode == 2
    assert 'absolute' in result.stderr
    assert not (shimmed.root / 'inst' / '.env').exists()
