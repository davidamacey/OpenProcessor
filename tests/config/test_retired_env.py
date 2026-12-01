"""``src/config/retired_env.py`` — startup guard for retired env-var names.

A clean break, no aliases. A
retired name being *set* must fail loudly at startup, naming its
replacement, rather than being silently ignored (which would look like
a working config that quietly does nothing -- e.g. a stale ``SAM3_URL``
turning the segmenter off with no error).
"""

from __future__ import annotations

import pytest

from src.config.retired_env import RETIRED_ENV, reject_retired_env


def test_retired_env_table_covers_every_section_3_name() -> None:
    expected_old_names = {
        'VLM_URL',
        'GEMMA_URL',
        'OPENWEBUI_BASE_URL',
        'OPENWEBUI_MODEL',
        'OPENWEBUI_API_KEY',
        'VLM_IMAGES_PER_CALL',
        'GEMMA_IMAGES_PER_CALL',
        'VLM_HTTPX_MAX_CONNECTIONS',
        'GEMMA_HTTPX_MAX_CONNECTIONS',
        'VLM_HTTPX_KEEPALIVE',
        'GEMMA_HTTPX_KEEPALIVE',
        'SAM3_URL',
        'SAM3_URLS',
        'SAM3_HTTPX_MAX_CONNECTIONS',
        'SAM3_HTTPX_KEEPALIVE',
        'SAM3_SKIP_VLM_VERIFY_SCORE',
        'SAM3_SKIP_GEMMA_VERIFY_SCORE',
        'SAM_WORKER_VLM_CONCURRENCY',
        'SAM_WORKER_GEMMA_CONCURRENCY',
        'SAM_WORKER_VLM_VISIBLE_CONCURRENCY',
        'SAM_WORKER_GEMMA_VISIBLE_CONCURRENCY',
        'SAM_WORKER_METRICS_PORT',
        'OP_REGION_DETECTION_SAM_TEXT_PROMPT',
        'GEMMA_CROP_CACHE_DIR',
        # Bake-offs score every class.
        'OP_BAKEOFF_PROFILE_TARGET_CLASS_ID',
        'OP_BAKEOFF_PROFILE_TARGET_CLASS_NAME',
    }
    assert expected_old_names <= set(RETIRED_ENV)


@pytest.mark.parametrize('old_name', sorted(RETIRED_ENV))
def test_each_retired_name_raises_naming_its_replacement(
    old_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(old_name, 'x')
    with pytest.raises(RuntimeError, match=RETIRED_ENV[old_name]):
        reject_retired_env()


def test_no_retired_names_set_is_a_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in RETIRED_ENV:
        monkeypatch.delenv(name, raising=False)
    reject_retired_env()  # must not raise


def test_error_names_both_old_and_new(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SAM3_URL', 'http://old-sam3:8000')
    with pytest.raises(RuntimeError) as exc_info:
        reject_retired_env()
    msg = str(exc_info.value)
    assert 'SAM3_URL' in msg
    assert 'OP_SEGMENTER_URL' in msg


def test_multiple_retired_names_set_reports_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SAM3_URL', 'x')
    monkeypatch.setenv('GEMMA_URL', 'y')
    with pytest.raises(RuntimeError) as exc_info:
        reject_retired_env()
    msg = str(exc_info.value)
    assert 'SAM3_URL' in msg
    assert 'GEMMA_URL' in msg


def test_removed_bakeoff_target_class_env_says_what_to_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_BAKEOFF_PROFILE_TARGET_CLASS_NAME', 'object')
    with pytest.raises(RuntimeError) as exc_info:
        reject_retired_env()
    msg = str(exc_info.value)
    assert 'OP_BAKEOFF_PROFILE_TARGET_CLASS_NAME was removed' in msg
    assert 'OP_BAKEOFF_PROFILE_CLASS_FILTER' in msg
    assert 'renamed' not in msg


def test_bakeoff_evaluator_entry_point_rejects_retired_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import sys

    from scripts.curation.bakeoff import bakeoff_runner

    monkeypatch.setenv('OP_BAKEOFF_PROFILE_TARGET_CLASS_ID', '0')
    monkeypatch.setattr(sys, 'argv', ['bakeoff_runner', '--job', str(tmp_path / 'none.json')])
    with pytest.raises(RuntimeError, match='OP_BAKEOFF_PROFILE_TARGET_CLASS_ID'):
        bakeoff_runner.main()


@pytest.mark.parametrize(
    'prefix', ['OP_INGEST_PRIMARY_', 'OP_INGEST_SECONDARY_', 'OP_REGION_DETECTION_']
)
def test_every_profile_feature_output_override_is_retired(
    prefix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = f'{prefix}FEATURE_OUTPUT'
    assert name in RETIRED_ENV
    monkeypatch.setenv(name, 'sppf_feat')
    with pytest.raises(RuntimeError, match=name):
        reject_retired_env()


@pytest.mark.parametrize('name', ['OP_PROJECTS_INDEX', 'OP_GLOBAL_CONFIGS_INDEX'])
def test_the_control_index_names_are_retired_for_postgresql(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert RETIRED_ENV[name].startswith('removed:')
    assert 'PostgreSQL' in RETIRED_ENV[name]
    monkeypatch.setenv(name, 'op_anything')
    with pytest.raises(RuntimeError, match=f'{name} was removed'):
        reject_retired_env()


LEGACY_JOB_DIR_ENV = (
    'OP_REPROCESS_JOBS_DIR',
    'OP_ASSIST_JOBS_DIR',
    'OP_ASSIST_LOOP_JOBS_DIR',
    'OP_PROBE_JOBS_DIR',
    'OP_SELECT_JOBS_DIR',
    'OP_VIZ_JOBS_DIR',
    'OP_SCORES_STATE_DIR',
)


@pytest.mark.parametrize('name', LEGACY_JOB_DIR_ENV)
def test_a_legacy_job_directory_variable_is_refused_at_startup(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, '/jobs/x')
    with pytest.raises(RuntimeError, match=f'{name} was removed'):
        reject_retired_env()


def test_the_auto_label_state_dir_is_retired(monkeypatch: pytest.MonkeyPatch) -> None:
    assert RETIRED_ENV['OP_AUTO_LABEL_STATE_DIR'].startswith('removed:')
    monkeypatch.setenv('OP_AUTO_LABEL_STATE_DIR', '/jobs/auto_label')
    with pytest.raises(RuntimeError, match='OP_AUTO_LABEL_STATE_DIR was removed'):
        reject_retired_env()


@pytest.mark.parametrize(
    'name', ['OP_CROP_CACHE_DIR', 'OP_CROP_CACHE_MAX_BYTES', 'GEMMA_CROP_CACHE_DIR']
)
def test_the_crop_cache_settings_are_refused_at_start_as_removed(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, '/dev/shm/x')
    with pytest.raises(RuntimeError, match=r'removed: derived files live in the store'):
        reject_retired_env()


def test_the_index_prefix_is_refused_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_PROJECT_INDEX_PREFIX', 'op_')
    with pytest.raises(RuntimeError, match='OP_PROJECT_INDEX_PREFIX'):
        reject_retired_env()


def test_a_region_field_override_is_refused_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_REGION_FIELD_STATUS', 'roi_status')
    with pytest.raises(RuntimeError, match='OP_REGION_FIELD_STATUS'):
        reject_retired_env()


@pytest.mark.parametrize(
    'name',
    ['OP_FIELD_COVERAGE_TTL_S', 'OP_IMAGE_COUNTS_SWEEP_PER_TICK', 'OP_SHARDS_PER_HEAP_GB'],
)
def test_the_other_index_code_variables_are_refused(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, '1')
    with pytest.raises(RuntimeError, match=name):
        reject_retired_env()


@pytest.mark.parametrize(
    'name',
    [
        'OPENSEARCH_URL',
        'OPENSEARCH_INDEX',
        'OPENSEARCH_TIMEOUT',
        'OPENSEARCH_HEAP',
        'OPENSEARCH_PORT',
        'OPENSEARCH_IMAGE',
        'OPENSEARCH_DASHBOARDS_PORT',
        'OPENSEARCH_DASHBOARDS_IMAGE',
        'OP_OPENSEARCH_DATA',
    ],
)
def test_a_search_service_variable_is_refused_at_start(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, 'x')
    with pytest.raises(
        RuntimeError, match=rf'{name} was removed: the product runs no search service'
    ):
        reject_retired_env()


def test_the_retired_database_backup_interval_names_the_backup_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_DB_BACKUP_INTERVAL_H', '6')
    with pytest.raises(RuntimeError, match=r'OP_DB_BACKUP_INTERVAL_H.*per backup target'):
        reject_retired_env()


def test_the_old_backup_folder_variable_names_its_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_DB_BACKUP_DIR', './db-backups')
    with pytest.raises(RuntimeError, match=r'OP_DB_BACKUP_DIR.*OP_BACKUP_DIR'):
        reject_retired_env()


def test_the_old_keep_count_is_refused_with_the_per_target_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_DB_BACKUP_KEEP', '7')
    with pytest.raises(RuntimeError, match=r'OP_DB_BACKUP_KEEP.*per backup target'):
        reject_retired_env()
