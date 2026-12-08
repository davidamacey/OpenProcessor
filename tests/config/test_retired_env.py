"""``src/config/retired_env.py`` — startup guard for retired env-var names.

A clean break, no aliases. A
retired name being *set* must fail loudly at startup, naming its
replacement, rather than being silently ignored (which would look like
a working config that quietly does nothing -- e.g. a stale
``OP_DB_BACKUP_INTERVAL_H`` that no longer schedules anything).
"""

from __future__ import annotations

import pytest

from src.config.retired_env import RETIRED_ENV, reject_retired_env


def test_the_table_holds_only_names_retired_since_the_search_and_file_stack_ended() -> None:
    assert RETIRED_ENV['OP_DB_BACKUP_DIR'] == 'OP_BACKUP_DIR'
    assert RETIRED_ENV['OP_INGEST_INFLIGHT_MB'].startswith('removed:')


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
    monkeypatch.setenv('OP_DB_BACKUP_DIR', './db-backups')
    with pytest.raises(RuntimeError) as exc_info:
        reject_retired_env()
    msg = str(exc_info.value)
    assert 'OP_DB_BACKUP_DIR was renamed to OP_BACKUP_DIR' in msg


def test_multiple_retired_names_set_reports_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_DB_BACKUP_DIR', 'x')
    monkeypatch.setenv('OP_TRITON_URL', 'y')
    with pytest.raises(RuntimeError) as exc_info:
        reject_retired_env()
    msg = str(exc_info.value)
    assert 'OP_DB_BACKUP_DIR' in msg
    assert 'OP_TRITON_URL' in msg


def test_a_removed_name_says_what_to_use_and_is_not_called_a_rename(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_CROP_DUP_THRESHOLD', '0.9')
    with pytest.raises(RuntimeError) as exc_info:
        reject_retired_env()
    msg = str(exc_info.value)
    assert 'OP_CROP_DUP_THRESHOLD was removed' in msg
    assert 'near_dup_profile' in msg
    assert 'renamed' not in msg


def test_a_worker_entry_point_rejects_retired_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import sys

    from scripts.curation.bakeoff import bakeoff_runner

    monkeypatch.setenv('OP_DB_BACKUP_KEEP', '7')
    monkeypatch.setattr(sys, 'argv', ['bakeoff_runner', '--job', str(tmp_path / 'none.json')])
    with pytest.raises(RuntimeError, match='OP_DB_BACKUP_KEEP'):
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


@pytest.mark.parametrize(
    'name', ['OP_CROP_CACHE_DIR', 'OP_CROP_CACHE_MAX_BYTES', 'GEMMA_CROP_CACHE_DIR']
)
def test_the_crop_cache_settings_are_refused_at_start_as_removed(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, '/dev/shm/x')
    with pytest.raises(RuntimeError, match=r'removed: derived files live in the store'):
        reject_retired_env()


def test_the_retired_database_backup_interval_names_the_backup_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_DB_BACKUP_INTERVAL_H', '6')
    with pytest.raises(RuntimeError, match=r'OP_DB_BACKUP_INTERVAL_H.*per backup target'):
        reject_retired_env()


def test_the_old_keep_count_is_refused_with_the_per_target_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_DB_BACKUP_KEEP', '7')
    with pytest.raises(RuntimeError, match=r'OP_DB_BACKUP_KEEP.*per backup target'):
        reject_retired_env()


def test_the_ingest_load_profile_is_refused_naming_both_new_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_LOAD_PROFILE', 'ingest')
    with pytest.raises(
        RuntimeError, match=r'OP_LOAD_PROFILE.*OP_TRITON_PRELOAD.*OP_TRITON_ON_DEMAND'
    ):
        reject_retired_env()
