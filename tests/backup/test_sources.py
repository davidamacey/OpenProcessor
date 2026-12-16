"""The paths a backup run copies, from a target's includes: what is on disk, what is left out and why."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

from src.db.repos.backup_targets import TargetRow
from src.services.backup import sources
from src.services.backup.sources import SourceEnv, SourcesError


def _target(**over: object) -> TargetRow:
    base: dict[str, Any] = {
        'target_key': 1,
        'target_id': uuid.uuid4(),
        'name': 'local',
        'kind': 'local',
        'repository': '/backup/local/repository',
        'enabled': True,
        'time_zone': 'UTC',
        'schedule_hour': 3,
        'every_hours': 24,
        'keep_daily': 14,
        'keep_weekly': 8,
        'keep_monthly': 12,
        'include_originals': False,
        'include_state_files': True,
        'include_promoted_models': True,
        'include_install_files': False,
        'include_sources': [],
        'verify_every_days': 7,
        'check_next_group': 1,
        'check_groups': 28,
    }
    base.update(over)
    return TargetRow(**base)


def _touch(path: Path, text: str = 'x') -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


@pytest.fixture
def disk(tmp_path: Path) -> SourceEnv:
    store = tmp_path / 'store'
    state = tmp_path / 'state'
    models = tmp_path / 'models'
    install = tmp_path / 'install'
    for folder in (store, state, models, install):
        folder.mkdir()
    return SourceEnv(
        store_dir=store,
        bucket=False,
        state_dir=state,
        models_dir=models,
        install_dir=install,
        promoted_models=(),
        folder_sources={},
    )


def _env(disk: SourceEnv, **over: object) -> SourceEnv:
    values = {**disk.__dict__, **over}
    return SourceEnv(**values)


def test_the_default_target_copies_the_state_folders_that_exist_and_no_originals(
    disk: SourceEnv,
) -> None:
    _touch(disk.state_dir / 'projects' / 'p1' / 'dataset.zip')
    _touch(disk.state_dir / 'training_runs' / 'r1' / 'best.pt')
    assert disk.store_dir is not None
    _touch(disk.store_dir / 'projects' / '1' / 'originals' / 'ab' / ('a' * 64))
    plan = sources.plan_sources(_target(), disk)
    assert set(plan.folders) == {disk.state_dir / 'projects', disk.state_dir / 'training_runs'}
    assert plan.files == ()
    assert any('uploaded photos are not copied' in s for s in plan.not_included)


def test_a_state_folder_that_does_not_exist_yet_is_not_an_error(disk: SourceEnv) -> None:
    plan = sources.plan_sources(_target(), disk)
    assert plan.folders == ()


def test_originals_on_a_local_store_copy_each_projects_originals_and_the_readable_tree(
    disk: SourceEnv,
) -> None:
    store = disk.store_dir
    assert store is not None
    _touch(store / 'projects' / '1' / 'originals' / 'ab' / ('a' * 64))
    _touch(store / 'projects' / '2' / 'originals' / 'cd' / ('b' * 64))
    _touch(store / 'projects' / '2' / 'derived' / 'thumbs' / 't.jpg')
    _touch(store / 'readable' / 'family' / 'a.jpg')
    plan = sources.plan_sources(_target(include_originals=True), disk)
    assert set(plan.folders) == {
        store / 'projects' / '1' / 'originals',
        store / 'projects' / '2' / 'originals',
        store / 'readable',
    }
    assert not any(store / 'projects' / '2' / 'derived' in p.parents for p in plan.folders)
    assert not any('uploaded photos are not copied' in s for s in plan.not_included)


def test_originals_asked_for_but_the_store_folder_is_not_there_is_refused(disk: SourceEnv) -> None:
    gone = _env(disk, store_dir=disk.state_dir / 'no-such-store')
    with pytest.raises(SourcesError):
        sources.plan_sources(_target(include_originals=True), gone)


def test_a_bucket_store_copies_no_originals_and_says_why(disk: SourceEnv) -> None:
    bucket = _env(disk, store_dir=None, bucket=True)
    plan = sources.plan_sources(_target(include_originals=True), bucket)
    assert plan.folders == ()
    assert any('bucket' in s for s in plan.not_included)


def test_promoted_models_are_copied_file_by_file_without_the_built_engines(
    disk: SourceEnv,
) -> None:
    config = _touch(disk.models_dir / 'vehicles' / 'config.pbtxt')
    onnx = _touch(disk.models_dir / 'vehicles' / '1' / 'model.onnx')
    _touch(disk.models_dir / 'vehicles' / '1' / 'model.plan')
    _touch(disk.models_dir / 'other' / 'config.pbtxt')
    plan = sources.plan_sources(_target(), _env(disk, promoted_models=('vehicles',)))
    assert set(plan.files) == {config, onnx}


def test_a_promoted_model_with_no_folder_is_skipped(disk: SourceEnv) -> None:
    plan = sources.plan_sources(_target(), _env(disk, promoted_models=('gone',)))
    assert plan.files == ()


@pytest.mark.parametrize('name', ['../etc', 'a/b', '', '.'])
def test_a_model_name_that_leaves_the_models_folder_is_refused(disk: SourceEnv, name: str) -> None:
    with pytest.raises(SourcesError):
        sources.plan_sources(_target(), _env(disk, promoted_models=(name,)))


def test_models_off_copies_no_model_file_and_says_so(disk: SourceEnv) -> None:
    _touch(disk.models_dir / 'vehicles' / 'config.pbtxt')
    plan = sources.plan_sources(
        _target(include_promoted_models=False), _env(disk, promoted_models=('vehicles',))
    )
    assert plan.files == ()
    assert any('trained models' in s for s in plan.not_included)


def test_install_files_are_the_settings_file_and_the_compose_files_only(disk: SourceEnv) -> None:
    env = _touch(disk.install_dir / '.env')
    managed = _touch(disk.install_dir / 'managed.env')
    compose = _touch(disk.install_dir / 'docker-compose.yml')
    overlay = _touch(disk.install_dir / 'docker-compose.local.yml')
    _touch(disk.install_dir / 'notes.txt')
    plan = sources.plan_sources(_target(include_install_files=True), disk)
    assert set(plan.files) == {env, managed, compose, overlay}


def test_install_files_off_copies_none(disk: SourceEnv) -> None:
    _touch(disk.install_dir / '.env')
    assert sources.plan_sources(_target(), disk).files == ()


def test_a_named_folder_source_is_copied_whole(disk: SourceEnv, tmp_path: Path) -> None:
    photos = tmp_path / 'nas' / 'trip'
    _touch(photos / 'a.jpg')
    wire = str(uuid.uuid4())
    plan = sources.plan_sources(
        _target(include_sources=[wire]), _env(disk, folder_sources={wire: photos})
    )
    assert photos in plan.folders
    assert not any('read in place' in s for s in plan.not_included)


def test_a_named_source_that_is_not_a_folder_this_install_reads_is_refused(
    disk: SourceEnv,
) -> None:
    with pytest.raises(SourcesError):
        sources.plan_sources(_target(include_sources=[str(uuid.uuid4())]), disk)


def test_a_named_folder_that_is_not_mounted_is_refused_never_skipped(
    disk: SourceEnv, tmp_path: Path
) -> None:
    wire = str(uuid.uuid4())
    env = _env(disk, folder_sources={wire: tmp_path / 'not-mounted'})
    with pytest.raises(SourcesError):
        sources.plan_sources(_target(include_sources=[wire]), env)


def test_a_model_folder_with_more_files_than_the_bound_is_refused(
    disk: SourceEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, 'MAX_LISTED_FILES', 2)
    for i in range(3):
        _touch(disk.models_dir / 'big' / f'f{i}.bin')
    with pytest.raises(SourcesError):
        sources.plan_sources(_target(), _env(disk, promoted_models=('big',)))


def test_the_paths_are_absolute_and_in_a_fixed_order(disk: SourceEnv) -> None:
    _touch(disk.state_dir / 'projects' / 'p' / 'f')
    _touch(disk.state_dir / 'training_runs' / 'r' / 'f')
    first = sources.plan_sources(_target(), disk)
    second = sources.plan_sources(_target(), disk)
    assert first == second
    assert all(p.is_absolute() for p in (*first.folders, *first.files))


def test_this_module_starts_no_restic_and_no_child_process() -> None:
    text = Path(sources.__file__).read_text(encoding='utf-8')
    assert 'subprocess' not in text
    assert "'restic'" not in text
