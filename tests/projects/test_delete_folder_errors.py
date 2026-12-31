"""A project delete that cannot remove one of the project's folders stops before the rows are
purged: the project stays ``deleting`` and a retry after the cause is gone finishes it. Only a file
that is already gone is not an error."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import structlog

from src.core.exceptions import RequestRejectedError
from src.services.projects import delete as delete_mod, delete_paths, lifecycle_checks
from src.services.projects.mlflow_cleanup import MlflowCleanup


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def finish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """``delete_project_finish`` over two real folders, one of them never made, with the database,
    the store and the model steps replaced. ``done`` lists the steps after the folders."""
    root = tmp_path / 'projects'
    (root / 'alpha' / 'exports').mkdir(parents=True)
    (root / 'alpha' / 'exports' / 'data.yaml').write_text('names: []\n')
    done: list[str] = []
    record = SimpleNamespace(
        slug='alpha',
        id=1,
        revision=3,
        status='deleting',
        resources=SimpleNamespace(mlflow_experiment='x'),
    )

    async def get_row(_slug: str) -> Any:
        return record

    async def run_repo(what: str, *_args: Any, **_kw: Any) -> Any:
        if what != 'claim a project delete':
            done.append(what)
        return record

    class _Registry:
        async def ensure_fresh(self) -> None:
            return None

    async def nothing(*_args: Any, **_kw: Any) -> list[Any]:
        return []

    async def experiment(_name: str) -> MlflowCleanup:
        done.append('mlflow')
        return MlflowCleanup('done', '')

    async def purge(*_args: Any, **_kw: Any) -> dict[str, int]:
        done.append('rows')
        return {}

    async def erased(_totals: Any) -> None:
        return None

    monkeypatch.setattr(
        delete_paths,
        '_project_scoped_dirs',
        lambda _record: [
            (root / 'alpha' / 'exports', root, 'alpha'),
            (root / 'alpha' / 'never_made', root, 'alpha'),
        ],
    )
    monkeypatch.setattr(lifecycle_checks, 'running_jobs', nothing)
    monkeypatch.setattr(delete_mod, 'get_row', get_row)
    monkeypatch.setattr(delete_mod, 'record_from_row', lambda row: row)
    monkeypatch.setattr(delete_mod, 'run_repo', run_repo)
    monkeypatch.setattr(delete_mod, 'get_project_registry', lambda: _Registry())
    monkeypatch.setattr(delete_mod, '_unload_owned_models', nothing)
    monkeypatch.setattr(delete_mod, '_forget_in_store', nothing)
    monkeypatch.setattr(delete_mod, 'delete_experiment', experiment)
    monkeypatch.setattr(delete_mod, 'purge_project_rows', purge)
    monkeypatch.setattr(delete_mod, 'record_project_erased', erased)
    monkeypatch.setattr(delete_mod, 'replace', lambda row, **_kw: row)

    def run() -> Any:
        return asyncio.run(delete_mod.delete_project_finish(slug='alpha', force=True))

    return SimpleNamespace(run=run, done=done, folder=root / 'alpha' / 'exports')


def test_a_folder_that_cannot_be_removed_stops_the_delete_before_the_rows(
    finish: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(path: Any, *_args: Any, **_kwargs: Any) -> None:
        raise PermissionError(13, 'Permission denied', str(path))

    with monkeypatch.context() as broken:
        broken.setattr(os, 'unlink', refused)
        with (
            structlog.testing.capture_logs() as logs,
            pytest.raises(RequestRejectedError) as raised,
        ):
            finish.run()
    detail = raised.value.detail
    assert (raised.value.status_code, detail['error']) == (409, 'project_busy')
    assert 'Permission denied' in detail['message']
    assert 'retry' in detail['message']
    assert finish.done == []
    assert any(str(finish.folder) in str(entry.values()) for entry in logs)

    finish.run()  # the cause is gone
    assert not finish.folder.exists()
    assert finish.done == ['mlflow', 'rows', 'finish a project delete']


def test_a_file_that_vanishes_while_the_folder_is_removed_is_not_an_error(
    finish: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    unlink = os.unlink

    def someone_else_was_first(path: Any, *args: Any, **kwargs: Any) -> None:
        unlink(path, *args, **kwargs)
        raise FileNotFoundError(2, 'No such file or directory', str(path))

    monkeypatch.setattr(os, 'unlink', someone_else_was_first)
    finish.run()
    assert not finish.folder.exists()
    assert finish.done == ['mlflow', 'rows', 'finish a project delete']


def test_a_delete_removes_an_export_as_the_front_leaves_it(finish: Any) -> None:
    """The front's erasure removes files only: the export's folders and the `current` link stay.
    The worker that finishes the delete removes them, so it must be able to write the store
    (``tests/compose/test_store_write_policy.py``)."""
    (finish.folder / 'yolo_1' / 'labels' / 'train').mkdir(parents=True)
    (finish.folder / 'current').symlink_to('yolo_1')
    (finish.folder / 'data.yaml').unlink()
    finish.run()
    assert not finish.folder.exists()
    assert finish.done == ['mlflow', 'rows', 'finish a project delete']
