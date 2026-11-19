"""A training run's files are keys in the store's ``training`` kind; an older run keeps its key."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.clients.storage.base import ReadOnlyRootError
from src.clients.storage.roots import RootedStore
from src.domain.training_keys import (
    REGISTRY_SNAPSHOT_NAME,
    RUN_LOG_NAME,
    run_object_key,
    run_prefix,
)


if TYPE_CHECKING:
    from pathlib import Path

JOB = '3f2b8e6a-0000-4000-8000-000000000001'


@pytest.fixture
def rooted(tmp_path: Path) -> RootedStore:
    return RootedStore({'store': tmp_path / 'store', 'projects': tmp_path / 'projects'})


def test_the_run_prefix_is_a_store_training_key() -> None:
    assert run_prefix(12, JOB) == f'store/projects/12/derived/training/{JOB}'


def test_a_run_writes_its_log_metrics_and_snapshot_under_the_prefix(rooted: RootedStore) -> None:
    prefix = run_prefix(12, JOB)
    for name in (RUN_LOG_NAME, 'results.csv', REGISTRY_SNAPSHOT_NAME):
        rooted.write_atomic(run_object_key(prefix, name), b'x')
    assert rooted.local_path_for(run_object_key(prefix, 'results.csv')).read_bytes() == b'x'
    assert rooted.delete_prefix(prefix) == 3


def test_a_write_outside_the_training_kind_is_refused(rooted: RootedStore) -> None:
    with pytest.raises(ReadOnlyRootError):
        rooted.write_atomic(f'store/projects/12/derived/crops/{JOB}/run.log', b'x')


def test_an_older_run_prefix_on_the_projects_root_is_still_read_and_deleted(
    rooted: RootedStore,
) -> None:
    old = f'projects/cats/training/{JOB}'
    rooted.write_atomic(run_object_key(old, 'results.csv'), b'old')
    assert rooted.open_read(run_object_key(old, 'results.csv')).read() == b'old'
    assert rooted.delete_prefix(old) == 1
