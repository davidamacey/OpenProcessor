"""The bound project's integer key (``projects.lock_key``): what Rust names a project by."""

from __future__ import annotations

import datetime as dt
import uuid

import pytest

from src.config.curation_accessors import base_curation_config
from src.config.project_context import (
    ProjectHasNoKeyError,
    ProjectNotBound,
    bind_project,
    current_project_key,
)
from src.config.projects import new_project_record
from src.db.repos.projects import ProjectRow
from src.services.projects.records import record_from_row


def _row(lock_key: int) -> ProjectRow:
    now = dt.datetime(2026, 11, 17, tzinfo=dt.UTC)
    return ProjectRow(
        id=uuid.uuid4(),
        lock_key=lock_key,
        slug='cats',
        display_name='Cats',
        description='',
        status='active',
        pre_delete_status=None,
        revision=1,
        config_epoch=1,
        paused_at=None,
        paused_by=None,
        origin=None,
        storage_prefix='projects/cats',
        model_prefix='cats',
        mlflow_experiment='cats',
        created_at=now,
        updated_at=now,
        created_by='test',
        created_by_user_id=None,
        kind='workspace',
        reserved=False,
    )


def test_record_from_row_carries_the_lock_key() -> None:
    assert record_from_row(_row(12)).lock_key == 12


def test_current_project_key_is_the_bound_records_key() -> None:
    with bind_project(record_from_row(_row(12))):
        assert current_project_key() == 12


@pytest.mark.unbound
def test_current_project_key_needs_a_bound_project() -> None:
    with pytest.raises(ProjectNotBound):
        current_project_key()


def test_a_record_without_a_key_fails_closed() -> None:
    record = new_project_record('cats', base_curation_config())
    assert record.lock_key is None
    with bind_project(record), pytest.raises(ProjectHasNoKeyError, match='cats'):
        current_project_key()
