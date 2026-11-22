"""The library kind of a project: ``require_library`` and the record read from its row."""

from __future__ import annotations

import datetime as dt
import uuid

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.projects import ProjectRow
from src.services.library.scope import require_library
from src.services.projects.records import record_from_row


def test_a_workspace_is_refused_with_409_project_not_library(bound_workspace) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        require_library()
    assert caught.value.status_code == 409
    body = caught.value.detail
    assert body['error'] == 'project_not_library'
    assert body['project'] == 'cats'


def test_a_library_passes(bound_library) -> None:
    require_library()


def test_the_default_project_every_offline_test_binds_is_a_workspace() -> None:
    with pytest.raises(RequestRejectedError) as caught:
        require_library()
    assert caught.value.detail['error'] == 'project_not_library'


def _row(kind: str, reserved: bool) -> ProjectRow:
    now = dt.datetime(2026, 11, 22, tzinfo=dt.UTC)
    return ProjectRow(
        id=uuid.uuid4(),
        lock_key=7,
        slug='memories',
        display_name='Memories',
        description='',
        status='active',
        pre_delete_status=None,
        revision=1,
        config_epoch=1,
        paused_at=None,
        paused_by=None,
        origin=None,
        storage_prefix='projects/memories',
        model_prefix='memories',
        mlflow_experiment='memories',
        created_at=now,
        updated_at=now,
        created_by='test',
        created_by_user_id=None,
        kind=kind,
        reserved=reserved,
    )


@pytest.mark.parametrize(
    ('kind', 'reserved'), [('library', False), ('workspace', False), ('library', True)]
)
def test_the_record_carries_the_kind_and_reserved_of_its_row(kind: str, reserved: bool) -> None:
    record = record_from_row(_row(kind, reserved))
    assert (record.kind, record.reserved) == (kind, reserved)
