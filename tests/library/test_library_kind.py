"""The library kind of a project: ``require_library`` and the record read from its row."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.config.projects import ProjectKind
from src.core.exceptions import RequestRejectedError
from src.db.repos.projects import NewProject, ProjectRow
from src.routers.curation._project_views import summarize
from src.schemas.curation.projects import CreateProjectRequest, PatchProjectRequest, ProjectCounts
from src.services.jobs.service import _same_params
from src.services.library.scope import require_library
from src.services.projects import lifecycle
from src.services.projects.records import record_from_row
from tests._fake_args import fake_session


def test_a_workspace_is_refused_with_409_project_not_library(bound_workspace) -> None:
    with pytest.raises(RequestRejectedError) as caught:
        require_library()
    assert caught.value.status_code == 409
    body = caught.value.detail
    assert body['error'] == 'project_not_library'
    assert body['project'] == 'cats'


def test_a_library_passes(bound_library) -> None:  # smoke: a library passes
    require_library()


def test_the_default_project_every_offline_test_binds_is_a_workspace() -> None:
    with pytest.raises(RequestRejectedError) as caught:
        require_library()
    assert caught.value.detail['error'] == 'project_not_library'


def _row(kind: ProjectKind, reserved: bool) -> ProjectRow:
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
        kind=kind,
        reserved=reserved,
    )


@pytest.mark.parametrize(
    ('kind', 'reserved'), [('library', False), ('workspace', False), ('library', True)]
)
def test_the_record_carries_the_kind_and_reserved_of_its_row(
    kind: ProjectKind, reserved: bool
) -> None:
    record = record_from_row(_row(kind, reserved))
    assert (record.kind, record.reserved) == (kind, reserved)


class _Recorder:
    """A ``start_job`` stand-in: records the job's params and runs the row write it was given."""

    def __init__(self) -> None:
        self.params: dict[str, object] = {}
        self.new: list[NewProject] = []

    async def start_job(self, _session, _kind, _project, *, params, with_rows, **_rest):
        self.params = params
        await with_rows(None, None)
        return SimpleNamespace(created=True, job=SimpleNamespace(id=uuid.uuid4()))

    async def create_with_default_spaces(self, _session, new: NewProject) -> SimpleNamespace:
        self.new.append(new)
        return SimpleNamespace(slug=new.slug)


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    rec = _Recorder()
    monkeypatch.setattr(lifecycle, 'start_job', rec.start_job)
    monkeypatch.setattr(lifecycle, 'create_with_default_spaces', rec.create_with_default_spaces)
    return rec


def _create(**extra: Any):
    return asyncio.run(
        lifecycle.start_project_create(
            fake_session(), slug='memories', display_name='Memories', **extra
        )
    )


def test_kind_library_reaches_the_job_params_and_the_new_project(recorder: _Recorder) -> None:
    _create(kind='library')
    assert recorder.params['kind'] == 'library'
    assert [n.kind for n in recorder.new] == ['library']


def test_no_kind_means_workspace(recorder: _Recorder) -> None:
    body = CreateProjectRequest(slug='memories', display_name='Memories')
    assert body.kind == 'workspace'
    _create(kind=body.kind)
    assert recorder.params['kind'] == 'workspace'
    assert [n.kind for n in recorder.new] == ['workspace']


def test_a_repeat_with_another_kind_is_not_the_same_request(recorder: _Recorder) -> None:
    _create(kind='workspace')
    first = dict(recorder.params)
    _create(kind='library')
    assert not _same_params(first, recorder.params)
    _create(kind='library')
    assert _same_params(recorder.params, recorder.params)


def test_the_create_request_refuses_an_unknown_kind() -> None:
    with pytest.raises(ValidationError):
        CreateProjectRequest(slug='memories', display_name='Memories', kind='folder')


def test_a_patch_that_names_the_kind_is_a_422_and_never_ignored() -> None:
    with pytest.raises(ValidationError, match='kind'):
        PatchProjectRequest.model_validate({'kind': 'library', 'expected_revision': 1})
    assert PatchProjectRequest.model_validate({'expected_revision': 1}).expected_revision == 1


def test_the_summary_serves_the_kind_of_its_record(library_record, workspace_record) -> None:
    counts = ProjectCounts(images=0, items=0, validated=0)
    assert summarize(library_record, counts, None).kind == 'library'
    assert summarize(workspace_record, counts, None).kind == 'workspace'


def test_the_summary_of_the_reserved_library_offers_no_lifecycle_action(library_record) -> None:
    counts = ProjectCounts(images=0, items=0, validated=0)
    core = summarize(replace(library_record, slug='core', reserved=True), counts, None)
    assert (core.deletable, core.archivable, core.unarchivable) == (False, False, False)
    assert (core.writable, core.selectable) == (True, True)
    other = summarize(library_record, counts, None)
    assert (other.deletable, other.archivable) == (True, True)
