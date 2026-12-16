"""``/ingest/directory*``: a thin adapter over the core library's bulk-ingest run. What it refuses
and how a finished run is answered."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from src.core.exceptions import RequestRejectedError
from src.routers.ingest import directory
from src.schemas.ingest import REMOVED_SWITCHES, DirectoryIngestRequest


def _refuse(**changes: Any) -> RequestRejectedError:
    args: dict[str, Any] = {
        'recursive': True,
        'max_images': None,
        'skip_duplicates': True,
    }
    args.update(changes)
    with pytest.raises(RequestRejectedError) as refused:
        directory.refuse_unsupported(**args)
    return refused.value


def test_the_defaults_are_what_a_directory_run_does() -> (
    None
):  # smoke: the defaults are what a directory run does
    directory.refuse_unsupported(
        recursive=True,
        max_images=None,
        skip_duplicates=True,
    )


@pytest.mark.parametrize(
    ('changes', 'parameter'),
    [
        ({'recursive': False}, 'recursive'),
        ({'max_images': 5}, 'max_images'),
        ({'skip_duplicates': False}, 'skip_duplicates'),
    ],
)
def test_a_value_the_run_does_not_honour_is_refused_not_ignored(
    changes: dict[str, Any], parameter: str
) -> None:
    refused = _refuse(**changes)
    assert refused.status_code == 422
    assert refused.detail['code'] == 'core_directory_parameter_unsupported'
    assert refused.detail['parameter'] == parameter


@pytest.mark.parametrize(('name', 'replacement'), sorted(REMOVED_SWITCHES.items()))
def test_a_removed_switch_in_the_query_is_refused_naming_its_replacement(
    name: str, replacement: str
) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        directory.refuse_removed_switches(['directory', name])
    assert refused.value.status_code == 422
    assert refused.value.detail['code'] == 'core_switch_removed'
    assert refused.value.detail['parameter'] == name
    assert refused.value.detail['replacement'] == replacement


def test_the_query_parameters_that_remain_are_not_removed_switches() -> None:
    kept = ['directory', 'batch_size', 'recursive', 'skip_duplicates', 'max_images']
    assert directory.removed_switch_of(kept) is None
    assert directory.removed_switch_of([*kept, 'defer_heavy_ops']) == 'defer_heavy_ops'


@pytest.mark.parametrize('name', sorted(REMOVED_SWITCHES))
def test_a_removed_switch_in_the_body_is_refused_naming_its_replacement(name: str) -> None:
    with pytest.raises(ValidationError, match=REMOVED_SWITCHES[name].split(' ')[0]):
        DirectoryIngestRequest.model_validate({name: False})


def test_the_body_takes_the_same_stages_object_as_the_curation_routes() -> None:
    body = DirectoryIngestRequest.model_validate(
        {'stages': {'ocr': False, 'near_duplicates': False}}
    )
    assert body.stages is not None
    assert body.stages.skipped() == {'ocr': False, 'near_duplicates': False}
    assert DirectoryIngestRequest().stages is None


def test_a_body_field_outside_stages_is_refused() -> None:
    with pytest.raises(ValidationError):
        DirectoryIngestRequest.model_validate({'stage': {'ocr': False}})


def _view(status: str, counters: dict[str, Any], error: str | None = None) -> Any:
    return SimpleNamespace(status=status, progress={'counters': counters}, error_message=error)


@pytest.mark.parametrize(
    ('status', 'wire'),
    [
        ('completed', 'success'),
        ('completed_with_errors', 'partial'),
        ('failed', 'error'),
        ('cancelled', 'partial'),
    ],
)
def test_a_finished_run_answers_its_counters(status: str, wire: str) -> None:
    view = _view(status, {'discovered': 9, 'ingested': 6, 'duplicates': 2, 'failed': 1})
    result = directory._result(view, '/data/photos')
    assert result is not None
    assert (result.status, result.directory) == (wire, '/data/photos')
    assert (result.total_files, result.total, result.processed) == (9, 9, 6)
    assert (result.duplicates, result.errors_count) == (2, 1)


def test_a_finished_run_reports_what_it_indexed_and_its_near_duplicates() -> None:
    counters = {
        'discovered': 4,
        'ingested': 4,
        'indexed_global': 4,
        'indexed_vehicles': 3,
        'indexed_people': 2,
        'indexed_faces': 5,
        'indexed_ocr': 1,
        'near_duplicates': 2,
    }
    result = directory._result(_view('completed', counters), '/d')
    assert result is not None
    assert result.indexed.model_dump() == {
        'global_': 4,
        'vehicles': 3,
        'people': 2,
        'faces': 5,
        'ocr': 1,
    }
    assert result.near_duplicates == 2


@pytest.mark.parametrize('status', ['queued', 'running', 'cancelling', 'interrupted'])
def test_a_live_run_has_no_result_yet(status: str) -> None:
    assert directory._result(_view(status, {}), '/d') is None


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    from fastapi.testclient import TestClient

    from src.core.db_session import get_db
    from src.main import app
    from src.routers.core_binding import bind_core
    from src.routers.curation._common import _registry_dep

    async def no_session() -> Any:
        yield 'session'

    monkeypatch.setitem(app.dependency_overrides, _registry_dep, lambda: None)
    monkeypatch.setitem(app.dependency_overrides, bind_core, lambda: None)
    monkeypatch.setitem(app.dependency_overrides, get_db, no_session)
    return TestClient(app, raise_server_exceptions=False)


def test_the_route_refuses_a_removed_query_switch_before_it_starts_a_run(client: Any) -> None:
    answer = client.post('/ingest/directory', params={'directory': '/x', 'enable_ocr': 'false'})
    assert answer.status_code == 422
    assert answer.json()['detail']['code'] == 'core_switch_removed'
    assert answer.json()['detail']['replacement'] == 'stages.ocr'


def test_the_route_refuses_a_removed_body_switch_and_an_unknown_stage(client: Any) -> None:
    removed = client.post(
        '/ingest/directory', params={'directory': '/x'}, json={'defer_heavy_ops': True}
    )
    assert removed.status_code == 422
    assert 'stages.near_duplicates' in removed.json()['detail'][0]['msg']
    unknown = client.post(
        '/ingest/directory', params={'directory': '/x'}, json={'stages': {'ocrr': False}}
    )
    assert unknown.status_code == 422
    assert unknown.json()['detail'][0]['loc'] == ['body', 'stages', 'ocrr']
