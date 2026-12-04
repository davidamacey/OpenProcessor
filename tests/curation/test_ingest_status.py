"""``GET /curation/ingest/status``: the route hands the run id to the record's summary and serves
its answer; the summary's statements are checked in ``test_ingest_reads.py`` and their plans in
``tests/db/test_ingest_reads_plans.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.db_session import get_db


if TYPE_CHECKING:
    import pytest

_SUMMARY = {
    'total': 42,
    'by_source': [{'key': 'hd1', 'doc_count': 10}],
    'by_day': [
        {'key_as_string': '2026-09-24T00:00:00+00:00', 'key': 1, 'doc_count': 5},
        {'key_as_string': '2026-09-23T00:00:00+00:00', 'key': 0, 'doc_count': 7},
    ],
}


def _client(monkeypatch: pytest.MonkeyPatch, asked: list[Any], *, fail: bool = False) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.routers.curation import router as curation_router

    async def summary(_session: Any, run_id: str | None) -> dict[str, Any]:
        asked.append(run_id)
        if fail:
            raise RuntimeError('database down')
        return _SUMMARY

    monkeypatch.setattr('src.routers.curation.ingest.ingest_summary', summary)
    app = FastAPI()
    mount_curation_routers(app, curation_router)

    async def no_session() -> Any:
        yield None

    app.dependency_overrides[get_db] = no_session
    return TestClient(app)


def test_ingest_status_serves_the_summary_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []
    r = _client(monkeypatch, asked).get('/curation/projects/default/ingest/status')
    assert r.status_code == 200, r.text
    assert r.json() == {**_SUMMARY, 'note': None}
    assert asked == [None]


def test_ingest_status_run_id_scopes_the_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    """BA-4: GET /ingest/status?run_id= counts that upload run's photos."""
    asked: list[Any] = []
    r = _client(monkeypatch, asked).get(
        '/curation/projects/default/ingest/status', params={'run_id': 'run-42'}
    )
    assert r.status_code == 200, r.text
    assert asked == ['run-42']


def test_ingest_status_answers_503_when_the_database_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _client(monkeypatch, [], fail=True).get('/curation/projects/default/ingest/status')
    assert r.status_code == 503


def test_the_status_buckets_are_typed_in_the_contract() -> None:
    """The frontend types come from the generated contract, so a bucket is a model, never a free dict."""
    from src.routers.curation._ingest_config_models import IngestStatusResponse

    schema = IngestStatusResponse.model_json_schema()
    defs = schema['$defs']
    assert schema['properties']['by_source']['items'] == {'$ref': '#/$defs/SourceBucket'}
    assert schema['properties']['by_day']['items'] == {'$ref': '#/$defs/IngestDayBucket'}
    assert set(defs['IngestDayBucket']['required']) == {'key', 'key_as_string', 'doc_count'}
    assert defs['IngestDayBucket']['properties']['key']['type'] == 'integer'


def test_a_status_of_no_photos_says_what_that_means(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.domain.ingest_words import NOTHING_INGESTED

    async def empty(_session: Any, _run_id: str | None) -> dict[str, Any]:
        return {'total': 0, 'by_source': [], 'by_day': []}

    client = _client(monkeypatch, [])
    monkeypatch.setattr('src.routers.curation.ingest.ingest_summary', empty)
    body = client.get('/curation/projects/default/ingest/status').json()
    assert body['note'] == NOTHING_INGESTED
    assert 'not ingested' in body['note']
