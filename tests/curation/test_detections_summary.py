"""``GET /detections/summary``: labels x embedding state, scoped by the shared filter."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch
from src.config import get_curation_config
from src.db.queries.item_filter import FilterScope
from src.db.repos.vector_state_counts import LabelStateCounts, StateCounts
from src.domain.item_filter import ItemFilter
from src.routers.curation import _common
from src.services.curation import detections_summary as summary, index_bootstrap
from src.services.curation.detections_summary import suggested_embed_request


P = f'{_common.config.api_prefix}/projects/default'


def _doc(
    crop_id: str, name: str | None, state: str | None, *, vector: bool = False
) -> dict[str, Any]:
    doc: dict[str, Any] = {'crop_id': crop_id, 'confidence': 0.6}
    if name:
        doc['proposal_name'] = name
    if state:
        doc['embedding_state'] = state
    if vector:
        doc['pe_embedding'] = [1.0]
    return doc


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Any:
    docs = [
        _doc('a', 'person', 'embedded', vector=True),
        _doc('b', 'person', 'not_selected'),
        _doc('c', 'person', 'not_selected'),
        _doc('d', 'car', 'embedded', vector=True),
        _doc('e', 'car', 'failed'),
        _doc('f', 'dog', None),
        _doc('g', None, 'deferred'),
    ]
    fake = QueryFakeOpenSearch({get_curation_config().items_index: {d['crop_id']: d for d in docs}})
    monkeypatch.setattr(index_bootstrap, '_INDEXES_BOOTSTRAPPED', {'default'})
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake

    async def no_database() -> Any:  # a dry run enqueues no job, so it opens no session
        yield None

    app.dependency_overrides[get_db] = no_database
    with TestClient(app) as c:
        yield c


class _Space:
    vector_table = 'vec_x'
    id = uuid.UUID(int=5)


@contextlib.asynccontextmanager
async def _tx(_session: Any, _project: Any) -> Any:
    yield


def _script(
    monkeypatch: pytest.MonkeyPatch, *, space: Any, rows: list[Any], overall: Any
) -> list[dict[str, Any]]:
    """Replace the reads the summary stands on; the returned list records the label statement's calls."""
    calls: list[dict[str, Any]] = []

    async def primary(*_a: Any, **_k: Any) -> Any:
        return space

    async def scope(*_a: Any, **_k: Any) -> Any:
        return FilterScope()

    async def by_label(*_a: Any, **kw: Any) -> list[Any]:
        calls.append(kw)
        return rows

    async def by_state(*_a: Any, **_k: Any) -> Any:
        return overall

    monkeypatch.setattr(summary, 'project_tx', _tx)
    monkeypatch.setattr(summary, 'get_primary_space', primary)
    monkeypatch.setattr(summary, 'resolve_scope', scope)
    monkeypatch.setattr(summary, 'count_by_label_and_state', by_label)
    monkeypatch.setattr(summary, 'count_by_state', by_state)
    return calls


def _run(flt: ItemFilter | None = None) -> summary.DetectionsSummary:
    return asyncio.run(summary.detections_summary(None, uuid.UUID(int=1), flt or ItemFilter()))  # type: ignore[arg-type]


def test_each_label_carries_its_breakdown_and_the_total_is_the_sum_of_the_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        LabelStateCounts('person', StateCounts(1, 2, 0, 0)),
        LabelStateCounts('car', StateCounts(1, 0, 0, 1)),
        LabelStateCounts('', StateCounts(0, 0, 1, 0)),
    ]
    calls = _script(monkeypatch, space=_Space(), rows=rows, overall=StateCounts(2, 2, 1, 1))
    got = _run()
    assert got.total == 6
    assert [(x.name, x.count) for x in got.by_label] == [
        ('person', 3),
        ('car', 2),
        (summary.NO_LABEL, 1),
    ]
    assert got.by_label[0].embedding.by_state.not_selected == 2
    assert got.embedding.not_embedded == 4
    assert got.labels_truncated is False
    assert got.suggested_reprocess is not None
    assert calls[0]['limit'] == summary.MAX_LABELS + 1


def test_more_labels_than_the_cap_are_flagged_and_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        LabelStateCounts(f'l{i}', StateCounts(1, 0, 0, 0)) for i in range(summary.MAX_LABELS + 1)
    ]
    _script(
        monkeypatch, space=_Space(), rows=rows, overall=StateCounts(summary.MAX_LABELS + 1, 0, 0, 0)
    )
    got = _run()
    assert got.labels_truncated is True
    assert len(got.by_label) == summary.MAX_LABELS
    assert got.suggested_reprocess is None


def test_a_project_without_an_item_space_is_an_error_never_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _script(monkeypatch, space=None, rows=[], overall=StateCounts(0, 0, 0, 0))
    with pytest.raises(summary.NoPrimarySpaceError):
        _run()


def test_the_route_serves_the_summary_and_a_missing_space_is_a_409(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        'src.routers.curation.detections.current_project_id', lambda: uuid.UUID(int=1)
    )
    _script(
        monkeypatch,
        space=_Space(),
        rows=[LabelStateCounts('person', StateCounts(1, 0, 0, 0))],
        overall=StateCounts(1, 0, 0, 0),
    )
    ok = client.get(f'{P}/detections/summary')
    assert ok.status_code == 200, ok.text
    assert ok.json()['by_label'][0]['name'] == 'person'
    _script(monkeypatch, space=None, rows=[], overall=StateCounts(0, 0, 0, 0))
    assert client.get(f'{P}/detections/summary').status_code == 409


def test_the_suggested_reprocess_is_postable_and_selects_the_missing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.routers.curation import reprocess as route
    from src.services.curation.reprocess_models import ReprocessResponse

    seen: list[Any] = []

    async def apply(request: Any, **_kw: Any) -> ReprocessResponse:
        seen.append(request)
        return ReprocessResponse(dry_run=request.dry_run, scopes=[])

    monkeypatch.setattr(route, 'apply_reprocess', apply)
    suggestion = suggested_embed_request(ItemFilter(class_names=['person']))
    assert suggestion is not None
    wire = suggestion.model_dump(mode='json')
    assert wire['scopes'] == ['embed']
    assert wire['embed']['only_missing'] is True
    assert wire['dry_run'] is True
    flt = wire['targets']['filter']
    assert flt['class_names'] == ['person']
    assert flt['embedding_state'] == ['not_selected', 'deferred', 'failed']
    posted = client.post(f'{P}/reprocess', json=wire)
    assert posted.status_code == 200, posted.text
    assert posted.json()['dry_run'] is True
    assert seen[0].model_dump(mode='json') == wire
