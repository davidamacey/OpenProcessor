"""``GET /training_cohorts`` serves the training-cohort catalog.

Each cohort says what it is (``label``, ``description``), which backend
cut-offs define it (``cutoffs``) and how to fetch its rows (``endpoint`` +
``params``, ``row_kind``), so the frontend keeps no cohort definitions,
descriptions or thresholds of its own. Region cohorts are the
``/regions/training_candidates`` modes and only appear when a region
profile is configured; their descriptions are the same strings that
endpoint returns as ``selection_reason``.
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.domain.list_totals import Total
from src.services.curation.training_cohorts import (
    CORE_COHORTS,
    LOW_CONFIDENCE_MAX,
    REGION_LOW_SCORE_MAX,
    TRAINING_CANDIDATE_MODES,
    cohort_catalog,
)


@pytest.fixture
def client() -> Any:
    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)

    async def no_session() -> Any:
        yield object()

    app.dependency_overrides[get_db] = no_session
    with TestClient(app) as c:
        yield c


def _by_id(client: TestClient, **params: Any) -> dict[str, dict[str, Any]]:
    r = client.get('/curation/projects/default/training_cohorts', params=params)
    assert r.status_code == 200, r.text
    cohorts = r.json()['cohorts']
    for c in cohorts:
        assert set(c) == {
            'id',
            'label',
            'description',
            'cutoffs',
            'endpoint',
            'params',
            'row_kind',
            'count',
            'count_capped',
            'count_unknown',
        }
    return {c['id']: c for c in cohorts}


@pytest.fixture
def counts(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    async def totals(_session: Any, _project: Any, queries: list[Any], _profile: Any) -> list[Any]:
        return [Total.exact(7) for _ in queries]

    scripted = AsyncMock(side_effect=totals)
    monkeypatch.setattr('src.routers.curation.cohorts.cohort_totals', scripted)
    monkeypatch.setattr(
        'src.routers.curation.cohorts.current_project_id', lambda: uuid.UUID(int=77)
    )
    return scripted


def test_each_cohort_serves_its_count_for_the_class(client: TestClient, counts: AsyncMock) -> None:
    cohorts = _by_id(client, class_id=4)
    assert {c['count'] for c in cohorts.values()} == {7}
    (call,) = counts.await_args_list
    assert len(call.args[2]) == len(cohorts)
    assert {q.item_filter.class_id for q in call.args[2]} == {4}


def test_a_cohort_count_past_its_budget_is_served_unknown_never_as_zero(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    served = [Total.exact(7), Total.not_counted(), Total.of_count(10_001, 10_000)]

    async def totals(_session: Any, _project: Any, queries: list[Any], _profile: Any) -> list[Any]:
        return [served[i % len(served)] for i, _ in enumerate(queries)]

    monkeypatch.setattr('src.routers.curation.cohorts.cohort_totals', totals)
    monkeypatch.setattr(
        'src.routers.curation.cohorts.current_project_id', lambda: uuid.UUID(int=77)
    )

    cohorts = list(_by_id(client, class_id=4).values())

    assert [(c['count'], c['count_capped'], c['count_unknown']) for c in cohorts[:3]] == [
        (7, False, False),
        (None, False, True),
        (10_000, True, False),
    ]


def test_no_class_means_nocounts(client: TestClient, counts: AsyncMock) -> None:
    assert {c['count'] for c in _by_id(client).values()} == {None}
    counts.assert_not_awaited()


def test_a_crop_cohort_is_counted_by_the_listing_filter_of_its_params(
    client: TestClient, counts: AsyncMock
) -> None:
    _by_id(client, class_id=4)

    (call,) = counts.await_args_list
    by_id = dict(zip((c['id'] for c in cohort_catalog(4)), call.args[2], strict=True))
    assert by_id['validated'].item_filter.label_validated is True
    assert by_id['needs_labeling'].item_filter.label_validated is False
    assert by_id['low_confidence'].item_filter.classifier_conf_lt == LOW_CONFIDENCE_MAX
    assert by_id['model_disagreements'].item_filter.review_tab == 'model_disagreements'
    assert all(q.mode is None for cid, q in by_id.items() if cid in CORE_COHORTS)


def test_a_region_cohort_is_counted_by_its_mode(
    client: TestClient, counts: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('src.services.curation.training_cohorts.get_active_region_profile', object)

    _by_id(client, class_id=4)

    (call,) = counts.await_args_list
    modes = {q.mode for q in call.args[2]} - {None}
    assert modes == set(TRAINING_CANDIDATE_MODES)


@pytest.mark.usefixtures('counts')
def test_core_cohorts_carry_backend_cutoffs(client: TestClient) -> None:
    cohorts = _by_id(client, class_id=4)
    assert {'validated', 'needs_labeling', 'low_confidence', 'model_disagreements'} <= set(cohorts)
    low = cohorts['low_confidence']
    assert low['cutoffs'] == {'classifier_conf_lt': LOW_CONFIDENCE_MAX}
    assert low['endpoint'] == '/crops'
    assert low['params'] == {'class_id': 4, 'classifier_conf_lt': LOW_CONFIDENCE_MAX}
    assert cohorts['validated']['params'] == {'class_id': 4, 'label_validated': True}
    assert cohorts['model_disagreements']['endpoint'] == '/crops'
    assert cohorts['model_disagreements']['params'] == {
        'class_id': 4,
        'review_tab': 'model_disagreements',
    }


def test_low_confidence_cutoff_is_the_review_band() -> None:
    from src.services.curation import review_queries

    must, _mn, _r = review_queries.build_tab_query(
        'primary_low_conf',
        vector_field='pe_embedding',
        include_test=False,
        text=None,
        max_rank=None,
    )
    assert f"'lt': {LOW_CONFIDENCE_MAX}" in str(must)


@pytest.mark.usefixtures('counts')
def test_region_cohorts_only_with_a_region_profile(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        'src.services.curation.training_cohorts.get_active_region_profile', lambda: None
    )
    assert not set(_by_id(client)) & set(TRAINING_CANDIDATE_MODES)

    monkeypatch.setattr('src.services.curation.training_cohorts.get_active_region_profile', object)
    cohorts = _by_id(client)
    for mode in TRAINING_CANDIDATE_MODES:
        assert cohorts[mode]['endpoint'] == '/regions/training_candidates'
        assert cohorts[mode]['params'] == {'mode': mode}
        assert cohorts[mode]['row_kind'] == 'region'
    assert cohorts['low_conf_correct']['cutoffs'] == {'region_score_lt': REGION_LOW_SCORE_MAX}
