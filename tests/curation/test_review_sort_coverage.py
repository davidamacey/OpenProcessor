"""Review sorts whose backing field no item carries.

A queue's default (or the deployment-pinned) sort on a field with 0%
coverage orders nothing: every item is "missing" and the queue falls back
to crop_id order silently. The review queue must instead fall back to the
queue's next sensible sort and say so (``sort_fallback_reason``), and
``PUT /settings`` must refuse to pin such a sort as the deployment default.
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import AsyncMock

import pytest
from config_store.memory_settings import install as install_settings, revision_aware
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests._fake_args import fake_session
from tests.curation.field_coverage_fakes import Probe, install


PROJECT = uuid.uuid4()


@pytest.fixture(autouse=True)
def _scores_flags_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_SCORES_ENABLED', raising=False)
    monkeypatch.delenv('OP_SCORES_SHADOW', raising=False)


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> Probe:
    """The record's answer per field; every field not listed is "not counted" (``None``)."""
    return install(monkeypatch)


def _absent(*fields: str) -> dict[str, bool]:
    return dict.fromkeys(fields, False)


async def _build(sort: str | None, tab: str) -> tuple[str, str, str | None]:
    from src.services.curation import review_sorts

    return await review_sorts.build_sort(sort, tab=tab, session=fake_session(), project_id=PROJECT)


@pytest.mark.asyncio
async def test_zero_coverage_tab_default_falls_back_with_reason(probe: Probe) -> None:
    from src.services.curation import review_sorts

    probe.present = _absent('probe_pred_entropy')
    order, applied, reason = await _build(None, 'disagreements')
    assert applied == 'detector_disagreement_default'
    assert order == review_sorts.get_review_sorts()['detector_disagreement_default'].order
    assert reason is not None
    assert 'Model disagreement (most confident first)' in reason


@pytest.mark.asyncio
async def test_the_sort_the_queue_applied_is_one_of_the_options_it_serves(probe: Probe) -> None:
    """An empty disagreements queue with no probe run is read in its fallback order; the Sort select
    shows the applied id, so that id must be among the options or the select reads blank."""
    from src.services.curation import review_sorts

    probe.present = _absent('probe_pred_entropy')
    _order, applied, _reason = await _build(None, 'disagreements')
    assert applied == 'detector_disagreement_default'
    session: Any = None  # the field coverage is the fake's
    plain = await review_sorts.sort_options('disagreements', session, PROJECT)
    assert applied not in {o['id'] for o in plain}
    served = await review_sorts.sort_options('disagreements', session, PROJECT, applied=applied)
    assert applied in {o['id'] for o in served}
    assert [o['id'] for o in served if o['id'] != applied] == [o['id'] for o in plain]


@pytest.mark.asyncio
async def test_fallback_chain_ends_at_recent(probe: Probe) -> None:
    probe.present = _absent(
        'detector_confidence', 'confidence', 'probe_pred_entropy', 'vlm_confidence'
    )
    for tab in ('to_label', 'check_machine', 'disagreements'):
        _order, applied, reason = await _build(None, tab)
        assert applied == 'recent', tab
        assert reason, tab


@pytest.mark.asyncio
async def test_the_regions_queue_keeps_its_score_sort_the_record_does_not_count(
    probe: Probe,
) -> None:
    """No index serves "has a region score", so the field is "not counted" and the sort is offered."""
    probe.present = {}
    assert (await _build(None, 'regions'))[1] == 'region_score'


@pytest.mark.asyncio
async def test_covered_default_is_kept(probe: Probe) -> None:
    probe.present = {'probe_pred_entropy': True}
    _order, applied, reason = await _build(None, 'disagreements')
    assert applied == 'disagreement_entropy_asc'
    assert reason is None


@pytest.mark.asyncio
async def test_unknown_coverage_never_triggers_a_fallback(probe: Probe) -> None:
    """A field the record does not count is 'not counted', not 'zero'."""
    probe.present = {}
    _order, applied, reason = await _build(None, 'disagreements')
    assert applied == 'disagreement_entropy_asc'
    assert reason is None


@pytest.mark.asyncio
async def test_zero_coverage_pinned_default_falls_back(
    monkeypatch: pytest.MonkeyPatch, probe: Probe
) -> None:
    probe.present = _absent('probe_pred_entropy')
    monkeypatch.setattr(
        'src.services.curation.strategy_registry.resolve_effective_default',
        AsyncMock(return_value='uncertainty_entropy'),
    )
    _order, applied, reason = await _build(None, 'new_class_proposals')
    assert applied == 'recent'
    assert reason is not None
    assert 'Uncertainty (probe entropy)' in reason


@pytest.mark.asyncio
async def test_explicit_sort_is_honored_even_at_zero_coverage(probe: Probe) -> None:
    probe.present = _absent('probe_pred_entropy')
    _order, applied, reason = await _build('uncertainty_entropy', 'to_label')
    assert applied == 'uncertainty_entropy'
    assert reason is None


def _settings_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router, settings

    app = FastAPI()
    mount_curation_routers(app, curation_router)

    async def no_database() -> Any:
        yield None

    app.dependency_overrides[get_db] = no_database
    monkeypatch.setattr(settings, 'current_project_id', lambda: PROJECT)
    install_settings(monkeypatch)
    return revision_aware(TestClient(app))


def test_put_refuses_a_zero_coverage_sort_default(
    monkeypatch: pytest.MonkeyPatch, probe: Probe
) -> None:
    probe.present = _absent('probe_pred_entropy')
    client = _settings_client(monkeypatch)
    r = client.put(
        '/curation/projects/default/settings', json={'defaults': {'sort': 'uncertainty_entropy'}}
    )
    assert r.status_code == 422, r.text
    assert 'probe_pred_entropy' in r.text
    assert client.get('/curation/projects/default/settings').json()['defaults'] == {}

    # A sort on a field every item carries is always accepted.
    r = client.put('/curation/projects/default/settings', json={'defaults': {'sort': 'recent'}})
    assert r.status_code == 200, r.text


def test_put_accepts_a_covered_sort_default(monkeypatch: pytest.MonkeyPatch, probe: Probe) -> None:
    probe.present = {'probe_pred_entropy': True}
    client = _settings_client(monkeypatch)
    r = client.put(
        '/curation/projects/default/settings', json={'defaults': {'sort': 'uncertainty_entropy'}}
    )
    assert r.status_code == 200, r.text
    assert r.json()['defaults'] == {'sort': 'uncertainty_entropy'}
