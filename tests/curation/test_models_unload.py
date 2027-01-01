"""Tests for `DELETE /curation/models/{model_name}`.

Covers the router-level guardrails: region-detector pipeline models
(driven by the active ``DetectionProfile``) can never be unloaded (even
with `force=true`), core pipeline models (CLIP image encoder, face
detect/recognition) require `force=true`, and a plain throwaway model
unloads with no flag needed.

We mount just the shared curation router (models.py registers its
routes onto `src.routers.curation._common.router`) and monkeypatch
`unload_promoted_model` at the point models.py imported it, so no real
frame engine HTTP call or filesystem mutation happens here — that's covered
by `tests/curation/model_promote/`'s disposable-tmp_path unit tests instead.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from src.routers.curation.models import RELEASE_WAIT_S
from src.services.models.model_unload_guard import (
    core_pipeline_models,
    external_service_model_names,
    is_region_protected_model,
)
from src.services.training.model_promote import UnloadResult
from src.services.training.promote_errors import ModelNotPromotedError


pytestmark = pytest.mark.usefixtures('vlm_env_active')


@pytest.fixture
def app_client():
    """Mount models.py's routes."""
    from _curation_app import shared_curation_app

    import src.routers.curation.models as models_mod

    app = shared_curation_app(models_mod.router)
    with TestClient(app) as client:
        yield client


@pytest.fixture(autouse=True)
def stopped_promotes(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """No promote is running unless a test says so."""
    stop = AsyncMock(return_value=False)
    monkeypatch.setattr('src.routers.curation.models.stop_active_job', stop)
    monkeypatch.setattr('src.routers.curation.models.current_project_id', lambda: None)
    return stop


@pytest.fixture(autouse=True)
def _no_other_projects(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _none() -> dict[str, frozenset[str]]:
        return {}

    monkeypatch.setattr('src.services.models.model_unload_guard.ingest_models_by_project', _none)


@pytest.fixture(autouse=True)
def _only_the_default_projects_region_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard reads every project's active region profile from the database; these tests
    run one project, whose profile is whatever the test activates."""
    from src.services.detection.profile_registry import get_active_region_profile

    async def _profiles() -> dict[str, object]:
        profile = get_active_region_profile()
        return {} if profile is None else {'default': profile}

    monkeypatch.setattr('src.services.models.model_unload_guard.active_region_profiles', _profiles)


@pytest.fixture(autouse=True)
def _no_ingest_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    # No OpenSearch behind these routes; the ingest-detector guard is
    # exercised explicitly at the bottom of the file.
    _ingest_detector(monkeypatch, None)


def _mock_unload(monkeypatch: pytest.MonkeyPatch, **overrides) -> AsyncMock:
    result = UnloadResult(
        served_name=overrides.get('served_name', 'op_smoke_v1'),
        frame_engine_unloaded=True,
        directory_removed=True,
    )
    mock = AsyncMock(return_value=result)
    monkeypatch.setattr('src.routers.curation.models.unload_promoted_model', mock)
    return mock


# =============================================================================
# Region-detector guard — hard block, no force override
# =============================================================================


@pytest.mark.parametrize('model_name', ['paddleocr_det_trt_uint8', 'paddleocr_rec_trt_uint8'])
def test_unload_refuses_region_protected_model(app_client, monkeypatch, model_name):
    mock = _mock_unload(monkeypatch)
    resp = app_client.delete(f'/curation/projects/default/models/{model_name}')
    assert resp.status_code == 403
    mock.assert_not_awaited()


@pytest.mark.usefixtures('reference_region_profile')
def test_unload_refuses_active_profiles_detector_model(app_client, monkeypatch):
    """The guard has no hardcoded 'lpr_' prefix. A model is protected
    because it IS the active profile's configured detector_model, not
    because of its name's shape."""
    mock = _mock_unload(monkeypatch)
    resp = app_client.delete('/curation/projects/default/models/license_plate_detector')
    assert resp.status_code == 403
    mock.assert_not_awaited()


def test_unload_allows_an_unconfigured_lpr_shaped_name(app_client, monkeypatch):
    """No hardcoded 'lpr_' prefix guard: an lpr-shaped name that isn't the
    active profile's detector_model (here: no profile configured at all)
    unloads like any other throwaway model."""
    mock = _mock_unload(monkeypatch)
    resp = app_client.delete('/curation/projects/default/models/lpr_some_future_model')
    assert resp.status_code == 200, resp.text
    mock.assert_awaited_once()


@pytest.mark.parametrize('model_name', ['paddleocr_det_trt_uint8'])
def test_unload_refuses_region_protected_model_even_with_force(app_client, monkeypatch, model_name):
    """force=true must NOT bypass the region-detector guard — this is the
    one guard in the whole endpoint with no override, per the "never
    touch the configured detection pipeline's models" constraint."""
    mock = _mock_unload(monkeypatch)
    resp = app_client.delete(
        f'/curation/projects/default/models/{model_name}', params={'force': 'true'}
    )
    assert resp.status_code == 403
    mock.assert_not_awaited()


@pytest.mark.usefixtures('reference_region_profile')
def test_unload_refuses_active_profiles_detector_model_even_with_force(app_client, monkeypatch):
    mock = _mock_unload(monkeypatch)
    resp = app_client.delete(
        '/curation/projects/default/models/license_plate_detector', params={'force': 'true'}
    )
    assert resp.status_code == 403
    mock.assert_not_awaited()


# =============================================================================
# Core pipeline model guard — requires force=true
# =============================================================================


@pytest.mark.parametrize('model_name', ['mobileclip2_s2_image_encoder', 'scrfd_10g_bnkps'])
def test_unload_refuses_core_pipeline_model_without_force(app_client, monkeypatch, model_name):
    mock = _mock_unload(monkeypatch)
    resp = app_client.delete(f'/curation/projects/default/models/{model_name}')
    assert resp.status_code == 409
    mock.assert_not_awaited()


def test_unload_allows_core_pipeline_model_with_force(app_client, monkeypatch):
    mock = _mock_unload(monkeypatch, served_name='mobileclip2_s2_image_encoder')
    resp = app_client.delete(
        '/curation/projects/default/models/mobileclip2_s2_image_encoder', params={'force': 'true'}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body['forced'] is True
    assert body['warning'] is not None
    mock.assert_awaited_once_with('mobileclip2_s2_image_encoder')


# =============================================================================
# Happy path — a throwaway promoted model, no guard, no force needed
# =============================================================================


def test_unload_happy_path_no_force_needed_for_throwaway_model(app_client, monkeypatch):
    mock = _mock_unload(monkeypatch, served_name='op_vehicle_smoke_v1')
    resp = app_client.delete('/curation/projects/default/models/op_vehicle_smoke_v1')
    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        'served_name': 'op_vehicle_smoke_v1',
        'frame_engine_unloaded': True,
        'directory_removed': True,
        'forced': False,
        'warning': None,
    }
    mock.assert_awaited_once_with('op_vehicle_smoke_v1')


def test_unload_propagates_not_promoted_as_404(app_client, monkeypatch):
    monkeypatch.setattr(
        'src.routers.curation.models.unload_promoted_model',
        AsyncMock(side_effect=ModelNotPromotedError('never_promoted')),
    )
    resp = app_client.delete('/curation/projects/default/models/never_promoted')
    assert resp.status_code == 404


# =============================================================================
# discover_promoted_models -- /models/status surfacing
#
# Before this existed, /models/status only ever returned the fixed core
# models -- a throwaway promote would be invisible to the UI entirely,
# requiring a shell into the host to clean up.
# =============================================================================


@pytest.mark.asyncio
async def test_discover_promoted_models_finds_a_promoted_extra(model_registry_fake):
    import src.services.training.promoted_models as models_mod

    model_registry_fake.promote(
        'op_vehicle_smoke_v1', owner='default', labels=['car'], run_job_id='job-abc', version=1
    )

    found = await models_mod.discover_promoted_models()
    assert [(m['name'], m['job_id'], m['version']) for m in found] == [
        ('op_vehicle_smoke_v1', 'job-abc', '1')
    ]
    assert found[0]['promoted_at'].startswith('2026-01-01')


@pytest.mark.asyncio
async def test_discover_promoted_models_skips_fixed_pipeline_models(model_registry_fake):
    import src.services.training.promoted_models as models_mod

    # A fixed pipeline model that also has a promotion (plausible if it was itself promoted
    # through this pipeline once) must not be double-counted: /models already lists it via
    # _core_models().
    model_registry_fake.promote('mobileclip2_s2_image_encoder', owner='default', run_job_id='x')

    assert await models_mod.discover_promoted_models() == []


@pytest.mark.asyncio
async def test_discover_promoted_models_lists_only_this_projects_models(model_registry_fake):
    import src.services.training.promoted_models as models_mod

    model_registry_fake.promote('cars__det', owner='cars')

    assert await models_mod.discover_promoted_models() == []


def test_is_region_protected_model_matches_names_and_prefixes():
    # No hardcoded 'lpr_' prefix: an lpr-shaped name is not protected
    # merely by its name, only via the active profile's detector_model or
    # the fixed paddleocr_ OCR prefix.
    assert is_region_protected_model('lpr_nanov11_640') is False
    assert is_region_protected_model('paddleocr_det_trt_uint8') is True
    assert is_region_protected_model('op_vehicle_smoke_v1') is False


@pytest.mark.usefixtures('reference_region_profile')
def test_is_region_protected_model_matches_the_active_profiles_detector_model():
    assert is_region_protected_model('license_plate_detector') is True
    assert is_region_protected_model('lpr_some_future_model') is False


def test_core_pipeline_models_includes_clip_and_face_models():
    core = core_pipeline_models()
    assert 'mobileclip2_s2_image_encoder' in core
    assert 'scrfd_10g_bnkps' in core
    assert 'lpr_nanov11_640' not in core


# =============================================================================
# Live-UI follow-up: the primary item proposer + secondary classifier had no
# unload guard at all (`requires_force_to_unload: false`), so the UI offered
# a plain Unload that would break ingest. They must be protected the same
# way the region detector and OCR models are -- hard-blocked, never with
# `force=true` -- derived from the active ingest profiles, not hardcoded.
# =============================================================================


def test_is_region_protected_model_matches_configured_primary_proposer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'item_proposer_v9')
    assert is_region_protected_model('item_proposer_v9') is True


def test_is_region_protected_model_matches_configured_secondary_classifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_INGEST_SECONDARY_DETECTOR_MODEL', 'secondary_classifier_x1')
    assert is_region_protected_model('secondary_classifier_x1') is True


def test_unload_refuses_configured_primary_proposer_even_with_force(
    app_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', 'item_proposer_v9')
    mock = _mock_unload(monkeypatch)
    resp = app_client.delete(
        '/curation/projects/default/models/item_proposer_v9', params={'force': 'true'}
    )
    assert resp.status_code == 403
    mock.assert_not_awaited()


def test_unload_refuses_configured_secondary_classifier_even_with_force(
    app_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_INGEST_SECONDARY_DETECTOR_MODEL', 'secondary_classifier_x1')
    mock = _mock_unload(monkeypatch)
    resp = app_client.delete(
        '/curation/projects/default/models/secondary_classifier_x1', params={'force': 'true'}
    )
    assert resp.status_code == 403
    mock.assert_not_awaited()


# =============================================================================
# External-service entries (segmenter, VLM) are never served models --
# DELETE must reject them with a clear 4xx before ever calling the frame engine, and
# /models/status must flag them `unloadable: false` (same source of truth).
# =============================================================================


@pytest.mark.usefixtures('reference_region_profile')
def test_unload_refuses_the_segmenter(app_client, monkeypatch: pytest.MonkeyPatch) -> None:
    # license_plate.json's segmenter_name is 'sam3'.
    mock = _mock_unload(monkeypatch)
    resp = app_client.delete('/curation/projects/default/models/sam3')
    assert resp.status_code == 400
    mock.assert_not_awaited()


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.parametrize('vlm_name', ['env', 'test-vlm'])
def test_unload_refuses_the_vlm(app_client, monkeypatch: pytest.MonkeyPatch, vlm_name: str) -> None:
    # An endpoint is refused by its registry name AND by its model id.
    mock = _mock_unload(monkeypatch)
    resp = app_client.delete(f'/curation/projects/default/models/{vlm_name}')
    assert resp.status_code == 400
    mock.assert_not_awaited()


@pytest.mark.usefixtures('vlm_env_active')
def test_external_service_model_names_includes_segmenter_and_vlm(
    monkeypatch: pytest.MonkeyPatch, reference_region_profile: None
) -> None:
    names = external_service_model_names()
    assert 'sam3' in names
    assert {'env', 'test-vlm'} <= names


# =============================================================================
# The project's own ingest detector
# =============================================================================


def _ingest_detector(monkeypatch: pytest.MonkeyPatch, model: str | None) -> None:
    """The project's resolved ingest detectors: ``model`` from an active stored profile,
    or the env default (``None``)."""
    from types import SimpleNamespace

    resolved = SimpleNamespace(
        source='env' if model is None else 'stored',
        detectors=(SimpleNamespace(detector_model=model or 'env_model'),),
    )
    monkeypatch.setattr(
        'src.routers.curation.models.refreshed_ingest_profiles',
        AsyncMock(return_value=resolved),
    )


def test_delete_refuses_the_projects_own_ingest_detector(app_client, monkeypatch):
    """Deleting the model ingest runs on would turn every later ingest into a
    503, so it needs ``force`` and says why."""
    mock = _mock_unload(monkeypatch)
    _ingest_detector(monkeypatch, 'my_detector_v1')
    resp = app_client.delete('/curation/projects/default/models/my_detector_v1')
    assert resp.status_code == 409, resp.text
    detail = resp.json()['detail']
    assert detail['error'] == 'detector_in_use'
    assert 'my_detector_v1' in detail['message']
    mock.assert_not_awaited()


def test_delete_of_the_ingest_detector_goes_through_with_force(app_client, monkeypatch):
    mock = _mock_unload(monkeypatch)
    _ingest_detector(monkeypatch, 'my_detector_v1')
    resp = app_client.delete(
        '/curation/projects/default/models/my_detector_v1', params={'force': 'true'}
    )
    assert resp.status_code == 200, resp.text
    mock.assert_awaited_once()


@pytest.mark.parametrize('params', [{}, {'force': 'true'}])
def test_delete_refuses_a_model_the_engine_loads_at_start(app_client, monkeypatch, params):
    """The engine would not start again without its files, so ``force`` does not pass it, and the answer does not
    offer ``force`` first when the model is the ingest detector too."""
    mock = _mock_unload(monkeypatch)
    _ingest_detector(monkeypatch, 'my_detector_v1')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'pe_image_encoder,my_detector_v1')
    resp = app_client.delete('/curation/projects/default/models/my_detector_v1', params=params)
    assert resp.status_code == 409, resp.text
    detail = resp.json()['detail']
    assert detail['error'] == 'model_in_start_list'
    assert 'OP_MODEL_PRELOAD=pe_image_encoder in .env' in detail['message']
    mock.assert_not_awaited()


def test_delete_of_a_different_model_ignores_the_ingest_detector(app_client, monkeypatch):
    mock = _mock_unload(monkeypatch)
    _ingest_detector(monkeypatch, 'my_detector_v1')
    resp = app_client.delete('/curation/projects/default/models/other_model')
    assert resp.status_code == 200, resp.text
    mock.assert_awaited_once()


def test_a_running_promote_is_stopped_before_the_model_is_removed(
    app_client, monkeypatch, stopped_promotes
):
    """The stopped promote of a first version takes the model out itself, which is what was asked for."""
    mock = _mock_unload(monkeypatch)
    mock.side_effect = ModelNotPromotedError('my_detector_v1')
    stopped_promotes.side_effect = lambda *_a, **_k: mock.await_count == 0
    release = AsyncMock(return_value=True)
    monkeypatch.setattr('src.routers.curation.models.release_withdrawn_model', release)
    resp = app_client.delete('/curation/projects/default/models/my_detector_v1')
    assert resp.status_code == 200, resp.text
    assert resp.json()['directory_removed'] is True
    assert resp.json()['frame_engine_unloaded'] is True
    release.assert_awaited_once_with('my_detector_v1', wait_s=RELEASE_WAIT_S)
    assert stopped_promotes.await_args.args[:2] == ('promote', 'my_detector_v1')


def test_a_stopped_promote_the_engine_did_not_let_go_of_is_said(
    app_client, monkeypatch, stopped_promotes
):
    _mock_unload(monkeypatch).side_effect = ModelNotPromotedError('my_detector_v1')
    stopped_promotes.return_value = True
    monkeypatch.setattr(
        'src.routers.curation.models.release_withdrawn_model', AsyncMock(return_value=False)
    )
    body = app_client.delete('/curation/projects/default/models/my_detector_v1').json()
    assert body['frame_engine_unloaded'] is False
    assert 'GPU' in body['warning']


def test_a_refused_unload_stops_no_promote(app_client, monkeypatch, stopped_promotes):
    _mock_unload(monkeypatch)
    resp = app_client.delete('/curation/projects/default/models/paddleocr_det_trt_uint8')
    assert resp.status_code == 403
    stopped_promotes.assert_not_awaited()
