"""`GET /curation/models/status` must probe the segmenter as its own HTTP
service, not as a served model.

Bug: the segmenter entry's name comes from
``DetectionProfile.segmenter_name`` (e.g. ``sam3``), but it lives at its
own HTTP service (``OP_SEGMENTER_URL``), never on the frame engine. The old roster
builder ran every entry through ``_build_served_entry`` (looking it up in
the frame engine's ``/v2/repository/index``), so a healthy segmenter always
reported ``not_ready`` since it never appears in that index.

These tests exercise ``build_segmenter_entry``/``_segmenter_health``
(``src/services/detection/segmenter_health.py``, imported by
``models.py``) directly (unit) and the full ``models_status()`` roster
assembly (wiring), with all HTTP mocked via ``httpx.MockTransport`` — no
live services.
"""

from __future__ import annotations

import httpx
import pytest
from _region_profile_fixture import reset_registered_profiles


pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures('no_other_projects')]


@pytest.fixture(autouse=True)
def _reset_profiles():
    reset_registered_profiles()
    yield
    reset_registered_profiles()


def _patch_async_client(monkeypatch: pytest.MonkeyPatch, models_mod, handler) -> None:
    """Route every ``httpx.AsyncClient(...)`` constructed inside
    ``models_mod`` through a ``MockTransport`` running ``handler``,
    regardless of the constructor args the module passes (e.g. ``timeout``).
    """

    class _FakeAsyncClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs.pop('transport', None)
            kwargs['transport'] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, 'AsyncClient', _FakeAsyncClient)


async def test_segmenter_healthy_reports_ready_external(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.routers.curation.models as models_mod

    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:8000')

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == '/health'
        return httpx.Response(
            200,
            json={
                'status': 'healthy',
                'model': 'sam3',
                'device': 'cuda:0',
                'loaded': True,
                'instances': 2,
            },
        )

    _patch_async_client(monkeypatch, models_mod, handler)

    entry = await models_mod.build_segmenter_entry(
        'sam3', 'Segmenter', 'role', 'Promptable segmentation'
    )

    assert entry['kind'] == 'external'
    assert entry['status'] == 'ready'
    assert entry['last_error'] is None
    assert entry['endpoint'] == 'http://segmenter:8000'
    assert entry['name'] == 'sam3'


async def test_segmenter_unreachable_reports_unavailable_with_last_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.routers.curation.models as models_mod

    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:8000')

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError('connection refused', request=request)

    _patch_async_client(monkeypatch, models_mod, handler)

    entry = await models_mod.build_segmenter_entry(
        'sam3', 'Segmenter', 'role', 'Promptable segmentation'
    )

    assert entry['kind'] == 'external'
    assert entry['status'] == 'unavailable'
    assert entry['last_error']
    assert 'connection refused' in entry['last_error']


async def test_segmenter_reachable_but_not_loaded_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.routers.curation.models as models_mod

    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:8000')

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={'status': 'loading', 'model': 'sam3', 'loaded': False})

    _patch_async_client(monkeypatch, models_mod, handler)

    entry = await models_mod.build_segmenter_entry(
        'sam3', 'Segmenter', 'role', 'Promptable segmentation'
    )

    assert entry['status'] == 'unavailable'
    assert entry['last_error']


async def test_segmenter_that_names_why_it_is_not_ready_has_that_reason_in_last_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.routers.curation.models as models_mod

    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:8000')
    reason = 'segmenter needs a Hugging Face token with access to facebook/sam3'

    def handler(request: httpx.Request) -> httpx.Response:
        body = {'status': 'not_ready', 'reason': reason, 'model': 'sam3', 'loaded': False}
        return httpx.Response(200, json=body)

    _patch_async_client(monkeypatch, models_mod, handler)

    entry = await models_mod.build_segmenter_entry(
        'sam3', 'Segmenter', 'role', 'Promptable segmentation'
    )

    assert entry['status'] == 'unavailable'
    assert reason in entry['last_error']


async def test_no_url_configured_reports_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.routers.curation.models as models_mod

    monkeypatch.delenv('OP_SEGMENTER_URL', raising=False)

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not be called
        raise AssertionError('no HTTP call should be made when OP_SEGMENTER_URL is unset')

    _patch_async_client(monkeypatch, models_mod, handler)

    entry = await models_mod.build_segmenter_entry(
        'sam3', 'Segmenter', 'role', 'Promptable segmentation'
    )

    assert entry['kind'] == 'external'
    assert entry['status'] == 'not_configured'
    assert entry['endpoint'] == ''
    assert entry['last_error']


@pytest.mark.usefixtures('vlm_env_active')
async def test_models_status_routes_segmenter_to_external_not_frame_engine(
    monkeypatch: pytest.MonkeyPatch,
    reference_region_profile: None,
) -> None:
    """Full `models_status()` wiring: the segmenter entry must be built as
    `kind='external'` via its own `/health`, never as a frame engine entry keyed
    off the frame engine's `/v2/repository/index` -- even though it's part of the
    `_core_models()` roster returned by `DetectionProfile`.

    Regression check for the bug: before the fix, the segmenter's name
    ('sam3', from license_plate.json) was run through `_build_served_entry`
    and, since the frame engine never lists it, always came back `kind='frame_engine'`,
    `status='not_ready'` regardless of the segmenter's real health.
    """
    import src.routers.curation.models as models_mod

    # license_plate.json's segmenter_name is 'sam3'.
    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:8000')

    segmenter_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == 'segmenter':
            segmenter_calls.append(request.url.path)
            return httpx.Response(200, json={'status': 'healthy', 'model': 'sam3', 'loaded': True})
        # the frame engine's own repository-index / metrics calls -- simulate the frame engine
        # unreachable; irrelevant to this test, which only cares that the
        # segmenter entry doesn't come from this path.
        raise httpx.ConnectError('The frame engine down', request=request)

    _patch_async_client(monkeypatch, models_mod, handler)

    result = await models_mod.models_status(False)

    models_by_name = {m['name']: m for m in result['models']}
    assert 'sam3' in models_by_name
    segmenter_entry = models_by_name['sam3']
    assert segmenter_entry['kind'] == 'external'
    assert segmenter_entry['status'] == 'ready'
    assert segmenter_entry['last_error'] is None
    assert segmenter_entry['unloadable'] is False
    # Exactly one /health probe -- the segmenter is never looked up by name
    # in the frame engine's /v2/repository/index (that single call happens for the
    # rest of the roster and never mentions the segmenter at all).
    assert segmenter_calls == ['/health']

    # The VLM entry is also `kind='external'` -- exclude it too so the
    # "everything else is the frame engine" check below isn't confused by it. With
    # no OP_VLM_URL configured its health probe fails fast (no network
    # call), so it's still 'unavailable' regardless.
    vlm_name = 'env'  # the vlm_env_active endpoint's registry name
    assert models_by_name[vlm_name]['kind'] == 'vlm'
    assert models_by_name[vlm_name]['unloadable'] is False

    # Every other roster entry (region detector, OCR det/rec, CLIP, PE
    # encoder) is a real frame engine entry and, with the frame engine unreachable here,
    # reports 'unavailable' -- confirming the mock wiring actually
    # exercised the frame engine path for non-segmenter models.
    other_entries = [m for m in result['models'] if m['name'] not in ('sam3', vlm_name)]
    assert other_entries
    assert all(m['kind'] == 'frame_engine' for m in other_entries)
    assert all(m['status'] == 'unavailable' for m in other_entries)
    assert all(m['unloadable'] is True for m in other_entries)


def _on_demand_health(monkeypatch: pytest.MonkeyPatch, models_mod, word: str) -> None:
    """A segmenter that loads its model when needed and is in state ``word``."""
    monkeypatch.setenv('OP_SEGMENTER_URL', 'http://segmenter:8000')
    body = {'status': word, 'model': 'sam3', 'loaded': False, 'instances': 0, 'on_demand': True}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    _patch_async_client(monkeypatch, models_mod, handler)


async def _profile_issues(for_activation: bool) -> list:
    from types import SimpleNamespace

    from src.config import DetectionProfile
    from src.services.config_store import open_vocab_validation, profile_dependency_checks
    from src.services.detection.segmenter_health import configured_segmenter_health
    from tests._fake_args import fake_as

    profile = SimpleNamespace(segmenter_text_prompt='a license plate', detector_model='')
    issues = await profile_dependency_checks._check_segmenter(
        fake_as(DetectionProfile, profile),
        for_activation=for_activation,
        segmenter_health=configured_segmenter_health,
    )
    return issues + await open_vocab_validation._check_segmenter(
        for_activation, configured_segmenter_health
    )


@pytest.mark.parametrize('word', ['idle', 'loading'])
async def test_an_idle_segmenter_validates_a_profile_and_shows_as_ready(
    monkeypatch: pytest.MonkeyPatch, word: str
) -> None:
    import src.routers.curation.models as models_mod

    _on_demand_health(monkeypatch, models_mod, word)
    entry = await models_mod.build_segmenter_entry(
        'sam3', 'Segmenter', 'role', 'Promptable segmentation'
    )

    assert entry['status'] == 'ready'
    assert entry['last_error'] is None
    assert await _profile_issues(True) == []


async def test_a_segmenter_waiting_for_memory_is_busy_and_not_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from sqlalchemy.ext.asyncio import AsyncSession

    import src.routers.curation.models as models_mod
    from src.config import DetectionProfile
    from src.services.curation import region_dependency_health as rdh
    from src.services.curation.model_status_words import attach_status_words
    from src.services.detection.segmenter_state import SEGMENTER_WAITING
    from tests._fake_args import fake_as

    _on_demand_health(monkeypatch, models_mod, 'waiting_for_memory')
    entry = await models_mod.build_segmenter_entry(
        'sam3', 'Segmenter', 'role', 'Promptable segmentation'
    )
    assert (entry['status'], entry['last_error']) == ('busy', SEGMENTER_WAITING)
    attach_status_words([entry])
    assert (entry['status_label'], entry['next_step']) == ('Waiting for memory', None)
    assert await _profile_issues(True) == []

    async def read(_session: object) -> dict[str, float]:
        return {'sam3': 1.0}

    written: list[dict[str, float]] = []

    async def write(_session: object, _read: object, tracked: dict[str, float]) -> None:
        written.append(tracked)

    monkeypatch.setattr(rdh, '_read_state', read)
    monkeypatch.setattr(rdh, '_write_state', write)
    profile = SimpleNamespace(
        detector_model='', segmenter_text_prompt='a car', segmenter_name='sam3'
    )

    async def never_listed() -> list[dict[str, object]]:
        raise AssertionError('the profile has no detector')

    dependencies = await rdh.check_region_dependencies(
        fake_as(AsyncSession, object()), never_listed, fake_as(DetectionProfile, profile)
    )
    assert [(d.ready, d.unavailable_since, d.detail) for d in dependencies] == [
        (False, None, SEGMENTER_WAITING)
    ]
    assert written == [{}]
    reason = rdh.stall_reason(dependencies, pending_detection=3)
    assert reason is not None
    assert SEGMENTER_WAITING in reason
    assert 'unavailable' not in reason
