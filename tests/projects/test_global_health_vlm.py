"""The project-less ``{prefix}/health`` probes the deployment's ``env`` VLM
endpoint with nothing bound (found live: it reported
``no project is bound`` for a healthy vLLM)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.routers.curation import health
from src.services.labeling import vlm_endpoints, vlm_factory
from src.services.labeling.vlm_endpoints import VlmEndpoint, VlmEndpointBody


class _Labeler:
    async def health(self) -> Any:
        return SimpleNamespace(reachable=True, model='served-model', last_error=None)


class _Store:
    async def ensure_fresh(self, max_age_s: float = 1.0) -> None:
        assert isinstance(max_age_s, int | float), 'ensure_fresh takes an age in seconds'


@pytest.mark.asyncio
@pytest.mark.unbound
async def test_global_vlm_status_needs_no_bound_project(monkeypatch: pytest.MonkeyPatch) -> None:
    endpoint = VlmEndpoint(
        name='env',
        source='env',
        revision=None,
        body=VlmEndpointBody(base_url='http://vlm:8000/v1', model='served-model'),
        etag='vlm:env:test',
    )
    monkeypatch.setattr(vlm_endpoints, 'env_builtin', lambda: endpoint)
    monkeypatch.setattr('src.services.config_store.get_global_config_store', _Store)
    monkeypatch.setattr(vlm_factory, 'labeler_for', lambda _endpoint, _pack, **_kw: _Labeler())

    status = await health.vlm_status(scoped=False)

    assert status == {
        'reachable': True,
        'configured': True,
        'model': 'served-model',
        'summary': 'The VLM of this deployment answers (model served-model).',
    }


@pytest.mark.asyncio
@pytest.mark.unbound
async def test_no_endpoint_is_not_configured_rather_than_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vlm_endpoints, 'env_builtin', lambda: None)
    monkeypatch.setattr('src.services.config_store.get_global_config_store', _Store)

    status = await health.vlm_status(scoped=False)

    assert status['configured'] is False
    assert status['reachable'] is False
    assert status['summary'] == 'No VLM is set up for this deployment.'


@pytest.mark.parametrize(
    ('status', 'scoped', 'summary'),
    [
        (
            {'reachable': False, 'configured': False, 'detail': 'no VLM endpoint is configured'},
            True,
            (
                'No VLM is turned on for this project. Add an endpoint, test it, then activate '
                'it for this project.'
            ),
        ),
        (
            {'reachable': True, 'configured': True, 'model': 'big'},
            True,
            'The VLM for this project answers (model big).',
        ),
        (
            {'reachable': False, 'configured': True, 'model': 'big', 'last_error': 'timed out'},
            True,
            (
                'The VLM for this project does not answer: timed out. Test its endpoint, or '
                'choose another.'
            ),
        ),
        (
            {'reachable': False, 'detail': 'boom'},
            False,
            (
                'The VLM of this deployment does not answer: boom. Test its endpoint, or choose '
                'another.'
            ),
        ),
    ],
)
def test_the_summary_is_one_sentence_that_never_contradicts_itself(
    status: dict[str, Any], scoped: bool, summary: str
) -> None:
    assert health._vlm_summary(status, scoped=scoped) == summary
