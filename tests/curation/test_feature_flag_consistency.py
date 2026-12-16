"""Guard against feature drift (see docs/design/curation_design_rationale.md): a router's own gate and
``GET /curation/methods``' status for the same capability must follow the same project feature.

Both used to read environment variables and did read *different* names for the same flag once; both existing suites
passed the whole time because neither crossed the seam. This test serves each feature exactly once and asserts the
router's gate and the ``/curation/methods`` status agree, parameterized over every gated capability so a future split
fails loudly here instead of silently splitting the UI from the endpoint again.
"""

from __future__ import annotations

import uuid

import pytest
from fastapi import HTTPException
from fixtures.project_features import serve_features

from src.routers.curation import _search_params, viz as viz_router
from src.services.curation.strategy_registry import get_registry
from tests._fake_args import fake_session
from tests.curation.field_coverage_fakes import install


# (capability id in GET /curation/methods, project feature, router-side gate that raises while the feature is off,
# statuses meaning "enabled" for that capability's entry).
_FLAG_CASES = [
    (
        'semantic_search',
        'semantic_search',
        _search_params.require_search_enabled,
        {'experimental', 'stable'},
    ),
    (
        'viz_projection',
        'viz_projection',
        viz_router._require_viz_enabled,
        {'experimental', 'stable'},
    ),
]


def _entry_status(registry: dict, capability_id: str) -> str:
    for entry in registry['strategies']:
        if entry['id'] == capability_id:
            return entry['status']
    raise AssertionError(f'no /curation/methods entry with id={capability_id!r}')


@pytest.mark.parametrize(
    ('capability_id', 'feature', 'router_gate', 'enabled_statuses'),
    _FLAG_CASES,
    ids=[c[0] for c in _FLAG_CASES],
)
@pytest.mark.asyncio
async def test_feature_on_agrees_between_router_and_methods(
    monkeypatch, capability_id, feature, router_gate, enabled_statuses
) -> None:
    install(monkeypatch)
    serve_features(monkeypatch, **{feature: True})

    await router_gate()

    registry = await get_registry(fake_session(), uuid.uuid4())
    assert _entry_status(registry, capability_id) in enabled_statuses, (
        f'router gate for {capability_id!r} reads {feature}=on as enabled, but '
        f'GET /curation/methods still reports status={_entry_status(registry, capability_id)!r}'
    )


@pytest.mark.parametrize(
    ('capability_id', 'feature', 'router_gate', 'enabled_statuses'),
    _FLAG_CASES,
    ids=[c[0] for c in _FLAG_CASES],
)
@pytest.mark.asyncio
async def test_feature_off_agrees_between_router_and_methods(
    monkeypatch, capability_id, feature, router_gate, enabled_statuses
) -> None:
    install(monkeypatch)
    serve_features(monkeypatch, **{feature: False})

    with pytest.raises(HTTPException) as refused:
        await router_gate()
    assert refused.value.status_code == 400

    registry = await get_registry(fake_session(), uuid.uuid4())
    assert _entry_status(registry, capability_id) == 'disabled', (
        f'router gate for {capability_id!r} reads {feature}=off as disabled, but '
        f'GET /curation/methods reports status={_entry_status(registry, capability_id)!r}'
    )
