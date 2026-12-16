"""No private-domain leakage in the generic config-editor surfaces
``/prompt_packs/schema`` must read as
neutral copy, excluding template bodies (templates intentionally carry
domain examples like "wheel"/"plate", not leaked *default* vocabulary).

This file also covers ``/region_profiles/schema`` and
``/config/vocabulary``.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from _curation_app import shared_curation_app
from fastapi.testclient import TestClient

from tests.curation.field_coverage_fakes import bind_app


# Plates are a built-in feature (owner decision of 11 Dec 2026), so plate words are product vocabulary
# and not scanned; the region profile's `plate_text` flag says so in its own help.
_LEAK_RE = re.compile(r'(?i)licen[cs]e|vehicle|bumper')


@pytest.fixture(autouse=True)
def _reset_caches():
    from src.services.config_store.store import reset_config_stores

    reset_config_stores()
    from _curation_app import mark_config_store_loaded

    mark_config_store_loaded()
    yield
    reset_config_stores()


@pytest.fixture
def app_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.routers.curation import router as curation_router

    async def empty_repository_index(_self: Any) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(
        'src.services.models.model_control.ModelControlService.get_repository_index',
        empty_repository_index,
    )

    async def no_deployment_models() -> dict[str, str]:
        return {}

    # the vocabulary's detector list also reads the deployment's model rows; no database here
    monkeypatch.setattr(
        'src.services.models.detector_catalogue.deployment_models', no_deployment_models
    )
    app = shared_curation_app(curation_router)
    bind_app(app, monkeypatch)
    return TestClient(app)


# Structural identifiers, not human-facing copy: a code-shaped key like
# 'class_user_template' or 'combined_batch_rules' legitimately contains
# the substring 'plate' (tem-PLATE) with zero connection to the leak
# regex's real target (neutral help/label copy naming a private domain).
_STRUCTURAL_KEYS = frozenset({'field', 'fields', 'id', 'group', 'kind', 'name'})


def _assert_no_leak(value: object, *, key: str | None = None) -> None:
    if isinstance(value, str):
        if key in _STRUCTURAL_KEYS:
            return
        assert not _LEAK_RE.search(value), f'private-domain leak in {key!r}: {value!r}'
    elif isinstance(value, dict):
        for k, v in value.items():
            _assert_no_leak(v, key=k)
    elif isinstance(value, list):
        for v in value:
            _assert_no_leak(v, key=key)


def test_prompt_pack_schema_is_domain_neutral(app_client: TestClient) -> None:
    r = app_client.get('/curation/projects/default/prompt_packs/schema')
    assert r.status_code == 200, r.text
    _assert_no_leak(r.json())


def test_region_profile_schema_is_domain_neutral(app_client: TestClient) -> None:
    r = app_client.get('/curation/projects/default/region_profiles/schema')
    assert r.status_code == 200, r.text
    _assert_no_leak(r.json())


def _help_texts(schema: dict[str, Any]) -> list[str]:
    return [f['help'] for f in schema['fields'] if f.get('help')]


@pytest.mark.parametrize('route', ['open_vocab', 'region_profiles', 'prompt_packs'])
def test_the_help_of_a_config_field_names_no_internal_term(
    app_client: TestClient, route: str
) -> None:
    """A person reads this help: no model code name and no storage word."""
    r = app_client.get(f'/curation/projects/default/{route}/schema')
    assert r.status_code == 200, r.text
    helps = _help_texts(r.json())
    assert helps
    internal = re.compile(r'(?i)\bSAM ?3\b|registry class')
    for text in helps:
        assert not internal.search(text), text


def test_config_vocabulary_is_domain_neutral(app_client: TestClient) -> None:
    r = app_client.get('/curation/projects/default/config/vocabulary')
    assert r.status_code == 200, r.text
    _assert_no_leak(r.json())


def test_vlm_endpoint_surfaces_are_domain_neutral(vlm_api) -> None:
    """The endpoint form schema, the listing (labels, warnings, choices),
    the local catalog, the ``vlm`` strategies on ``/methods`` and the model
    status rows are generic copy: no private domain named anywhere."""
    vlm_api.ready('alpha')
    vlm_api.ready('ext', base_url='https://api.example.com/v1', allow_external=True)
    scoped = '/curation/projects/default'
    for path in (
        '/curation/vlm/endpoints/schema',
        '/curation/vlm/endpoints',
        '/curation/vlm/endpoints/alpha',
        '/curation/vlm/endpoints/ext',
        '/curation/vlm/catalog',
        '/curation/vlm/local',
        f'{scoped}/vlm/endpoints/active',
        f'{scoped}/methods',
        f'{scoped}/models/status',
        f'{scoped}/config/vocabulary',
    ):
        response = vlm_api.client.get(path)
        assert response.status_code == 200, (path, response.text)
        _assert_no_leak(response.json())


def test_vlm_validation_messages_are_domain_neutral(vlm_api) -> None:
    for body in (
        vlm_api.body(base_url='ftp://x'),
        vlm_api.body(base_url='http://169.254.169.254/v1'),
        vlm_api.body(base_url='http://opensearch:9200/v1'),
        vlm_api.body(base_url='https://api.example.com/v1'),
        vlm_api.body(api_key_ref='not-a-ref', max_images_per_call=0, timeout_s=0),
    ):
        response = vlm_api.client.post('/curation/vlm/endpoints/validate', json={'body': body})
        assert response.status_code == 200, response.text
        _assert_no_leak(response.json())
