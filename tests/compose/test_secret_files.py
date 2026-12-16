"""A secret is a file under ``secrets/`` that the container reads, never a compose environment value (plan 25 card
E5; the Docker secrets convention, https://docs.docker.com/compose/how-tos/use-secrets/)."""

from __future__ import annotations

import re
from typing import Any

import pytest

from tests.compose._helpers import _load_yaml, _services, compose_files


RETIRED_VALUES = (
    'HF_TOKEN',
    'HUGGING_FACE_HUB_TOKEN',
    'GF_SECURITY_ADMIN_PASSWORD',
    'OP_VLM_API_KEY',
    'OP_TRANSCRIBE_PASSWORD',
)


def _env_names(service: dict[str, Any]) -> set[str]:
    raw = service.get('environment') or []
    return {str(item).split('=', 1)[0] for item in raw}  # a mapping iterates its keys


def _mounts(service: dict[str, Any]) -> list[str]:
    return [str(v) for v in service.get('volumes') or []]


@pytest.mark.parametrize('path', compose_files(), ids=lambda p: p.name)
def test_no_compose_file_passes_a_secret_as_an_environment_value(path: Any) -> None:
    for name, service in _load_yaml(path)['services'].items():
        leaked = sorted(_env_names(service) & set(RETIRED_VALUES))
        assert not leaked, (path.name, name, leaked)


@pytest.mark.parametrize('path', compose_files(), ids=lambda p: p.name)
def test_no_compose_file_interpolates_a_secret_variable(path: Any) -> None:
    text = path.read_text(encoding='utf-8')
    for name in RETIRED_VALUES:
        assert not re.search(rf'\$\{{{name}\b', text), (path.name, name)


def test_grafana_reads_its_admin_password_from_a_mounted_file() -> None:
    grafana = _services()['grafana']
    env = dict(str(i).split('=', 1) for i in grafana['environment'])
    assert env['GF_SECURITY_ADMIN_PASSWORD__FILE'] == '/run/secrets/op_grafana/admin_password'
    assert any(m.endswith('/grafana:/run/secrets/op_grafana:ro') for m in _mounts(grafana))


@pytest.mark.parametrize('name', ['vlm', 'model-export'])
def test_the_services_that_download_from_hugging_face_read_the_token_file(name: str) -> None:
    service = _services()[name]
    assert 'HF_TOKEN_PATH=/run/secrets/op_hf/token' in [str(i) for i in service['environment']]
    assert any(m.endswith('/huggingface:/run/secrets/op_hf:ro') for m in _mounts(service)), name


def test_every_service_that_reads_the_builtin_vlm_key_mounts_the_vlm_secrets() -> None:
    """The built-in endpoint's key is ``secrets/vlm/env_endpoint``: whoever is given the endpoint's address mounts it."""
    for name, service in _services().items():
        if 'OP_VLM_URL' in _env_names(service):
            assert any(m.endswith('/vlm:/run/secrets/op_vlm:ro') for m in _mounts(service)), name
