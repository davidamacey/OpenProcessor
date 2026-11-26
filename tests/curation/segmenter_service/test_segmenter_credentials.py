"""A missing or refused Hugging Face token is a named, logged state of the segmenter, not a crash.

The SAM 3 weights repo is gated: without a token that has access the download answers 401. The
service must say so once, answer ``GET /health`` with the reason and stay up, instead of dying in
its lifespan with a traceback (and being restarted into the same one).
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Any

import pytest

from curation.segmenter_service._helpers import _asgi_client, sam3_backend, segmenter


class _GatedRepoError(Exception):
    """Stands in for ``huggingface_hub.errors.GatedRepoError``: an HTTP error that carries its response."""

    def __init__(self, status: int = 401) -> None:
        super().__init__(f'{status} Client Error. Cannot access gated repo')
        self.response = types.SimpleNamespace(status_code=status)


@pytest.fixture
def fake_sam3(monkeypatch: pytest.MonkeyPatch) -> list[Exception]:
    """Install a ``sam3`` whose model builder raises what the test appends to the returned list.

    The checkpoint download is faked too (it answers a path), so no test reaches the hub.
    """
    failures: list[Exception] = []

    def build_sam3_image_model(**_kwargs: Any) -> Any:
        raise failures[0]

    monkeypatch.setattr('huggingface_hub.hf_hub_download', lambda **_kwargs: '/cache/sam3.pt')

    builder = types.ModuleType('sam3.model_builder')
    builder.build_sam3_image_model = build_sam3_image_model  # type: ignore[attr-defined]
    processor = types.ModuleType('sam3.model.sam3_image_processor')
    processor.Sam3Processor = object  # type: ignore[attr-defined]
    for name, module in (
        ('sam3', types.ModuleType('sam3')),
        ('sam3.model', types.ModuleType('sam3.model')),
        ('sam3.model_builder', builder),
        ('sam3.model.sam3_image_processor', processor),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return failures


@pytest.mark.parametrize('status', [401, 403])
def test_a_refused_token_is_one_named_error_with_no_chained_traceback(
    fake_sam3: list[Exception], status: int
) -> None:
    fake_sam3.append(_GatedRepoError(status))
    with pytest.raises(sam3_backend.CredentialError) as raised:
        sam3_backend.load_one_instance('cpu')
    message = str(raised.value)
    assert sam3_backend.SAM3_REPO in message
    assert 'Hugging Face token' in message
    assert '--reset-hf-token' in message
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_another_failure_of_the_build_is_not_taken_for_a_credential_problem(
    fake_sam3: list[Exception],
) -> None:
    fake_sam3.append(_GatedRepoError(500))
    with pytest.raises(_GatedRepoError):
        sam3_backend.load_one_instance('cpu')
    fake_sam3[0] = RuntimeError('out of memory')
    with pytest.raises(RuntimeError, match='out of memory'):
        sam3_backend.load_one_instance('cpu')


def test_the_shared_weights_mode_does_not_retry_a_refused_token_as_independent_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builds: list[str] = []

    def refuse(device: str) -> Any:
        builds.append(device)
        raise sam3_backend.CredentialError('no token')

    monkeypatch.setenv('SEGMENTER_SHARED_WEIGHTS', '1')
    monkeypatch.setattr(sam3_backend, 'load_one_instance', refuse)
    monkeypatch.setattr(sam3_backend, '_export_hf_token', lambda: None)
    monkeypatch.setattr(sam3_backend, '_log_vram', lambda _stage: None)
    with pytest.raises(sam3_backend.CredentialError):
        sam3_backend.load_processors()
    assert len(builds) == 1


@pytest.mark.asyncio
async def test_a_refused_token_leaves_the_service_up_and_health_says_why(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse() -> list[Any]:
        raise sam3_backend.CredentialError('needs a Hugging Face token for facebook/sam3')

    monkeypatch.setattr(sam3_backend, 'load_processors', refuse)
    monkeypatch.setattr(segmenter, '_pool', sam3_backend.ProcessorPool([]))
    monkeypatch.setattr(segmenter, '_not_ready_reason', None)
    with caplog.at_level(logging.INFO, logger='segmenter'):
        async with segmenter.lifespan(segmenter.app), _asgi_client() as http:
            health = await http.get('/health')
            segment = await http.post(
                '/segment', json={'crop_jpeg_b64': 'x', 'text_prompt': 'widget'}
            )
    body = health.json()
    assert health.status_code == 200
    assert body['loaded'] is False
    assert body['status'] == 'not_ready'
    assert body['reason'] == 'needs a Hugging Face token for facebook/sam3'
    assert segment.status_code == 503
    assert 'Hugging Face token' in segment.json()['detail']
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert errors[0].exc_info is None
