"""The SAM 3 checkpoint is fetched at a pinned commit and handed to the builder.

``build_sam3_image_model`` downloads ``facebook/sam3`` from ``main`` when it is not given a
``checkpoint_path``; the segmenter fetches the file itself at ``SAM3_REVISION`` so an install is
reproducible and runs with ``HF_HUB_OFFLINE=1`` from a shared cache. No network, no GPU.
"""

from __future__ import annotations

import re
import sys
import types
from typing import Any
from unittest.mock import MagicMock

import pytest

from curation.segmenter_service._helpers import sam3_backend


def _model() -> MagicMock:
    """Just enough of a torch module for the loader: no sub-modules."""
    model = MagicMock()
    model.modules.return_value = []
    return model


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A fake hub download and a fake builder, recording what the loader passes them."""
    seen: dict[str, Any] = {'download': None, 'build': None, 'download_error': None}

    def hf_hub_download(**kwargs: Any) -> str:
        seen['download'] = kwargs
        if seen['download_error'] is not None:
            raise seen['download_error']
        return '/cache/models--facebook--sam3/snapshots/pinned/sam3.pt'

    def build_sam3_image_model(**kwargs: Any) -> MagicMock:
        seen['build'] = kwargs
        return _model()

    builder = types.ModuleType('sam3.model_builder')
    builder.build_sam3_image_model = build_sam3_image_model  # type: ignore[attr-defined]
    processor = types.ModuleType('sam3.model.sam3_image_processor')
    processor.Sam3Processor = lambda model: model  # type: ignore[attr-defined]
    monkeypatch.setattr('huggingface_hub.hf_hub_download', hf_hub_download)
    for name, module in (
        ('sam3', types.ModuleType('sam3')),
        ('sam3.model', types.ModuleType('sam3.model')),
        ('sam3.model_builder', builder),
        ('sam3.model.sam3_image_processor', processor),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return seen


def test_the_revision_is_a_commit_not_a_branch() -> None:
    assert re.fullmatch(r'[0-9a-f]{40}', sam3_backend.SAM3_REVISION)


def test_the_checkpoint_is_fetched_at_the_pinned_commit(hub: dict[str, Any]) -> None:
    sam3_backend.load_one_instance('cpu')
    assert hub['download'] == {
        'repo_id': 'facebook/sam3',
        'filename': 'sam3.pt',
        'revision': sam3_backend.SAM3_REVISION,
    }


def test_the_builder_gets_the_pinned_file_and_never_downloads_itself(hub: dict[str, Any]) -> None:
    sam3_backend.load_one_instance('cpu')
    assert hub['build']['checkpoint_path'] == (
        '/cache/models--facebook--sam3/snapshots/pinned/sam3.pt'
    )
    assert hub['build']['load_from_HF'] is False


def test_a_gated_refusal_of_the_checkpoint_download_is_the_credential_error(
    hub: dict[str, Any],
) -> None:
    class RefusedError(Exception):
        response = types.SimpleNamespace(status_code=401)

    hub['download_error'] = RefusedError('Cannot access gated repo')
    with pytest.raises(sam3_backend.CredentialError):
        sam3_backend.load_one_instance('cpu')
    assert hub['build'] is None
