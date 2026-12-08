"""The version /health and the About dialog serve: the build's own identity when one is baked in,
the VERSION file (bumped by the release step) otherwise."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from src.app.factory import create_app
from src.config.settings import Settings, get_settings


if TYPE_CHECKING:
    import pytest


def test_a_build_with_a_baked_version_serves_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_BUILD_VERSION', 'v0.7.0-w34g')
    assert Settings().api_version == 'v0.7.0-w34g'


def test_without_a_baked_version_the_version_file_is_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_BUILD_VERSION', raising=False)
    assert (
        Settings().api_version
        == (Path(__file__).resolve().parents[2] / 'VERSION').read_text().strip()
    )


def test_the_app_serves_the_same_version_in_its_openapi_document_as_everywhere_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One source: the document's ``info.version`` is ``Settings.api_version``, so a build that bakes a
    version (``/about``, ``/health``) does not say the VERSION file's in the API document."""
    monkeypatch.setenv('OP_BUILD_VERSION', 'v0.7.0-w34g')
    get_settings.cache_clear()
    try:
        assert create_app().version == 'v0.7.0-w34g'
    finally:
        get_settings.cache_clear()
