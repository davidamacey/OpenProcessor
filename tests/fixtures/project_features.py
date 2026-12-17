"""A test serves the bound project's features without a database (``current_loaded``, and ``read_loaded`` for a caller that
names the project and its session).

The root conftest serves the defaults to every test that has no database (``_default_project_features``); a test that
needs a flag on or off calls :func:`serve_features` with the fields it changes, and a second call adds to the first.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.schemas.curation.project_features import ProjectFeatures
from src.services.curation import project_features


if TYPE_CHECKING:
    import pytest

_SERVED = '_op_served_features'
_last: list[ProjectFeatures] = []


def served() -> ProjectFeatures:
    """What the running test serves now (a sync reader for tests that build a registry themselves)."""
    return _last[-1]


def serve_features(monkeypatch: pytest.MonkeyPatch, **fields: Any) -> ProjectFeatures:
    """Serve the defaults with ``fields`` changed (on top of an earlier call of the same test); returns what is served."""
    base = getattr(monkeypatch, _SERVED, None) or project_features.defaults()
    chosen = ProjectFeatures.model_validate({**base.model_dump(), **fields})
    setattr(monkeypatch, _SERVED, chosen)
    _last.append(chosen)

    async def current_loaded() -> project_features.Loaded:
        return project_features.Loaded(chosen, 1, stored=True)

    async def read_loaded(_session: Any, _project_id: Any) -> project_features.Loaded:
        return project_features.Loaded(chosen, 1, stored=True)

    monkeypatch.setattr(project_features, 'current_loaded', current_loaded)
    monkeypatch.setattr(project_features, 'read_loaded', read_loaded)
    return chosen
