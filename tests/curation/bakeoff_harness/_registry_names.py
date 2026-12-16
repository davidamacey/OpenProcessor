"""The names in the bake-off backend registry, which the product never lists."""

from __future__ import annotations

from scripts.curation.bakeoff.backends import registry


def registered_backends() -> list[str]:
    """Every registered backend name (built-ins plus loaded plugins), sorted."""
    registry._ensure_builtins()
    return sorted(registry._REGISTRY)
