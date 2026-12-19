"""An export folder under a project's exports folder, and the ref a client names it by."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from pathlib import Path


def named_export(
    root: Path,
    name: str = 'x',
    *,
    profile: str | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create ``<root>[/<profile>]/<name>`` with a ``manifest.json`` and a one-class
    ``class_registry.json`` (each kept if it exists); returns the ``dataset_export`` body that
    names it. The registry maps its class by name, as every export the exporters write does, so
    the training preflight's ``export_class_map`` row passes."""
    folder = root / profile / name if profile else root / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest_file = folder / 'manifest.json'
    if not manifest_file.exists():
        manifest_file.write_text(json.dumps(manifest or {}), encoding='utf-8')
    registry_file = folder / 'class_registry.json'
    if not registry_file.exists():
        registry = {
            'classes': [{'class_id': 0, 'class_name': 'car'}],
            'export_id_map': {'0': 0},
            'names': ['car'],
        }
        registry_file.write_text(json.dumps(registry), encoding='utf-8')
    return (
        {'export_name': name} if profile is None else {'profile_name': profile, 'export_name': name}
    )
