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
    """Create ``<root>[/<profile>]/<name>`` with a ``manifest.json`` (kept if it exists); returns the
    ``dataset_export`` body that names it."""
    folder = root / profile / name if profile else root / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest_file = folder / 'manifest.json'
    if not manifest_file.exists():
        manifest_file.write_text(json.dumps(manifest or {}), encoding='utf-8')
    return (
        {'export_name': name} if profile is None else {'profile_name': profile, 'export_name': name}
    )
