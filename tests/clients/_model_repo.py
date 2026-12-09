"""A model repository on disk for the resolver tests: ``<name>/<version>/model.json``."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path


def write_model(repo: Path, name: str, architecture: str | None, *, version: int = 1) -> None:
    folder = repo / name / str(version)
    folder.mkdir(parents=True, exist_ok=True)
    if architecture is not None:
        (folder / 'model.json').write_text(
            json.dumps({'architecture': architecture}), encoding='utf-8'
        )
