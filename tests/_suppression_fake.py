"""The suppression settings of models without a database: a model folder with the manifest's postprocess
record, the stored rows as a dict, and a request session that is nothing."""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator, Iterator
from typing import TYPE_CHECKING, Any

from src.core.db_session import get_db
from src.services.models import suppression as service


if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from src.domain.suppression import SuppressionSettings

NMS = {'kind': 'nms', 'max_det': 300, 'conf': 0.25, 'iou': 0.7, 'agnostic': True}
TOPK = {'kind': 'topk', 'max_det': 300, 'agnostic': False}


def write_model(root: Path, name: str, post: dict[str, Any], task: str = 'detect') -> None:
    """``root/name/1/model.json`` of a detector whose head is ``post``."""
    folder = root / name / '1'
    folder.mkdir(parents=True)
    (folder / 'model.json').write_text(json.dumps({'task': task, 'spec': {'postprocess': post}}))


def install_store(
    monkeypatch: pytest.MonkeyPatch, models: Path, served: dict[str, dict[str, Any]]
) -> dict[str, SuppressionSettings]:
    """The model repository at ``models`` holding ``served`` (name to postprocess), and the stored
    settings as the returned dict in place of the table."""
    monkeypatch.setenv('OP_MODEL_REPO', str(models))
    for name, post in served.items():
        write_model(models, name, post)
    rows: dict[str, SuppressionSettings] = {}

    async def stored(_session: Any, names: list[str]) -> dict[str, SuppressionSettings]:
        return {m: rows[m] for m in names if m in rows}

    async def write(_session: Any, name: str, settings: SuppressionSettings) -> None:
        if settings.is_empty:
            rows.pop(name, None)
        else:
            rows[name] = settings

    @contextlib.asynccontextmanager
    async def scope(_session: Any, _reason: str) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(service, 'stored', stored)
    monkeypatch.setattr(service.repo, 'write', write)
    monkeypatch.setattr(service, 'deployment_tx', scope)
    return rows


@contextlib.contextmanager
def no_session() -> Iterator[None]:
    """Requests get no database session (the stored rows are the dict of :func:`install_store`)."""
    from src.main import app

    async def nothing() -> None:
        return None

    app.dependency_overrides[get_db] = nothing
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_db, None)
