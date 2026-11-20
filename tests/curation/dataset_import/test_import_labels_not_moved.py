"""A dataset import that carries labels is refused until lane S7a writes import labels as claims on
the record; an import without labels ingests its photos as any upload does (ruling 6 of lane
S1a-ii)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.services.curation.dataset_import import chunk


def _entry() -> Any:
    return SimpleNamespace(
        source_stem='a', rel_path='images/a.jpg', split='train', label_state='labeled'
    )


@pytest.fixture
def ingested(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The entries that reached the photo ingest; the rest of the import is not run here."""
    reached: list[Any] = []

    async def ingest(_ctx: Any, entry: Any, _stored: Any) -> Any:
        reached.append(entry)
        raise LookupError('stop after the photo ingest')

    monkeypatch.setattr(chunk, '_resolve_stem', lambda _ctx, entry: entry)
    monkeypatch.setattr(chunk, '_ingest_entry_image', ingest)
    return reached


@pytest.mark.parametrize('labels', ['items', 'regions'])
@pytest.mark.asyncio
async def test_an_entry_with_labels_is_refused_before_its_photo_is_ingested(
    monkeypatch: pytest.MonkeyPatch, ingested: list[Any], labels: str
) -> None:
    boxes = SimpleNamespace(items=[], regions=[])
    getattr(boxes, labels).append(object())
    monkeypatch.setattr(chunk, 'split_boxes', lambda _ctx, _entry: boxes)
    ctx: Any = SimpleNamespace(freeze_test=False)

    with pytest.raises(RequestRejectedError) as refused:
        await chunk._import_one(ctx, _entry(), None)

    assert refused.value.status_code == 409
    assert refused.value.detail['error'] == 'import_labels_not_moved'
    assert 'S7a' in refused.value.detail['message']
    assert ingested == []


@pytest.mark.asyncio
async def test_an_entry_without_labels_goes_on_to_its_photo(
    monkeypatch: pytest.MonkeyPatch, ingested: list[Any]
) -> None:
    monkeypatch.setattr(
        chunk, 'split_boxes', lambda _ctx, _entry: SimpleNamespace(items=[], regions=[])
    )
    ctx: Any = SimpleNamespace(freeze_test=False)

    with pytest.raises(LookupError):
        await chunk._import_one(ctx, _entry(), None)

    assert len(ingested) == 1
