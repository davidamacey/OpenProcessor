"""The picture routes over a scripted record: one image, its items, and the store the engine writes.

The lookups the routes make of the database (`find_photo`, `find_crop`, `find_region_box`) answer
from documents here; what they read is tested by tests/storage and tests/db."""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from _curation_app import mount_curation_routers
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.db_session import get_db
from src.core.exceptions import RequestRejectedError
from src.domain.region_boxes import read_boxes
from src.services.curation.derived_files import DerivedPhoto


if TYPE_CHECKING:
    from collections.abc import Mapping

    import pytest

BASE = '/curation/projects/default'
PROJECT = uuid.UUID(int=1)


class PictureWorld:
    """``images`` by image id and ``items`` by crop id, as the documents of the old index held
    them (``image_path``, ``width``, ``height``, ``bbox_norm``, region boxes)."""

    def __init__(
        self, images: Mapping[str, dict[str, Any]], items: Mapping[str, dict[str, Any]]
    ) -> None:
        self.images = dict(images)
        self.items = dict(items)

    def _photo(self, image_id: str, doc: dict[str, Any]) -> Any:
        return SimpleNamespace(
            image_id=image_id,
            image_path=doc['image_path'],
            storage_key=doc.get('storage_key'),
            width=doc.get('width') or 0,
            height=doc.get('height') or 0,
        )

    async def find_photo(self, _session: Any, _project: Any, image_id: str) -> Any:
        if image_id not in self.images:
            raise RequestRejectedError(status_code=404, detail=f'image not found: {image_id}')
        return self._photo(image_id, self.images[image_id])

    async def find_crop(self, _session: Any, _project: Any, crop_id: str) -> Any:
        doc = self.items.get(crop_id)
        if doc is None:
            raise RequestRejectedError(status_code=404, detail=f'crop not found: {crop_id}')
        image_id = str(doc.get('image_id') or '')
        stored = {**doc, **self.images.get(image_id, {})}
        return SimpleNamespace(
            photo=self._photo(image_id, stored),
            item_key=crop_id,
            bbox=tuple(doc['bbox_norm']),
            geometry_revision=0,
        )

    async def find_region_box(
        self, _session: Any, _project: Any, item_key: str, box_id: str
    ) -> tuple[float, float, float, float] | None:
        boxes = read_boxes(self.items[item_key])
        return next((b.bbox_norm for b in boxes if b.box_id == box_id), None)


@contextlib.asynccontextmanager
async def _no_transaction(*_args: Any) -> Any:
    yield


async def _plates_shown(*_args: Any) -> bool:
    """The plate switch is read from the privacy row (tests/library/test_plate_crops_covered.py)."""
    return False


def picture_client(world: PictureWorld, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.routers.curation import images as images_mod

    app = FastAPI()
    mount_curation_routers(app, images_mod.router, images_mod.crops_router)
    app.state.world = world
    app.dependency_overrides[get_db] = lambda: object()
    monkeypatch.setattr(images_mod, 'project_tx', _no_transaction)
    monkeypatch.setattr(images_mod, 'plate_crops_covered', _plates_shown)
    monkeypatch.setattr(images_mod, 'find_photo', world.find_photo)
    monkeypatch.setattr(images_mod, 'find_crop', world.find_crop)
    monkeypatch.setattr(images_mod, 'find_region_box', world.find_region_box)
    monkeypatch.setattr(images_mod, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(
        images_mod,
        'derived_photo',
        lambda s: DerivedPhoto(s.image_id, s.image_path, storage_key=s.storage_key),
    )
    return TestClient(app)
