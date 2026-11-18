"""The picture routes over a fake OpenSearch: one image, its items, and the store the engine writes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from _curation_app import mount_curation_routers
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opensearchpy.exceptions import NotFoundError

from src.config.curation_accessors import images_index, items_index


if TYPE_CHECKING:
    from collections.abc import Mapping

BASE = '/curation/projects/default'


class PictureOpenSearch:
    """``get`` of the images and items indexes, the only calls the picture routes make."""

    def __init__(
        self, images: Mapping[str, dict[str, Any]], items: Mapping[str, dict[str, Any]]
    ) -> None:
        self.images = dict(images)
        self.items = dict(items)

    async def get(
        self, index: str, id: str, _source_includes: list[str] | None = None
    ) -> dict[str, Any]:
        docs = self.images if index == images_index() else self.items
        if index not in (images_index(), items_index()) or id not in docs:
            raise NotFoundError(404, 'not_found', {'_index': index, '_id': id, 'found': False})
        return {'_source': docs[id], 'found': True}


def picture_client(opensearch: PictureOpenSearch) -> TestClient:
    from src.routers.curation import images as images_mod

    app = FastAPI()
    mount_curation_routers(app, images_mod.router, images_mod.crops_router)
    app.dependency_overrides[images_mod._raw_opensearch_dep] = lambda: opensearch
    return TestClient(app)
