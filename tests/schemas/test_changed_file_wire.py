"""Wire facts of the changed-file plan (docs/design/changed_file_same_photo_plan.md, sections 4 and 6):
the refresh fields on the ingest results, the ``c`` content cache key on every picture route, the
neighbours' thumbnail urls and the phone row's ``content_etag``."""

from __future__ import annotations

import pytest
from fastapi import APIRouter
from fastapi.routing import APIRoute
from pydantic import BaseModel

from src.routers.curation import images, library_people, library_photos, phone
from src.routers.curation._common import router as common_router
from src.routers.curation._common_models import IngestImageResponse, image_response
from src.routers.curation.sharing import link, recipient
from src.schemas.curation.internal_ingest import CorePhoto
from src.schemas.curation.library_organise import PhotoNeighbours
from src.schemas.curation.library_people import FaceThumbnailQuery
from src.schemas.curation.phone import PhotoRow
from src.services.curation.ingest_models import IngestResult


def _query_names(router: APIRouter, path: str) -> set[str]:
    routes = [r for r in router.routes if isinstance(r, APIRoute) and r.path == path]
    assert len(routes) == 1, path
    names: set[str] = set()
    for param in routes[0].dependant.query_params:
        model = param.field_info.annotation
        # A query model (FastAPI 'Query Parameter Models') carries its parameters as its fields.
        if isinstance(model, type) and issubclass(model, BaseModel):
            names |= set(model.model_fields)
        else:
            names.add(param.name)
    return names


# (router, path of a route that serves a photo, face, crop or share picture)
PICTURE_ROUTES = [
    (images.router, '/images/{image_id}/file'),
    (images.router, '/images/{image_id}/thumbnail'),
    (images.crops_router, '/crops/{crop_id}/thumbnail'),
    (images.crops_router, '/crops/{crop_id}/preview'),
    (images.crops_router, '/crops/{crop_id}/region_thumbnail'),
    (common_router, '/library/photos/{image_id}/preview'),
    (common_router, '/library/photos/{image_id}/files/{role}'),
    (common_router, '/library/faces/{face_id}/thumbnail'),
    (common_router, '/library/phone/photos/{image_id}/thumbnail'),
    (common_router, '/library/phone/photos/{image_id}/preview'),
    (common_router, '/library/phone/photos/{image_id}/original'),
    (link.visitor_router, '/{link_id}/photos/{image_id}/thumbnail'),
    (link.visitor_router, '/{link_id}/photos/{image_id}/preview'),
    (link.visitor_router, '/{link_id}/photos/{image_id}/full'),
    (recipient.partner_router, '/partners/{partner_id}/photos/{image_id}/thumbnail'),
    (recipient.partner_router, '/partners/{partner_id}/photos/{image_id}/preview'),
    (recipient.partner_router, '/partners/{partner_id}/photos/{image_id}/full'),
    (recipient.router, '/shared/albums/{share_id}/photos/{image_id}/thumbnail'),
    (recipient.router, '/shared/albums/{share_id}/photos/{image_id}/preview'),
    (recipient.router, '/shared/albums/{share_id}/photos/{image_id}/full'),
]


@pytest.mark.parametrize(('router', 'path'), PICTURE_ROUTES, ids=[p for _, p in PICTURE_ROUTES])
def test_picture_route_accepts_the_cache_key(router: APIRouter, path: str) -> None:
    assert 'c' in _query_names(router, path)


def test_modules_imported_for_their_routes() -> None:
    assert library_people.router is common_router
    assert library_photos.router is common_router
    assert phone.router is common_router


def test_ingest_results_carry_the_refresh_facts() -> None:
    plain = IngestResult()
    assert (plain.refreshed, plain.human_geometry_kept) == (False, 0)
    wire = image_response(IngestResult(refreshed=True, human_geometry_kept=2))
    assert (wire.refreshed, wire.human_geometry_kept) == (True, 2)
    assert IngestImageResponse(status='success', image_path='p').refreshed is False
    core = CorePhoto(status='success', image_id='a', refreshed=True, human_geometry_kept=1)
    assert (core.refreshed, core.human_geometry_kept) == (True, 1)
    assert (CorePhoto(status='failed', image_id='a').refreshed) is False


def test_neighbours_carry_thumbnail_urls() -> None:
    n = PhotoNeighbours(
        before=['b'],
        after=['a'],
        before_thumbnail_urls=['/b?c=1'],
        after_thumbnail_urls=['/a?c=2'],
        position=0,
        total=3,
    )
    assert (n.before_thumbnail_urls, n.after_thumbnail_urls) == (['/b?c=1'], ['/a?c=2'])
    assert PhotoNeighbours(before=[], after=[], position=0, total=0).after_thumbnail_urls == []


def test_phone_photo_row_carries_content_etag() -> None:
    fields = PhotoRow.model_fields
    assert 'content_etag' in fields
    assert fields['content_etag'].is_required() is False


def test_source_backfill_accepts_the_source_version_step() -> None:
    from src.schemas.curation.source_backfill import SourceBackfillRequest

    body = SourceBackfillRequest(steps=['source_version'])
    assert body.steps == ['source_version']
    with pytest.raises(ValueError, match='steps'):
        SourceBackfillRequest(steps=['nonsense'])


def test_face_thumbnail_query_model_takes_the_cache_key() -> None:
    # The route reads its query through a forbid-extra model, so `c` must be a field of that model:
    # a separate parameter beside it is refused as an extra field and the served url answers 422.
    assert FaceThumbnailQuery.model_validate({'size': 160, 'c': '0123456789ab'}).size == 160
