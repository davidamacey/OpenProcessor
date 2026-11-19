"""One image with every item detected on it: `GET .../images/{image_id}` as a view model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from opensearchpy.exceptions import NotFoundError

from src.config.curation_accessors import images_index, items_index
from src.config.project_context import project_api_base
from src.db.repos import photo_reads
from src.db.repos.item_records import load_item_records
from src.db.session import project_tx
from src.domain.wire_ids import WireIdError, to_uuid
from src.schemas.curation.images import BoxView, ImageCounts, ImageInfo
from src.services.curation.image_boxes import boxes_of, detectors_of, record_box_views
from src.services.curation.image_counts import item_facts
from src.services.curation.image_facts import file_url, served_location, stored_file_name
from src.services.curation.wire import item_context_source_excludes
from src.services.curation.wire_record import serialize_records
from src.services.embedding_spaces.readers import vector_source_excludes


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

ITEMS_MAX: Final = 500


async def image_source(opensearch: Any, image_id: str, fields: list[str]) -> dict[str, Any] | None:
    """The bound project's images-index document ``image_id`` (just ``fields``); ``None`` when it
    holds no such image."""
    try:
        resp = await opensearch.get(index=images_index(), id=image_id, _source_includes=fields)
    except NotFoundError:
        return None
    if not resp.get('found', True):
        return None
    return resp.get('_source') or {}


async def image_item_hits(opensearch: Any, image_id: str) -> dict[str, Any]:
    """The search response holding the image's items, ordered by ``crop_rank_in_image``."""
    resp: dict[str, Any] = await opensearch.search(
        index=items_index(),
        body={
            'size': ITEMS_MAX,
            'track_total_hits': True,
            'query': {'term': {'image_id': image_id}},
            'sort': [{'crop_rank_in_image': {'order': 'asc', 'missing': '_last'}}],
            '_source': {'excludes': item_context_source_excludes(await vector_source_excludes())},
        },
    )
    return resp


async def boxes_and_counts(
    opensearch: Any, image_id: str, hits: list[dict[str, Any]]
) -> tuple[list[BoxView], ImageCounts]:
    """The boxes an image draws (every item in ``hits``, excluded and held-out ones with their own
    tone) and its served counts."""
    boxes = boxes_of((str(h.get('_id') or ''), h.get('_source') or {}) for h in hits)
    counts = (await item_facts(opensearch, [image_id], include_test=True, box_limit=0))[
        image_id
    ].counts
    return boxes, counts


async def image_boxes_and_counts(
    opensearch: Any, image_id: str
) -> tuple[list[BoxView], ImageCounts]:
    """:func:`boxes_and_counts` for the image as stored now (the response of an annotation write)."""
    resp = await image_item_hits(opensearch, image_id)
    return await boxes_and_counts(opensearch, image_id, resp['hits']['hits'])


async def image_detail(
    session: AsyncSession, project_id: uuid.UUID, image_id: str, policy: str
) -> dict[str, Any] | None:
    """``{image, counts, items, boxes, detectors, items_truncated}`` or ``None`` for an unknown image.

    Items are wire items ordered by ``crop_rank_in_image``, at most 500; ``boxes`` draws every
    one of them (excluded and held-out items included, each with its own tone). One transaction:
    the photo with its counts, then its items by key, then the detectors' names."""
    try:
        wanted = to_uuid(image_id)
    except WireIdError:
        return None
    async with project_tx(session, project_id):
        photo = await photo_reads.photo_detail(session, project_id, wanted)
        if photo is None:
            return None
        records = await load_item_records(session, photo.item_keys, with_masks=True)
        names = await photo_reads.analyser_names(
            session,
            [r.state.detector_analyser_id for r in records if r.state.detector_analyser_id],
        )
    boxes = record_box_views(records, names)
    taken = photo.taken_utc or photo.taken_local
    info = ImageInfo(
        image_id=photo.image_id,
        file_name=stored_file_name(photo.source_identifier, photo.storage_key),
        file_url=file_url(project_api_base(), photo.image_id),
        width=photo.width,
        height=photo.height,
        source=photo.source,
        indexed_at=photo.created_at.isoformat(),
        taken_at=None if taken is None else taken.isoformat(),
        location=served_location(photo.lat, photo.lon, photo.location_precision, policy),
        dataset_split=photo.dataset_split,
        in_holdout=photo.in_holdout > 0,
        near_dup=None,
    )
    counts = ImageCounts(
        items=photo.items,
        labeled=photo.labeled,
        validated=photo.validated,
        unlabeled=photo.unlabeled,
        in_holdout=photo.in_holdout,
    )
    return {
        'image': info.model_dump(mode='json'),
        'counts': counts.model_dump(mode='json'),
        'items': serialize_records(records),
        'boxes': [b.model_dump(mode='json') for b in boxes],
        'detectors': [d.model_dump(mode='json') for d in detectors_of(boxes)],
        'items_truncated': photo.items_total > len(photo.item_keys),
    }
