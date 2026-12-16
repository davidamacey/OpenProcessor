"""One image with every item detected on it: `GET .../images/{image_id}` as a view model, and the
boxes and counts an annotation write answers with."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.project_context import project_api_base
from src.db.repos import near_dup as near_dup_repo, photo_reads
from src.db.repos.item_records import load_item_records
from src.db.session import project_tx
from src.domain.wire_ids import WireIdError, to_uuid
from src.schemas.curation.images import BoxView, ImageCounts, ImageInfo
from src.services.curation import project_features
from src.services.curation.image_boxes import detectors_of, record_box_views
from src.services.curation.image_facts import (
    file_url,
    near_dup_of,
    served_location,
    stored_file_name,
)
from src.services.curation.wire_record import serialize_records


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.item_records import ItemRecord
    from src.db.repos.near_dup import PhotoGroup


@dataclass(frozen=True)
class ImageRecords:
    photo: photo_reads.PhotoDetail
    records: list[ItemRecord]
    boxes: list[BoxView]
    groups: dict[str, PhotoGroup] | None = None


async def _image_records(
    session: AsyncSession, project_id: uuid.UUID, wanted: uuid.UUID, *, with_groups: bool = False
) -> ImageRecords | None:
    """The photo with its counts, its items by key and the detectors' names, in one transaction
    (and its near-duplicate groups when ``with_groups``); ``None`` for no such photo."""
    async with project_tx(session, project_id):
        photo = await photo_reads.photo_detail(session, project_id, wanted)
        if photo is None:
            return None
        records = await load_item_records(session, photo.item_keys, with_masks=True)
        names = await photo_reads.analyser_names(
            session,
            [r.state.detector_analyser_id for r in records if r.state.detector_analyser_id],
        )
        groups = (
            (await near_dup_repo.photo_groups(session, project_id, [photo.photo_key])).get(
                photo.photo_key
            )
            if with_groups
            else None
        )
    return ImageRecords(photo, records, record_box_views(records, names), groups)


def _counts(photo: photo_reads.PhotoDetail) -> ImageCounts:
    return ImageCounts(
        items=photo.items,
        labeled=photo.labeled,
        validated=photo.validated,
        unlabeled=photo.unlabeled,
        in_holdout=photo.in_holdout,
    )


async def written_image(
    session: AsyncSession, project_id: uuid.UUID, image_id: str
) -> tuple[list[BoxView], ImageCounts]:
    """The boxes an image draws and its served counts as stored now: the answer of an annotation
    write (the image exists: the write just changed one of its items)."""
    found = await _image_records(session, project_id, to_uuid(image_id))
    if found is None:
        raise LookupError(image_id)
    return found.boxes, _counts(found.photo)


async def image_detail(
    session: AsyncSession, project_id: uuid.UUID, image_id: str, policy: str
) -> dict[str, Any] | None:
    """``{image, counts, items, boxes, detectors, items_truncated}`` or ``None`` for an unknown image.

    Items are wire items ordered by ``crop_rank_in_image``, at most 500; ``boxes`` draws every
    one of them (excluded and held-out items included, each with its own tone)."""
    try:
        wanted = to_uuid(image_id)
    except WireIdError:
        return None
    found = await _image_records(session, project_id, wanted, with_groups=True)
    if found is None:
        return None
    photo, records, boxes = found.photo, found.records, found.boxes
    taken = photo.taken_utc or photo.taken_local
    info = ImageInfo(
        image_id=photo.image_id,
        file_name=stored_file_name(
            photo.source_identifier, photo.storage_key, taken=photo.taken_local
        ),
        file_url=file_url(project_api_base(), photo.image_id, photo.cache_key),
        width=photo.width,
        height=photo.height,
        source=photo.source,
        indexed_at=photo.created_at.isoformat(),
        taken_at=None if taken is None else taken.isoformat(),
        location=served_location(photo.lat, photo.lon, photo.location_precision, policy),
        dataset_split=photo.dataset_split,
        in_holdout=photo.in_holdout > 0,
        near_dup=near_dup_of(found.groups),
    )
    counts = _counts(photo)
    return {
        'image': info.model_dump(mode='json'),
        'counts': counts.model_dump(mode='json'),
        'items': serialize_records(records, probe_floor=await project_features.probe_floor()),
        'boxes': [b.model_dump(mode='json') for b in boxes],
        'detectors': [d.model_dump(mode='json') for d in detectors_of(boxes)],
        'items_truncated': photo.items_total > len(photo.item_keys),
    }
