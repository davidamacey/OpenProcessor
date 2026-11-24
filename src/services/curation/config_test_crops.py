"""Stored-crop read for the pack and region-profile test routes: the item's typed record, the
photo it is cut from and its box. Nothing here writes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.db.session import async_session_factory
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.services.curation.crop_listing import crop_records_by_ids
from src.services.curation.image_serving import derived_photo, find_photo
from src.services.curation.wire_record import record_box, text_shown


if TYPE_CHECKING:
    from src.db.repos.item_records import ItemRecord
    from src.services.curation.derived_files import DerivedPhoto


@dataclass(frozen=True)
class StoredCrop:
    """One crop of a test run."""

    record: ItemRecord
    #: The photo the item is cut from.
    photo: DerivedPhoto
    bbox: tuple[float, float, float, float]


def stored_source(record: ItemRecord) -> dict[str, Any]:
    """The fields of the item the test runs reason over (its class, its box and its region list),
    under the names the box-pass and verify planners read."""
    s = record.state
    shown = text_shown(record)
    boxes = [record_box(b, text_shown=shown) for b in record.boxes]
    box_numbers = [int(b.box_id[1:]) for b in boxes if b.box_id[1:].isdigit()]
    return {
        'crop_id': to_wire(record.crop_id),
        'image_id': to_wire(record.image_id),
        'bbox_norm': list(s.bbox),
        'class_id': s.class_id,
        'class_name': record.class_name or '',
        'class_source': s.class_source or '',
        'label_source': s.label_source or '',
        'class_validated': s.class_validated,
        'confidence': float(s.class_confidence or 0.0),
        'test_holdout': s.holdout,
        'region_status': s.region_status,
        'region_validated': s.region_validated,
        'region_verifier': s.region_verifier,
        'region_label_source': s.region_label_source,
        'region_boxes': [b.to_doc() for b in boxes],
        'region_revision': s.region_revision,
        'region_box_seq': max(box_numbers, default=0),
    }


async def fetch_test_crops(crop_ids: list[str]) -> dict[str, StoredCrop]:
    """The bound project's crops among ``crop_ids`` by wire id; an id with no item is absent.

    Raises:
        RequestRejectedError: 404 when a crop's photo is on no reachable root."""
    wanted = []
    for crop_id in crop_ids:
        try:
            wanted.append(to_uuid(crop_id))
        except WireIdError:
            continue
    project = current_project_id()
    async with async_session_factory()() as session:
        records = await crop_records_by_ids(session, project, wanted)
        out: dict[str, StoredCrop] = {}
        for record in records:
            photo = derived_photo(await find_photo(session, project, to_wire(record.image_id)))
            box = record.state.bbox
            out[to_wire(record.crop_id)] = StoredCrop(
                record, photo, (box[0], box[1], box[2], box[3])
            )
    return out
