"""Box attributes: the pack's `box` attributes reported for chosen boxes.

Each box is sent as its own close-up. The answers are written under
``assist.boxes[]`` (keyed by ``box_id``), never into the box itself, so the fixed
``RegionBox`` keys and the lock rule are untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.clients.curation_opensearch.crops import mget_crops
from src.config.curation_accessors import items_index
from src.config.region_fields import get_region_fields
from src.core.logging import get_logger
from src.services.curation.assist.chunk import ChunkOutcome
from src.services.curation.assist.slot_write import RunMeta, write_box_attributes
from src.services.curation.derived_files import DerivedPhoto
from src.services.curation.vlm_batch import CropRequest, vlm_crop_jpegs
from src.services.labeling.vlm_models import ItemCrop


if TYPE_CHECKING:
    from opensearchpy import AsyncOpenSearch

logger = get_logger(__name__)

_SEP = '#'


async def box_attributes_chunk(
    opensearch: AsyncOpenSearch,
    labeler: Any,
    ids: list[str],
    *,
    box_ids: dict[str, list[str]],
    meta: RunMeta,
) -> ChunkOutcome:
    out = ChunkOutcome()
    F = get_region_fields()
    docs = await mget_crops(
        opensearch, ids, index=items_index(), source_includes=[F.boxes, 'image_id', 'image_path']
    )
    crops: list[ItemCrop] = []
    from src.domain.region_boxes import read_boxes

    requests: list[CropRequest] = []
    for crop_id in ids:
        src = (docs.get(crop_id) or {}).get('_source') or {}
        stored = {b.box_id: b for b in read_boxes(src, F)}
        if not src.get('image_id') or not src.get('image_path'):
            continue
        photo = DerivedPhoto(src['image_id'], src['image_path'])
        for box_id in box_ids.get(crop_id, []):
            box = stored.get(box_id)
            if box is not None:
                requests.append(CropRequest(f'{crop_id}{_SEP}{box_id}', photo, box.bbox_norm))
    jpegs = await vlm_crop_jpegs(requests)
    for request in requests:
        if request.key in jpegs:
            crops.append(ItemCrop(img_id=request.key, jpeg_bytes=jpegs[request.key]))
        else:
            out.unreadable += 1
    if not crops:
        return out
    preds = await labeler.attributes_batch(crops, applies_to='box')
    out.predicted += len(preds)
    out.failed += sum(1 for p in preds if p.failure == 'request_failed')
    by_crop: dict[str, dict[str, list[dict[str, str]]]] = {}
    for p in preds:
        if p.failure is not None:
            continue
        crop_id, _, box_id = p.img_id.partition(_SEP)
        out.invalid_values += p.invalid_values
        by_crop.setdefault(crop_id, {})[box_id] = [
            {'key': k, 'value': a.value, 'confidence': a.confidence}
            for k, a in p.attributes.items()
        ]
    out.items_written = await write_box_attributes(opensearch, meta, by_crop)
    return out


__all__ = ['box_attributes_chunk']
