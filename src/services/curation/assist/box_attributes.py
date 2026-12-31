"""Box attributes: the pack's `box` attributes reported for chosen boxes.

Each box is sent as its own close-up. The answers are written into the item's assist answer
(``box_attributes``, keyed by ``box_id``), never into the box itself, so the box and the lock rule are
untouched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.services.curation.assist.box_rows import read_item_boxes
from src.services.curation.assist.chunk import ChunkOutcome
from src.services.curation.image_serving import derived_photo
from src.services.curation.vlm_batch import CropRequest, vlm_crop_jpegs
from src.services.curation.vlm_record_write import read_crops, write_assist_box_attributes
from src.services.labeling.vlm_models import ItemCrop


if TYPE_CHECKING:
    from src.services.curation.assist.slot_write import RunMeta


logger = get_logger(__name__)

_SEP = '#'


async def box_attributes_chunk(
    labeler: Any, ids: list[str], *, box_ids: dict[str, list[str]], meta: RunMeta
) -> ChunkOutcome:
    out = ChunkOutcome()
    crops_by_id = await read_crops(ids)
    boxes = await read_item_boxes([c.item_key for c in crops_by_id.values()])
    crops: list[ItemCrop] = []
    requests: list[CropRequest] = []
    for crop_id, source in crops_by_id.items():
        stored = {b.box_id: b for b in boxes.get(source.item_key, [])}
        try:
            photo = derived_photo(source.photo)
        except RequestRejectedError:
            logger.warning('assist_box_root_unreachable', crop_id=crop_id)
            continue
        for box_id in box_ids.get(crop_id, []):
            box = stored.get(box_id)
            if box is not None:
                requests.append(CropRequest(f'{crop_id}{_SEP}{box_id}', photo, box.bbox))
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
    out.failed += sum(1 for p in preds if p.failure in ('request_failed', 'refused'))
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
    out.items_written = await write_assist_box_attributes(meta, by_crop)
    return out


__all__ = ['box_attributes_chunk']
