"""What the wire says about an item's box: the thumbnail URL carries the token of the box."""

from __future__ import annotations

from typing import Any

from src.domain.item_geometry import crop_revision
from src.services.curation.wire import serialize_record
from tests.curation.test_wire_record import _record, _state


def _wire(**state: Any) -> dict[str, Any]:
    return serialize_record(_record(state=_state(**state)), api_prefix='/p')


def test_thumbnail_url_carries_the_token_of_the_box_not_the_edit_counter() -> None:
    box = [0.1, 0.1, 0.5, 0.5]
    token = crop_revision(box)
    first = _wire(bbox=box)
    crop_id = first['crop_id']
    assert first['thumbnail_url'] == f'/p/crops/{crop_id}/thumbnail?v={token}&c=aaaaaaaaaaaa'
    again = _wire(bbox=box, geometry_revision=9)
    assert again['thumbnail_url'] == f'/p/crops/{crop_id}/thumbnail?v={token}&c=aaaaaaaaaaaa'
    moved = _wire(bbox=[0.12, 0.1, 0.52, 0.5])
    assert moved['thumbnail_url'] != again['thumbnail_url']
