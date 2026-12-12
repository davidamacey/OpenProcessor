"""The time of a copied still in its video rides with the provenance row (plan 13, card VC7): the insert names it and
the item wire reads it. Pure statements, no database."""

from __future__ import annotations

import uuid

from src.db.repos.photo_provenance import NewProvenance, _values, item_wire_provenance_statement
from src.domain.wire_ids import to_wire


def test_a_row_carries_the_time_of_its_still_and_a_photo_row_has_none() -> None:
    image = to_wire(uuid.UUID(int=9))
    still = NewProvenance(
        4, 'combine', origin_project_slug='lib', origin_image_id=image, origin_t_s=12.5
    )
    assert _values(uuid.UUID(int=1), still)['origin_t_s'] == 12.5
    plain = NewProvenance(4, 'combine', origin_project_slug='lib', origin_image_id=image)
    assert _values(uuid.UUID(int=1), plain)['origin_t_s'] is None


def test_the_item_wire_reads_the_still_time_with_the_origin() -> None:
    columns = [c.name for c in item_wire_provenance_statement([1]).selected_columns]
    assert 'origin_t_s' in columns
