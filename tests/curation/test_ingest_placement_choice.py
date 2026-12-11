"""Finding F4: ``clustering`` off places nothing at ingest, asserted on the membership rows written.

The offline record keeps the serving partition out of the way (``place_new`` answers no placement). Here a
serving partition is faked at ``place_new`` and the two writers of its rows are recorded, so the test sees
the membership rows an ingest asks the database to write, not the choice that was read.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _content_fake import offline_file

from curation.ingest_fakes import _jpeg_bytes, _make_service, bound_recipe
from src.services.clustering.assign import Placement


if TYPE_CHECKING:
    from _record_fake import Record

pytestmark = pytest.mark.usefixtures('offline_photos')

PARTITION = uuid.UUID('00000000-0000-4000-8000-0000000000aa')


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The membership rows ingest writes, with a serving partition that places every item."""
    rows: list[Any] = []

    async def place_new(*_a: Any, item_ids: list[str], **_k: Any) -> list[Placement]:
        return [
            Placement(item_id, PARTITION, uuid.uuid4(), 'assigned', 0.9, 0.2)
            for item_id in item_ids
        ]

    async def insert_memberships(_session: Any, _project: Any, new: list[Any]) -> int:
        rows.extend(new)
        return len(new)

    async def tally(*_a: Any, **_k: Any) -> None:
        return None

    mod = 'src.services.curation.ingest_vectors'
    monkeypatch.setattr(f'{mod}.place_new', place_new)
    monkeypatch.setattr(f'{mod}.insert_memberships', insert_memberships)
    monkeypatch.setattr(f'{mod}.tally_placements', tally)
    return rows


async def _ingest(*stages_off: Any) -> None:
    svc, _ = _make_service(
        detections=[(0.05, 0.05, 0.4, 0.4, 0.9, 1), (0.5, 0.5, 0.9, 0.9, 0.8, 1)]
    )
    svc.recipe = bound_recipe(*stages_off)
    result = await svc.ingest_one(offline_file(_jpeg_bytes()), '/tmp/a.jpg')
    assert result.status == 'success'


@pytest.mark.asyncio
async def test_a_project_with_clustering_on_places_each_new_item(
    record_rows: Record, written: list[Any]
) -> None:
    await _ingest()
    assert len(record_rows.detections) == 2
    assert {m.partition_id for m in written} == {PARTITION}
    assert len(written) == 2


@pytest.mark.asyncio
async def test_clustering_off_writes_no_membership_row(
    record_rows: Record, written: list[Any]
) -> None:
    await _ingest('clustering')
    assert len(record_rows.detections) == 2  # the items are stored
    assert len(record_rows.vectors_of('item_space')) == 2  # with their vectors
    assert written == []


@pytest.mark.asyncio
async def test_embed_crops_off_takes_clustering_with_it(
    record_rows: Record, written: list[Any]
) -> None:
    """Clustering needs the object vectors: switching them off switches placement off too."""
    await _ingest('embed_crops')
    assert record_rows.vectors_of('item_space') == {}
    assert written == []
