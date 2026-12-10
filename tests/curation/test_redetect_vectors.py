"""A re-run of a stored photo rewrites the vector of a kept item whose box token moved (GEOREV).

The token of an item's vector is ``crop_revision`` of the box the fold gave it (15a section 6.1). A
re-detect that keeps an item (its claim found the new detection again) can move that box; its old
vector then stands for another box and must be replaced, or deleted with a gap. Offline, on the
in-memory record of ``tests/_record_fake.py``; the statements are ``tests/db/test_rerun_restores_state.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from curation.ingest_fakes import bound_recipe
from src.config import DetectionProfile
from src.domain.embedding_state import EMBEDDED
from src.domain.item_geometry import crop_revision
from src.services.curation.ingest_index import ImageContext, PreparedImage, Replaces, commit_group
from src.services.curation.ingest_policy import EmbeddingPolicy, IngestPolicy
from src.services.curation.item_doc import DetectedItem


if TYPE_CHECKING:
    from _record_fake import Record

DETECTOR = ('det-a', '1')
OLD, NEW = [0.1, 0.1, 0.3, 0.3], [0.5, 0.5, 0.7, 0.7]
IMAGE = 'a' * 32


def _service() -> Any:
    async def location_policy() -> str:
        return 'drop'

    profile = DetectionProfile(
        name='primary',
        detector_model=DETECTOR[0],
        detector_version=DETECTOR[1],
        assigns_class=True,
        input_size=640,
        confidence_floor=0.25,
    )
    return SimpleNamespace(
        profile=profile,
        later_profiles=(),
        suppression={},
        policy=IngestPolicy(embedding=EmbeddingPolicy(mode='all')),
        location_policy=location_policy,
        recipe=bound_recipe(),
    )


def _item(vector: float | None) -> DetectedItem:
    item = DetectedItem(
        bbox_pixel=(0.0, 0.0, 1.0, 1.0),
        score=0.9,
        class_id=1,
        class_name='car',
        box_detector=DETECTOR[0],
        box_detector_version=DETECTOR[1],
    )
    item.pe_embedding = None if vector is None else np.full(3, vector, np.float32)
    item.embedding_state = EMBEDDED if vector is not None else 'failed'
    return item


def _prepared(
    image_id: str, boxes: dict[str, list[float]], vector: float | None = 0.5
) -> PreparedImage:
    """A re-run of the stored photo ``image_id`` that found one object per entry of ``boxes``."""
    ctx = ImageContext(
        image_id=image_id,
        image_path='/p/a.jpg',
        created=False,
        width=400,
        height=300,
        imohash='ab' * 8,
        content=cast('Any', SimpleNamespace(imohash='ab' * 8, sha256='cd' * 32, size=1)),
        source='reprocess',
        gpu_frame=cast('Any', SimpleNamespace(frame=1, storage_key='k', grid_key='g')),
        decode_route='gpu',
    )
    items = [_item(vector) for _ in boxes]
    return PreparedImage(
        ctx, items, list(boxes), list(boxes.values()), 100.0, [50.0] * len(items),
        None, [], None, None, Replaces(detectors=True),
    )  # fmt: skip


def _stored(record: Record, crop_id: str, box: list[float], *, vector: list[float] | None) -> int:
    """A stored photo with one item whose vector stands against ``box``."""
    photo = record.photo_keys.setdefault(IMAGE, record._key())
    key = record._key()
    record.items[crop_id] = (key, photo)
    record.boxes[key] = box
    if vector is not None:
        record.vectors.setdefault('item_space', {})[key] = vector
    return key


@pytest.mark.asyncio
async def test_a_kept_item_whose_box_moved_gets_the_new_vector_against_the_new_token(
    record_rows: Record,
) -> None:
    key = _stored(record_rows, 'kept', OLD, vector=[9.0, 9.0, 9.0])

    [outcome] = await commit_group(_service(), [_prepared(IMAGE, {'kept': NEW})])

    assert outcome.result.status == 'success'
    assert record_rows.vectors_of('item_space')[key] == [0.5, 0.5, 0.5]
    assert record_rows.replaced['item_space'] == {key: crop_revision(NEW)}


@pytest.mark.asyncio
async def test_a_kept_item_whose_box_did_not_move_gets_no_vector_write(
    record_rows: Record,
) -> None:
    key = _stored(record_rows, 'kept', OLD, vector=[9.0, 9.0, 9.0])

    await commit_group(_service(), [_prepared(IMAGE, {'kept': OLD})])

    assert record_rows.vectors_of('item_space')[key] == [9.0, 9.0, 9.0]
    assert record_rows.replaced == {}


@pytest.mark.asyncio
async def test_a_kept_item_a_person_moved_keeps_its_token_and_its_vector(
    record_rows: Record,
) -> None:
    key = _stored(record_rows, 'kept', OLD, vector=[9.0, 9.0, 9.0])
    record_rows.human_boxes.add(key)

    await commit_group(_service(), [_prepared(IMAGE, {'kept': NEW})])

    assert record_rows.boxes[key] == OLD
    assert record_rows.vectors_of('item_space')[key] == [9.0, 9.0, 9.0]
    assert record_rows.replaced == {}


@pytest.mark.asyncio
async def test_a_moved_kept_item_with_no_new_vector_loses_the_old_one_and_gets_a_gap(
    record_rows: Record,
) -> None:
    key = _stored(record_rows, 'kept', OLD, vector=[9.0, 9.0, 9.0])

    await commit_group(_service(), [_prepared(IMAGE, {'kept': NEW}, vector=None)])

    assert key not in record_rows.vectors_of('item_space')
    assert record_rows.gaps_of('item_space')[key] == 'failed'


@pytest.mark.asyncio
async def test_a_created_item_still_gets_an_insert(record_rows: Record) -> None:
    _stored(record_rows, 'kept', OLD, vector=[9.0, 9.0, 9.0])

    await commit_group(_service(), [_prepared(IMAGE, {'kept': OLD, 'fresh': NEW})])

    fresh = record_rows.items['fresh'][0]
    assert record_rows.vectors_of('item_space')[fresh] == [0.5, 0.5, 0.5]
    assert record_rows.replaced == {}


@pytest.mark.asyncio
async def test_a_re_run_deletes_the_earlier_detections_of_the_detectors_before_attach(
    record_rows: Record,
) -> None:
    _stored(record_rows, 'gone', OLD, vector=None)
    record_rows.analysers[('detector', *DETECTOR)] = 77
    record_rows.detections.append(
        {'crop_id': 'gone', 'photo_key': record_rows.photo_keys[IMAGE], 'analyser_id': 77}
    )

    await commit_group(_service(), [_prepared(IMAGE, {'fresh': NEW})])

    assert record_rows.deleted_detections == ['gone']
