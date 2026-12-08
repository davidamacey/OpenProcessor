"""One assist chunk on the record: the class answer is an opinion row only for an item whose class is
not locked, and every answer (a locked item's too) is an assist answer row; attributes never touch the
class; box attributes go to the item's assist answer.

The record's statements are tested where they are written (``tests/curation/test_vlm_record_write.py``,
``tests/db``); here the seams are the world's doubles, so what is asserted is what the chunk sends to
which writer.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from curation.assist_loop_fakes import CREATED_AT, FakeVlm, World, make_world
from src.db.repos.photo_reads import CropSource, PhotoSource
from src.db.repos.region_fp_rows import ItemBoxRow
from src.services.curation.assist import box_attributes
from src.services.curation.assist.chunk import process_chunk
from src.services.curation.assist.slot_write import RunMeta
from src.services.curation.vlm_class_batch import class_context
from src.services.labeling.vlm_models import AttributeValue, VlmAttributesPrediction


pytestmark = pytest.mark.asyncio

META = RunMeta(str(uuid.UUID(int=7)), CREATED_AT, 'fake-vlm@1', 'fake-vlm', 'generic', 3)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = make_world(monkeypatch)
    w.add_item('free', 1, 'car')
    w.add_item('human', 1, 'car', class_id=1, class_name='truck', class_source='human')
    w.add_item('import', 1, 'car', class_source='external_label', class_validated=True)
    w.add_item('held', 1, 'car', test_holdout=True)
    return w


@pytest.mark.usefixtures('readable_crops')
async def test_an_unlocked_item_gets_an_opinion_and_an_assist_answer(world: World) -> None:
    ctx = await class_context(FakeVlm(world.truth), revision=None)

    out = await process_chunk(ctx, ['free'], classify=True, attributes=False, meta=META)

    assert (out.predicted, out.updated, out.locked_suggest_only, out.items_written) == (1, 1, 0, 1)
    assert world.doc('free')['class_name'] == 'car'
    answer = world.assist_answers['free']
    assert (answer['class_name'], answer['class_confidence']) == ('car', 'high')
    assert answer['run_id'] == uuid.UUID(META.run_id)


@pytest.mark.usefixtures('readable_crops')
async def test_a_locked_item_is_asked_and_keeps_its_answer_but_gets_no_class_opinion(
    world: World,
) -> None:
    ctx = await class_context(FakeVlm(world.truth), revision=None)

    out = await process_chunk(
        ctx, ['free', 'human', 'import', 'held'], classify=True, attributes=False, meta=META
    )

    assert (out.predicted, out.updated, out.locked_suggest_only) == (4, 1, 3)
    assert out.items_written == 4
    assert (world.doc('human')['class_name'], world.doc('human')['class_source']) == (
        'truck',
        'human',
    )
    assert world.doc('import')['class_source'] == 'external_label'
    assert world.doc('held')['class_source'] == 'item_proposal'
    for crop_id in ('human', 'import', 'held'):
        assert world.assist_answers[crop_id]['class_name'] == 'car', 'the disagreement is visible'


class _AttributeVlm(FakeVlm):
    async def attributes_batch(self, crops: list[Any], **_kw: Any) -> list[Any]:
        return [
            VlmAttributesPrediction(
                img_id=c.img_id,
                attributes={'make': AttributeValue(value='acme', confidence='high')},
            )
            for c in crops
        ]


@pytest.mark.usefixtures('readable_crops')
async def test_attributes_only_write_the_answer_and_never_a_class(world: World) -> None:
    ctx = await class_context(_AttributeVlm(world.truth), revision=None)

    out = await process_chunk(ctx, ['free', 'human'], classify=False, attributes=True, meta=META)

    assert (out.predicted, out.updated, out.items_written) == (2, 0, 2)
    for crop_id in ('free', 'human'):
        answer = world.assist_answers[crop_id]
        assert answer['class_name'] is None
        assert answer['attributes'] == [{'key': 'make', 'value': 'acme', 'confidence': 'high'}]
    assert world.doc('free')['class_source'] == 'item_proposal'


@pytest.mark.usefixtures('readable_crops')
async def test_a_crop_with_no_item_is_not_asked(world: World) -> None:
    ctx = await class_context(FakeVlm(world.truth), revision=None)

    out = await process_chunk(ctx, ['ghost'], classify=True, attributes=False, meta=META)

    assert (out.predicted, out.items_written) == (0, 0)
    assert world.assist_answers == {}


# ---------------------------------------------------------------- box attributes


class _BoxVlm:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def attributes_batch(self, crops: list[Any], *, applies_to: str) -> list[Any]:
        assert applies_to == 'box'
        self.sent += [c.img_id for c in crops]
        return [
            VlmAttributesPrediction(
                img_id=c.img_id,
                attributes={'rim': AttributeValue(value='alloy', confidence='high')},
            )
            for c in crops
        ]


async def test_box_attributes_are_asked_for_the_named_boxes_and_written_by_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[dict[str, Any]] = []

    async def read_crops(ids: Any) -> dict[str, CropSource]:
        photo = PhotoSource(1, 'img', 'a/b.jpg', 1, '00', None, 10, 10)
        return {c: CropSource(photo, 5, (0.1, 0.1, 0.9, 0.9), None, None) for c in ids if c == 'c1'}

    async def read_item_boxes(_keys: Any) -> dict[int, list[ItemBoxRow]]:
        box = (0.1, 0.1, 0.4, 0.4)
        return {5: [ItemBoxRow(5, 50 + n, f'b{n}', 'proposed', box, 1, False, 1) for n in (1, 2)]}

    async def vlm_crop_jpegs(requests: Any) -> dict[str, bytes]:
        return {r.key: b'jpeg' for r in requests}

    async def write_box_attributes(meta: RunMeta, by_crop: Any) -> int:
        written.append({'meta': meta, 'by_crop': by_crop})
        return len(by_crop)

    monkeypatch.setattr(box_attributes, 'read_crops', read_crops)
    monkeypatch.setattr(box_attributes, 'read_item_boxes', read_item_boxes)
    monkeypatch.setattr(box_attributes, 'vlm_crop_jpegs', vlm_crop_jpegs)
    monkeypatch.setattr(box_attributes, 'derived_photo', lambda _p: object())
    monkeypatch.setattr(box_attributes, 'write_assist_box_attributes', write_box_attributes)
    labeler = _BoxVlm()

    out = await box_attributes.box_attributes_chunk(
        labeler, ['c1'], box_ids={'c1': ['b2', 'gone']}, meta=META
    )

    assert labeler.sent == ['c1#b2'], 'a box the item no longer has is not asked'
    assert out.items_written == 1
    (call,) = written
    assert call['meta'] is META
    assert call['by_crop'] == {
        'c1': {'b2': [{'key': 'rim', 'value': 'alloy', 'confidence': 'high'}]}
    }
