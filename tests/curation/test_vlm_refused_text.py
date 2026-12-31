"""A provider that refuses the prompt's words (a flagged class name, a class list longer than the
context, a custom pack) refuses the probe too: no picture is marked or judged for it, and the run
reports the provider's words."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest

from curation.vlm_record_world import VlmWorld, item
from curation.vlm_refusing_endpoint import RefusingEndpoint, jpeg
from src.domain.job_failure import JobFailedError
from src.services.curation import vlm_batch
from src.services.curation.assist import verify
from src.services.labeling.vlm_attributes import AttributeSpec
from src.services.labeling.vlm_models import (
    CombinedCrop,
    CombinedTransportError,
    ItemCrop,
    VlmRequestRejectedError,
)
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


pytestmark = pytest.mark.usefixtures('vlm_env_active')

IDS = [f'c{i}' for i in range(1, 7)]
PACK = dataclasses.replace(
    GENERIC_ITEM_PACK,
    attributes=[AttributeSpec(key='colour', applies_to='item', values=['red'])],
    assist_system='s',
    assist_user_template='forbidden {class_list}{attribute_block}{n_images}',
    attributes_system='s',
    attributes_user_template='forbidden {attribute_block}{n_images}',
)


def _items() -> list[ItemCrop]:
    return [ItemCrop(img_id=cid, jpeg_bytes=jpeg(cid)) for cid in IDS]


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [400, 403])
async def test_a_refused_class_list_marks_no_picture(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    world = VlmWorld({cid: item() for cid in IDS})
    world.registry.add('widget')
    world.install(monkeypatch)

    async def photo_jpegs(group: Any, _min_side: int, _max_side: int) -> dict[str, bytes]:
        return {request.key: jpeg(request.key) for request in group}

    monkeypatch.setattr(vlm_batch, '_photo_jpegs', photo_jpegs)
    endpoint = RefusingEndpoint(refuses_text='widget', picture_status=status)

    with pytest.raises(JobFailedError, match=f'HTTP {status}.*refuses this text'):
        await vlm_batch.run_label_batch(endpoint.labeler(), IDS)

    assert world.written == {}
    assert len(endpoint.calls) == 2 + 6 + 1  # two calls of three, each alone, one probe
    assert endpoint.calls[-1] == ['neutral']


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [400, 403])
@pytest.mark.parametrize('call', ['label_item_batch', 'assist_batch', 'attributes_batch'])
async def test_refused_words_fail_the_other_class_calls(call: str, status: int) -> None:
    endpoint = RefusingEndpoint(refuses_text='forbidden', picture_status=status)
    labeler = endpoint.labeler(pack=PACK)
    args = () if call == 'attributes_batch' else (['forbidden'],)

    with pytest.raises(VlmRequestRejectedError, match=f'HTTP {status}'):
        await getattr(labeler, call)(_items(), *args)

    assert endpoint.calls[-1] == ['neutral']
    assert len(endpoint.calls) <= 6 + 6 + 1


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [400, 403])
async def test_refused_words_fail_the_region_call(status: int) -> None:
    """A region call with no reply writes nothing: no candidate box is rejected for it."""
    endpoint = RefusingEndpoint(refuses_text='forbidden', picture_status=status)
    crops = [CombinedCrop(crop_id=c, jpeg_bytes=jpeg(c), classify=True) for c in IDS]

    with pytest.raises(CombinedTransportError, match=f'HTTP {status}'):
        await endpoint.labeler(max_images_per_call=6).label_combined_batch(
            crops, class_names=['forbidden']
        )

    assert len(endpoint.calls) == 1 + 6 + 1
    assert endpoint.calls[-1] == ['neutral']


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [400, 403])
async def test_refused_words_fail_the_verify_run(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    boxes = [SimpleNamespace(box_id=n, bbox=(0.1, 0.1, 0.2, 0.2)) for n in IDS]

    async def read_crops(_ids: Any) -> dict[str, Any]:
        return {'c1': SimpleNamespace(item_key=1, photo=None)}

    async def read_boxes(_keys: Any) -> dict[int, list[Any]]:
        return {1: boxes}

    async def jpegs(requests: Any) -> dict[str, bytes]:
        return {r.key: jpeg(r.key) for r in requests}

    monkeypatch.setattr(verify, 'read_crops', read_crops)
    monkeypatch.setattr(verify, 'read_item_boxes', read_boxes)
    monkeypatch.setattr(verify, 'vlm_crop_jpegs', jpegs)
    monkeypatch.setattr(verify, 'derived_photo', lambda _p: None)
    monkeypatch.setattr(verify, 'box_is_owned', lambda _b: False)
    monkeypatch.setattr(verify, 'box_is_open', lambda _b: True)
    monkeypatch.setattr(verify, 'CropRequest', lambda key, _photo, _box: SimpleNamespace(key=key))
    endpoint = RefusingEndpoint(refuses_text='forbidden', picture_status=status)
    pack = dataclasses.replace(GENERIC_ITEM_PACK, region_user='forbidden')

    with pytest.raises(VlmRequestRejectedError, match=f'HTTP {status}'):
        await verify.verify_chunk(endpoint.labeler(pack=pack), ['c1'], box_ids=None, pack_stamp='p')

    assert len(endpoint.calls) == 6 + 1
    assert endpoint.calls[-1] == ['neutral']
