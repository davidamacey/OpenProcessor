"""A refusal in the auto-label VLM stage and in an attribute-only assist run: the job says what the
provider said, the chunks already asked keep their answers, refused pictures do not fail a rerun and
are counted."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest
from _class_registry_fake import InMemoryRegistry, use_registry

from curation.autolabel_record_fakes import AutolabelRecord
from curation.vlm_record_world import VlmWorld, item
from curation.vlm_refusing_endpoint import RefusingEndpoint, jpeg
from src.domain.job_failure import JobFailedError
from src.services.labeling.vlm_attributes import AttributeSpec
from src.services.labeling.vlm_endpoints import VlmEndpointUnavailableError
from src.services.labeling.vlm_models import ItemCrop, VlmRequestRejectedError
from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK


if TYPE_CHECKING:
    import httpx


pytestmark = pytest.mark.usefixtures('vlm_env_active')


async def _auto_label(
    monkeypatch: pytest.MonkeyPatch, labeler: Any, ids: list[str]
) -> tuple[VlmWorld, Any]:
    """The whole auto-label run over ``ids`` with two stage chunks at a time."""
    from src.routers.curation.pipeline_public import pipeline_auto_label
    from src.services.curation import auto_label_run, vlm_batch
    from src.services.curation.autolabel import selection, vlm_stage

    AutolabelRecord({None: ids}).install(monkeypatch)
    world = VlmWorld({cid: item() for cid in ids})
    world.install(monkeypatch, with_registry=False)

    async def photo_jpegs(group: Any, _min_side: int, _max_side: int) -> dict[str, bytes]:
        return {request.key: jpeg(request.key) for request in group}

    monkeypatch.setattr(vlm_batch, '_photo_jpegs', photo_jpegs)
    monkeypatch.setattr(selection, 'classifier_class_sources', lambda: frozenset({'det_model'}))
    monkeypatch.setattr(vlm_stage, 'get_vlm_labeler', lambda *_a, **_k: labeler)
    monkeypatch.setattr(
        auto_label_run, 'resolve_run_prompt_pack', AsyncMock(return_value=(None, None))
    )
    registry = InMemoryRegistry()
    registry.seed_rows([{'class_id': 7, 'class_name': 'widget'}])
    use_registry(registry)
    monkeypatch.setattr(
        'src.services.labeling.vlm_class_names.format_class_catalog', lambda *_a, **_k: ''
    )
    run = pipeline_auto_label(run_vlm=True, vlm_batch_size=2, vlm_concurrency=2)
    try:
        return world, await run
    except JobFailedError as exc:
        return world, exc


class _SlowFirst(RefusingEndpoint):
    """The call holding ``a`` is answered after the call beside it was refused."""

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if len(self.calls) == 0:
            response = super().__call__(request)
            await asyncio.sleep(0.05)
            return response
        self.status = 402
        return super().__call__(request)


@pytest.mark.asyncio
async def test_a_refusal_fails_the_run_with_the_providers_words_and_keeps_answers_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = _SlowFirst()

    world, outcome = await _auto_label(monkeypatch, endpoint.labeler(), ['a', 'b', 'c', 'd'])

    assert isinstance(outcome, JobFailedError)
    assert outcome.code == 'vlm_request_rejected'
    assert '(HTTP 402): the provider says no' in str(outcome)
    assert sorted(world.written) == ['a', 'b']
    assert endpoint.calls == [['a', 'b'], ['c', 'd']]  # paid: one answered call


@pytest.mark.asyncio
async def test_a_rerun_over_only_refused_pictures_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = RefusingEndpoint(bad={'a', 'b'})

    world, outcome = await _auto_label(monkeypatch, endpoint.labeler(), ['a', 'b'])

    assert outcome['stages']['vlm']['failed'] == 0
    assert {row['empty_reason'] for row in world.written.values()} == {'refused'}
    assert len(endpoint.calls) == 4  # together, alone, alone, one probe


class _RefusesFirst(RefusingEndpoint):
    """The call holding ``a`` is refused at once; the others are answered a little later."""

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        response = super().__call__(request)
        if 'a' not in self.calls[-1]:
            await asyncio.sleep(0.05)
        return response


@pytest.mark.asyncio
async def test_an_assist_run_keeps_the_chunks_in_flight_when_one_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation.assist import chunk, runner

    ids = list('abcdefghij')
    written: list[str] = []
    endpoint = _RefusesFirst(failing={'a': 402})
    prepared = SimpleNamespace(
        vlm=SimpleNamespace(endpoint=None),
        pack_name=None,
        pack_revision=None,
        pack=GENERIC_ITEM_PACK,
        scope=SimpleNamespace(sampled_ids=ids, box_ids=None),
        images_per_call=2,
    )

    async def read_crops(wanted: list[str]) -> dict[str, str]:
        return {cid: cid for cid in wanted}

    async def chunk_crops(found: dict[str, str], _ctx: Any) -> list[Any]:
        return [ItemCrop(img_id=cid, jpeg_bytes=jpeg(cid)) for cid in found]

    async def nothing_locked(wanted: list[str]) -> tuple[list[str], list[str]]:
        return wanted, []

    async def write(_meta: Any, rows: Any, _crops: Any) -> int:
        written.extend(rows)
        return len(rows)

    async def prepare(request: Any, *_a: Any, **_k: Any) -> SimpleNamespace:
        prepared.request = request
        return prepared

    monkeypatch.setattr(runner, 'prepare_queued', prepare)
    monkeypatch.setattr(runner, 'ResolvedScope', SimpleNamespace(model_validate=lambda _s: None))
    monkeypatch.setattr(runner, 'get_vlm_labeler', lambda *_a, **_k: endpoint.labeler())
    monkeypatch.setattr(chunk, 'read_crops', read_crops)
    monkeypatch.setattr(chunk, 'chunk_crops', chunk_crops)
    monkeypatch.setattr(chunk, 'split_by_class_lock', nothing_locked)
    monkeypatch.setattr(chunk, 'write_vlm_opinions', AsyncMock(return_value=0))
    monkeypatch.setattr(chunk, 'write_assist_answers', write)
    registry = InMemoryRegistry()
    registry.seed_rows([{'class_id': 7, 'class_name': 'widget'}])
    use_registry(registry)
    ctx = SimpleNamespace(
        job_id=uuid.UUID(int=1),
        params={
            'request': {
                'target': {'kind': 'cluster', 'cluster_uid': str(uuid.UUID(int=2))},
                'actions': ['classify'],
            },
            'resolved': {},
            'sampled_ids': ids,
        },
        progress=AsyncMock(),
        cancelled=lambda: False,
    )

    with pytest.raises(VlmRequestRejectedError, match='HTTP 402'):
        await runner.run_assist(cast('Any', ctx))

    assert sorted(written) == list('cdefgh')
    assert len(endpoint.calls) == 4  # the chunks in flight; the fifth is not asked


PACK = dataclasses.replace(
    GENERIC_ITEM_PACK,
    attributes=[
        AttributeSpec(key='colour', applies_to='item', values=['red']),
        AttributeSpec(key='style', applies_to='box', values=['plain']),
    ],
    attributes_system='s',
    attributes_user_template='{attribute_block}{n_images}',
)


class _Attributes(RefusingEndpoint):
    def __call__(self, request: httpx.Request) -> httpx.Response:
        response = super().__call__(request)
        if response.status_code == 200 and self.calls[-1] != ['neutral']:
            return self._reply(
                json.dumps({'results': [{'img': i} for i in range(1, len(self.calls[-1]) + 1)]})
            )
        return response


@pytest.mark.asyncio
async def test_an_attribute_only_run_counts_the_refused_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation.assist import chunk
    from src.services.curation.assist.chunk import process_chunk

    endpoint = _Attributes(bad={'b'})
    ctx = cast('Any', SimpleNamespace(labeler=endpoint.labeler(pack=PACK)))

    async def read_crops(ids: list[str]) -> dict[str, str]:
        return {cid: cid for cid in ids}

    async def chunk_crops(found: dict[str, str], _ctx: Any) -> list[Any]:

        return [ItemCrop(img_id=cid, jpeg_bytes=jpeg(cid)) for cid in found]

    monkeypatch.setattr(chunk, 'read_crops', read_crops)
    monkeypatch.setattr(chunk, 'chunk_crops', chunk_crops)
    monkeypatch.setattr(chunk, 'write_assist_answers', AsyncMock(return_value=2))
    monkeypatch.setattr(chunk, 'assist_answer_row', lambda *_a, **_k: {})

    out = await process_chunk(
        ctx,
        ['a', 'b', 'c'],
        classify=False,
        attributes=True,
        meta=cast('Any', None),
    )

    assert (out.predicted, out.failed) == (3, 1)


@pytest.mark.asyncio
async def test_a_box_attribute_run_counts_the_refused_boxes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation.assist import box_attributes

    boxes = [SimpleNamespace(box_id=n, bbox=(0.1, 0.1, 0.2, 0.2)) for n in ('a', 'b')]

    async def read_crops(_ids: Any) -> dict[str, Any]:
        return {'c1': SimpleNamespace(item_key=1, photo=None)}

    async def read_boxes(_keys: Any) -> dict[int, list[Any]]:
        return {1: boxes}

    async def jpegs(requests: Any) -> dict[str, bytes]:
        return {r.key: jpeg(r.key.rpartition(box_attributes._SEP)[2]) for r in requests}

    monkeypatch.setattr(box_attributes, 'read_crops', read_crops)
    monkeypatch.setattr(box_attributes, 'read_item_boxes', read_boxes)
    monkeypatch.setattr(box_attributes, 'vlm_crop_jpegs', jpegs)
    monkeypatch.setattr(box_attributes, 'derived_photo', lambda _p: None)
    monkeypatch.setattr(
        box_attributes, 'CropRequest', lambda key, _photo, _box: SimpleNamespace(key=key)
    )
    monkeypatch.setattr(box_attributes, 'write_assist_box_attributes', AsyncMock(return_value=1))
    endpoint = _Attributes(bad={'b'})

    out = await box_attributes.box_attributes_chunk(
        endpoint.labeler(pack=PACK),
        ['c1'],
        box_ids={'c1': ['a', 'b']},
        meta=cast('Any', None),
    )

    assert (out.predicted, out.failed) == (2, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize('call', ['assist_batch', 'attributes_batch'])
async def test_an_endpoint_that_goes_away_mid_batch_costs_only_the_calls_not_sent(
    call: str,
) -> None:
    checks = 0

    async def egress_check() -> None:
        nonlocal checks
        checks += 1
        if checks == 2:
            msg = 'gone'
            raise VlmEndpointUnavailableError(msg)

    endpoint = _Attributes()
    labeler = endpoint.labeler(
        pack=dataclasses.replace(
            PACK, assist_system='s', assist_user_template='{class_list}{attribute_block}{n_images}'
        ),
        max_images_per_call=1,
        egress_check=egress_check,
    )
    crops = [ItemCrop(img_id=c, jpeg_bytes=jpeg(c)) for c in ('a', 'b', 'c')]
    args = (['widget'],) if call == 'assist_batch' else ()

    preds = await getattr(labeler, call)(crops, *args)

    assert [(p.img_id, p.failure) for p in preds] == [
        ('a', None),
        ('b', 'request_failed'),
        ('c', None),
    ]
    assert len(endpoint.calls) == 2
