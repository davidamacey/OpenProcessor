"""A picture the provider refuses (400, 413, 422) costs only itself: the answers already paid for
are stored and the picture is marked as tried. A refusal of the endpoint (401, 402, ...), or of
every picture of a batch, fails the job and marks nothing."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import io
import json
from typing import Any

import httpx
import pytest
from PIL import Image

from curation.vlm_record_world import VlmWorld, item
from curation.vlm_refusing_endpoint import RefusingEndpoint, jpeg
from scripts.curation import vlm_cli, vlm_worker
from src.domain.job_failure import JobFailedError
from src.services.curation import vlm_batch
from src.services.labeling import vlm_client
from src.services.labeling.vlm_models import ItemCrop


IDS = [f'c{i}' for i in range(1, 8)]


def _world(monkeypatch: pytest.MonkeyPatch, ids: list[str]) -> VlmWorld:
    world = VlmWorld({cid: item() for cid in ids})
    world.registry.add('widget')
    world.install(monkeypatch)

    async def photo_jpegs(group: Any, _min_side: int, _max_side: int) -> dict[str, bytes]:
        return {request.key: jpeg(request.key) for request in group}

    monkeypatch.setattr(vlm_batch, '_photo_jpegs', photo_jpegs)
    return world


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vlm_client, 'RETRY_WAIT_MIN_S', 0.0)
    monkeypatch.setattr(vlm_client, 'RETRY_WAIT_MAX_S', 0.0)


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
@pytest.mark.parametrize('status', [400, 403, 413, 422])
async def test_one_refused_picture_keeps_the_other_answers_and_is_marked_tried(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    world = _world(monkeypatch, IDS)
    endpoint = RefusingEndpoint(bad={'c5'}, picture_status=status)

    result = await vlm_batch.run_label_batch(endpoint.labeler(), IDS)

    assert {cid: row['outcome'] for cid, row in world.written.items()} == {
        cid: 'empty' if cid == 'c5' else 'matched' for cid in IDS
    }
    assert world.written['c5']['empty_reason'] == 'refused'
    assert (result['predicted'], result['refused_pictures'], result['empty_answers']) == (7, 1, 0)
    # its call of several, then alone once; no other picture is sent twice after being answered
    assert [c for c in endpoint.calls if 'c5' in c] == [['c4', 'c5', 'c6'], ['c5']]
    assert len(endpoint.calls) == 3 + 3 + 1  # the batch, the three alone, one probe
    assert sorted(c for c in endpoint.calls if len(c) == 1) == [
        ['c4'],
        ['c5'],
        ['c6'],
        ['c7'],
        ['neutral'],  # the picture probe, once
    ]


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
async def test_every_picture_refused_is_the_configuration_and_marks_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world(monkeypatch, IDS)
    endpoint = RefusingEndpoint(no_pictures=True)

    with pytest.raises(JobFailedError, match='does not take this') as raised:
        await vlm_batch.run_label_batch(endpoint.labeler(), IDS)

    assert raised.value.code == 'vlm_request_rejected'
    assert world.written == {}
    # calls of 3, 3 and 1; the two of several are refused, then each picture alone, then one probe
    assert len(endpoint.calls) == 3 + 6 + 1


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
@pytest.mark.parametrize('ids', [['c1', 'c2'], IDS], ids=['two', 'seven'])
async def test_pictures_left_over_that_are_all_refused_are_marked(
    monkeypatch: pytest.MonkeyPatch, ids: list[str]
) -> None:
    world = _world(monkeypatch, ids)
    endpoint = RefusingEndpoint(bad=set(ids))

    result = await vlm_batch.run_label_batch(endpoint.labeler(), ids)

    assert {row['empty_reason'] for row in world.written.values()} == {'refused'}
    assert (len(world.written), result['refused_pictures']) == (len(ids), len(ids))
    assert endpoint.calls.count(['neutral']) == 1  # one probe for the whole batch
    assert len(endpoint.calls) == (4 if len(ids) == 2 else 10)  # 2: together, alone, alone, probe


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
async def test_the_probe_is_the_refused_call_with_a_neutral_picture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _world(monkeypatch, ['c1'])
    endpoint = RefusingEndpoint(bad={'c1'})

    await vlm_batch.run_label_batch(endpoint.labeler(), ['c1'])

    call, probe = endpoint.payloads
    text, picture = probe['messages'][-1]['content'][0], probe['messages'][-1]['content'][-1]
    url = picture['image_url']['url']
    sent = call['messages'][-1]['content'][-1]['image_url']['url']
    assert url != sent
    assert json.loads(json.dumps(probe).replace(url, sent)) == call  # nothing else differs
    assert probe['response_format'] == {'type': 'json_object'}
    assert text['type'] == 'text'
    image = Image.open(io.BytesIO(base64.b64decode(url.partition(',')[2])))
    assert (image.format, image.size, image.getpixel((0, 0))) == ('JPEG', (64, 64), (128, 128, 128))


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
async def test_a_rejected_parameter_marks_no_picture(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _world(monkeypatch, ['c1'])

    with pytest.raises(JobFailedError, match='does not take this'):
        await vlm_batch.run_label_batch(
            RefusingEndpoint(refuses_param='response_format').labeler(), ['c1']
        )

    assert world.written == {}


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
@pytest.mark.parametrize(
    'failure', [503, 429, httpx.ReadTimeout], ids=['503', 'exhausted-429', 'timeout']
)
@pytest.mark.parametrize('call', ['label_item_batch', 'label_or_propose_batch'])
async def test_one_failing_call_keeps_the_answers_of_the_others(failure: Any, call: str) -> None:
    endpoint = RefusingEndpoint(failing={'c4': failure})

    labeler = endpoint.labeler(max_images_per_call=3)

    preds = await getattr(labeler, call)(_item_crops(*IDS), ['widget'])

    assert [p.img_id for p in preds if p.failure == 'request_failed'] == ['c4', 'c5', 'c6']
    assert [p.img_id for p in preds if p.failure is None] == ['c1', 'c2', 'c3', 'c7']
    assert len(endpoint.calls) == 3 + 2  # the failing call is tried three times, the others once


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
@pytest.mark.parametrize('code', [401, 402, 400])
async def test_an_error_in_a_200_body_is_a_refusal_not_an_answer(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """OpenRouter answers 200 with only an ``error`` object when the model fails after the request
    was accepted (https://openrouter.ai/docs/api_reference/errors-and-debugging)."""
    world = _world(monkeypatch, IDS)
    endpoint = RefusingEndpoint(error_in_200={'code': code, 'message': 'from the body'})

    with pytest.raises(JobFailedError, match=f'HTTP {code}.*from the body'):
        await vlm_batch.run_label_batch(endpoint.labeler(), IDS)

    assert world.written == {}


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
@pytest.mark.parametrize('code', [502, 'server_error', None])
async def test_another_error_in_a_200_body_is_a_failed_call(
    monkeypatch: pytest.MonkeyPatch, code: int | str | None
) -> None:
    world = _world(monkeypatch, IDS)
    endpoint = RefusingEndpoint(error_in_200={'code': code, 'message': 'from the body'})

    result = await vlm_batch.run_label_batch(endpoint.labeler(), IDS)

    assert result['vlm_unreachable'] is True
    assert world.written == {}
    assert len(endpoint.calls) == 3 * 3  # three calls, each tried three times


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
async def test_an_error_on_the_choice_is_a_failed_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same page: partial content with ``choices[0].error`` and ``finish_reason: error``."""
    world = _world(monkeypatch, ['c1'])

    class Endpoint(RefusingEndpoint):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            self.calls.append([])
            choice = {
                'message': {'content': 'partial'},
                'finish_reason': 'error',
                'error': {'code': 502, 'message': 'Provider disconnected'},
            }
            return httpx.Response(200, json={'choices': [choice]})

    endpoint = Endpoint()
    result = await vlm_batch.run_label_batch(endpoint.labeler(), ['c1'])

    assert result['vlm_unreachable'] is True
    assert world.written == {}
    assert len(endpoint.calls) == 3


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
async def test_a_lone_refused_picture_is_marked_tried_when_the_endpoint_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world(monkeypatch, ['c1'])
    endpoint = RefusingEndpoint(bad={'c1'})

    result = await vlm_batch.run_label_batch(endpoint.labeler(), ['c1'])

    assert world.written['c1']['empty_reason'] == 'refused'
    assert result['refused_pictures'] == 1
    assert endpoint.calls == [['c1'], ['neutral']]  # the picture, then the picture probe


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
async def test_a_lone_refused_picture_is_not_marked_when_the_probe_is_refused_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world(monkeypatch, ['c1'])
    endpoint = RefusingEndpoint(status=400)

    with pytest.raises(JobFailedError, match='the provider says no'):
        await vlm_batch.run_label_batch(endpoint.labeler(), ['c1'])

    assert world.written == {}
    assert len(endpoint.calls) == 2


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
@pytest.mark.parametrize('status', [401, 402, 404])
async def test_an_endpoint_refusal_is_never_retried_picture_by_picture(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    world = _world(monkeypatch, IDS)
    endpoint = RefusingEndpoint(status=status)

    with pytest.raises(JobFailedError, match=f'HTTP {status}'):
        await vlm_batch.run_label_batch(endpoint.labeler(), IDS)

    assert world.written == {}
    assert all(len(c) > 0 for c in endpoint.calls)
    assert len(endpoint.calls) == 3


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
async def test_refusals_with_no_answer_and_a_dead_call_prove_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world(monkeypatch, IDS[:6])
    # the probe's picture is refused too, so nothing shows the pictures were the reason
    endpoint = RefusingEndpoint(bad={'c1', 'c2', 'c3', 'neutral'}, down={'c4', 'c5', 'c6'})

    with pytest.raises(JobFailedError, match='refuses this image'):
        await vlm_batch.run_label_batch(endpoint.labeler(), IDS[:6])

    assert world.written == {}


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
async def test_refused_pictures_beside_a_dead_call_are_marked_when_the_probe_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world(monkeypatch, IDS[:6])
    endpoint = RefusingEndpoint(bad={'c1', 'c2', 'c3'}, down={'c4', 'c5', 'c6'})

    result = await vlm_batch.run_label_batch(endpoint.labeler(), IDS[:6])

    assert {c: r['empty_reason'] for c, r in world.written.items()} == dict.fromkeys(
        IDS[:3], 'refused'
    )
    assert result['refused_pictures'] == 3
    assert len(endpoint.calls) == 1 + 3 + 3 + 1  # refused, the dead call thrice, alone, probe


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
@pytest.mark.parametrize('status', [401, 402, 429])
async def test_answers_given_before_the_endpoint_refused_are_stored(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    world = _world(monkeypatch, IDS)  # calls of 3, 3 and 1
    endpoint = RefusingEndpoint(runs_out=(1, status), body_429={'code': 'insufficient_quota'})

    result = await vlm_batch.run_label_batch(endpoint.labeler(), IDS)

    assert len(endpoint.calls) == 3  # the calls beside the refused one are not cancelled
    assert sorted(world.written) == sorted(endpoint.calls[0])
    assert {row['outcome'] for row in world.written.values()} == {'matched'}
    assert (result['updated'], result['refused_pictures']) == (3, 0)


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
@pytest.mark.parametrize('status', [400, 403])
async def test_a_limit_reached_in_the_middle_marks_no_picture(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    """400 is also a spend limit on the Claude API, 403 a budget block on OpenRouter: beside
    answers, only a passing probe lets a refusal be held against a picture."""
    world = _world(monkeypatch, IDS)
    endpoint = RefusingEndpoint(runs_out=(1, status))

    result = await vlm_batch.run_label_batch(endpoint.labeler(), IDS)

    assert sorted(world.written) == sorted(endpoint.calls[0])
    assert result['refused_pictures'] == 0
    assert len(endpoint.calls) == 3 + 3 + 1
    assert endpoint.calls[-1] == ['neutral']  # the probe, refused too


@pytest.mark.usefixtures('vlm_env_active')
@pytest.mark.asyncio
async def test_a_400_to_everything_probe_included_stores_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _world(monkeypatch, IDS)
    endpoint = RefusingEndpoint(status=400)

    with pytest.raises(JobFailedError, match='HTTP 400'):
        await vlm_batch.run_label_batch(endpoint.labeler(), IDS)

    assert world.written == {}
    assert len(endpoint.calls) == 3 + 6 + 1


def _item_crops(*names: str) -> list[ItemCrop]:
    return [ItemCrop(img_id=n, jpeg_bytes=jpeg(n)) for n in names]


@pytest.mark.asyncio
async def test_closed_vocabulary_labeling_splits_the_same_way() -> None:
    endpoint = RefusingEndpoint(bad={'b'})

    preds = await endpoint.labeler().label_item_batch(_item_crops('a', 'b', 'c'), ['widget'])

    assert [(p.img_id, p.class_name, p.failure) for p in preds] == [
        ('a', 'widget', None),
        ('b', '', 'refused'),
        ('c', 'widget', None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('call', ['assist_batch', 'attributes_batch'])
async def test_assist_and_attribute_calls_keep_the_other_answers(call: str) -> None:
    from src.services.labeling.vlm_attributes import AttributeSpec
    from src.services.labeling.vlm_prompts import GENERIC_ITEM_PACK

    pack = dataclasses.replace(
        GENERIC_ITEM_PACK,
        attributes=[AttributeSpec(key='colour', applies_to='item', values=['red'])],
        assist_system='s',
        assist_user_template='{class_list}{attribute_block}{n_images}',
        attributes_system='s',
        attributes_user_template='{attribute_block}{n_images}',
    )
    endpoint = RefusingEndpoint(bad={'b'})
    labeler = endpoint.labeler(pack=pack)
    crops = _item_crops('a', 'b', 'c')

    preds = await (
        labeler.assist_batch(crops, ['widget'])
        if call == 'assist_batch'
        else labeler.attributes_batch(crops)
    )

    assert [p.failure for p in preds] == [None, 'refused', None]


@pytest.mark.asyncio
async def test_a_refused_box_does_not_cost_the_verdicts_already_paid_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from src.services.curation.assist import verify

    names = ['a', 'b', 'c']
    boxes = [SimpleNamespace(box_id=n, bbox=(0.1, 0.1, 0.2, 0.2)) for n in names]
    source = SimpleNamespace(item_key=1, photo=None)
    written: dict[int, list[Any]] = {}

    async def read_crops(_ids: Any) -> dict[str, Any]:
        return {'c1': source}

    async def read_boxes(_keys: Any) -> dict[int, list[Any]]:
        return {1: boxes}

    async def jpegs(requests: Any) -> dict[str, bytes]:
        return {r.key: jpeg(r.key) for r in requests}

    async def write(verdicts: dict[int, list[Any]], **_kw: Any) -> tuple[int, int]:
        written.update(verdicts)
        return len(verdicts), 0

    monkeypatch.setattr(verify, 'read_crops', read_crops)
    monkeypatch.setattr(verify, 'read_item_boxes', read_boxes)
    monkeypatch.setattr(verify, 'vlm_crop_jpegs', jpegs)
    monkeypatch.setattr(verify, 'write_verdicts', write)
    monkeypatch.setattr(verify, 'derived_photo', lambda _p: None)
    monkeypatch.setattr(verify, 'box_is_owned', lambda _b: False)
    monkeypatch.setattr(verify, 'box_is_open', lambda _b: True)
    monkeypatch.setattr(verify, 'CropRequest', lambda key, _photo, _box: SimpleNamespace(key=key))

    class Endpoint(RefusingEndpoint):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            response = super().__call__(request)
            if response.status_code == 200:
                return self._reply(json.dumps({'is_region': True, 'confidence': 'high'}))
            return response

    out = await verify.verify_chunk(
        Endpoint(bad={'b'}).labeler(), ['c1'], box_ids=None, pack_stamp='p'
    )

    assert [v.box_id for v in written[1]] == ['a', 'c']
    assert (out.verify_boxes, out.failed) == (2, 1)


@pytest.mark.asyncio
async def test_verdicts_given_before_the_endpoint_refused_are_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from src.services.curation.assist import verify

    boxes = [SimpleNamespace(box_id=n, bbox=(0.1, 0.1, 0.2, 0.2)) for n in ('a', 'b', 'c')]
    written: dict[int, list[Any]] = {}

    async def read_crops(_ids: Any) -> dict[str, Any]:
        return {'c1': SimpleNamespace(item_key=1, photo=None)}

    async def read_boxes(_keys: Any) -> dict[int, list[Any]]:
        return {1: boxes}

    async def jpegs(requests: Any) -> dict[str, bytes]:
        return {r.key: jpeg(r.key) for r in requests}

    async def write(verdicts: dict[int, list[Any]], **_kw: Any) -> tuple[int, int]:
        written.update(verdicts)
        return len(verdicts), 0

    monkeypatch.setattr(verify, 'read_crops', read_crops)
    monkeypatch.setattr(verify, 'read_item_boxes', read_boxes)
    monkeypatch.setattr(verify, 'vlm_crop_jpegs', jpegs)
    monkeypatch.setattr(verify, 'write_verdicts', write)
    monkeypatch.setattr(verify, 'derived_photo', lambda _p: None)
    monkeypatch.setattr(verify, 'box_is_owned', lambda _b: False)
    monkeypatch.setattr(verify, 'box_is_open', lambda _b: True)
    monkeypatch.setattr(verify, 'CropRequest', lambda key, _photo, _box: SimpleNamespace(key=key))

    class Endpoint(RefusingEndpoint):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            response = super().__call__(request)
            if response.status_code == 200:
                return self._reply(json.dumps({'is_region': True, 'confidence': 'high'}))
            return response

    out = await verify.verify_chunk(
        Endpoint(runs_out=(1, 402)).labeler(), ['c1'], box_ids=None, pack_stamp='p'
    )

    assert [v.box_id for v in written[1]] == ['a']
    assert (out.verify_boxes, out.failed) == (1, 2)


@pytest.mark.asyncio
async def test_every_box_refused_is_the_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from src.services.curation.assist import verify
    from src.services.labeling.vlm_models import VlmRequestRejectedError

    boxes = [SimpleNamespace(box_id=n, bbox=(0.1, 0.1, 0.2, 0.2)) for n in ('a', 'b')]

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

    with pytest.raises(VlmRequestRejectedError):
        await verify.verify_chunk(
            RefusingEndpoint(no_pictures=True).labeler(), ['c1'], box_ids=None, pack_stamp='p'
        )

    endpoint = RefusingEndpoint(bad={'a', 'b'})
    out = await verify.verify_chunk(endpoint.labeler(), ['c1'], box_ids=None, pack_stamp='p')

    assert (out.verify_boxes, out.failed) == (0, 2)  # the pictures' own fault: the run goes on
    assert endpoint.calls == [['a'], ['b'], ['neutral']]


# ---- the worker's real loop -------------------------------------------------


DAY_S = 86400.0
PAUSED_POSTS = [5.0, 15.0, 30.0, 55.0, 100.0, 165.0]
"""A failing project's posts: the pauses of 5, 10, 20, 40 and 60 s, each ending on the next poll."""


class _Project:
    """One project as the worker meets it: its pending items (an empty answer keeps one away for
    24 hours, as the selector does) and its ``label_batch`` job, which runs the real batch."""

    def __init__(
        self,
        world: VlmWorld,
        labeler: Any,
        ids: list[str] | None = None,
        *,
        post_status: int = 202,
        post_error: str = 'refused',
        job_error: str | None = None,
        running_polls: int = 0,
        arrives_every: float | None = None,
    ) -> None:
        self.world = world
        self.labeler = labeler
        self.ids = list(IDS if ids is None else ids)
        self.post_status = post_status
        self.post_error = post_error
        self.job_error = job_error
        self.running_polls = running_polls
        self.arrives_every = arrives_every
        """One more item of ``ids`` is ingested this often; ``None``: all are there from the start."""
        self.posted_at: list[float] = []
        self.busy_answers = 0
        self.tried: dict[str, tuple[str, float]] = {}
        """``{crop id: (outcome, when)}`` of the opinions its jobs wrote."""
        self.writes = 0
        self.job: dict[str, Any] = {}
        self._left = 0

    def pending(self, now: float) -> list[str]:
        out = []
        there = None if self.arrives_every is None else 1 + int(now / self.arrives_every)
        for cid in self.ids[:there]:
            outcome, when = self.tried.get(cid, ('', 0.0))
            if not outcome or (outcome == 'empty' and now - when >= DAY_S):
                out.append(cid)
        return out

    async def post(self, ids: list[str], now: float) -> httpx.Response:
        if self._left:
            self.busy_answers += 1
            return httpx.Response(409, json={'detail': {'error': 'job_busy'}})
        self.posted_at.append(now)
        if self.post_status != 202:
            return httpx.Response(self.post_status, json={'detail': {'error': self.post_error}})
        self.job = {'id': 'j1', 'status': 'completed', 'result': None, 'error_message': None}
        self._left = self.running_polls
        if self.job_error is not None:
            self.job |= {'status': 'failed', 'error_message': self.job_error}
            return httpx.Response(202, json={'job_id': 'j1', 'status': 'queued'})
        try:
            self.job['result'] = await vlm_batch.run_label_batch(self.labeler, ids)
        except JobFailedError as exc:
            self.job |= {'status': 'failed', 'error_message': str(exc)}
        for cid, row in self.world.written.items():
            self.tried[cid] = (row['outcome'], now)
        self.writes += len(self.world.written)
        self.world.written.clear()
        return httpx.Response(202, json={'job_id': 'j1', 'status': 'queued'})

    def get(self) -> httpx.Response:
        if self._left:
            self._left -= 1
            return httpx.Response(200, json=self.job | {'status': 'running'})
        return httpx.Response(200, json=self.job)


async def _run_worker(
    monkeypatch: pytest.MonkeyPatch,
    projects: dict[str, _Project],
    *,
    seconds: float,
    poll: float = 5.0,
    concurrency: int = 1,
    batch: int = 8,
    mode: str = '--continuous',
) -> list[str | None]:
    """The real producer and consumers for ``seconds`` of simulated time (every sleep advances
    it); the stall reason the heartbeat would serve, sampled at every sleep."""
    from types import SimpleNamespace

    from scripts.curation.worker.vlm_outage import VlmOutage

    now = [0.0]
    stalls: list[str | None] = []
    served: list[Any] = []
    posts = [0]
    working = [0]
    args = vlm_cli.parse_args(
        ['--api', 'http://api.test', '--vlm-batch-size', str(batch),
         '--concurrency', str(concurrency), '--poll-interval', str(poll), mode]
    )  # fmt: skip

    async def api(request: httpx.Request) -> httpx.Response:
        path = request.url.path.split('/')
        project = projects[path[path.index('projects') + 1]]
        if request.method == 'GET':
            return project.get()
        posts[0] += 1
        if posts[0] > 200:  # a hot loop: end it and let the assertions say so
            worker.stop_event.set()
        working[0] += 1
        try:
            return await project.post(json.loads(request.content)['crop_ids'], now[0])
        finally:
            working[0] -= 1

    async def discover(*_a: Any) -> list[Any]:
        return [SimpleNamespace(slug=slug) for slug in projects]

    async def fetch(*, slug: str, exclude_ids: list[str], **_kw: Any) -> list[str]:
        return [c for c in projects[slug].pending(now[0]) if c not in exclude_ids]

    async def truthy(_record: Any) -> bool:
        return True

    async def not_paused() -> bool:
        return False

    async def heartbeat(*_a: Any, stall_fn: Any = None) -> None:
        served.append(stall_fn)

    class _Claims:
        def __init__(self, _stream: str) -> None:
            pass

        async def select(self, found: list[Any], *, busy: Any) -> list[Any]:
            return found

        async def arelease_all(self) -> None:
            return None

    real_client = httpx.AsyncClient
    real_sleep = asyncio.sleep

    async def sleep(duration: float) -> None:
        if duration == 30.0:  # the metrics tick: not part of the simulated time
            await real_sleep(30.0)  # cancelled when the run ends
            return
        if not working[0]:  # a job itself takes no simulated time, however long it runs here
            now[0] += duration
        if served:
            stalls.append(served[0]())
        if now[0] >= seconds:
            worker.stop_event.set()
        await real_sleep(0.001 if duration else 0)

    monkeypatch.setattr(vlm_worker, 'curation_api_prefix', lambda: '/curation')
    monkeypatch.setattr(vlm_worker, 'script_project_registry', lambda *_a, **_k: object())
    monkeypatch.setattr(vlm_worker, 'projects_with_active_vlm', discover)
    monkeypatch.setattr(vlm_worker, 'fetch_pending_ids', fetch)
    monkeypatch.setattr(vlm_worker, 'project_has_item_classes', truthy)
    monkeypatch.setattr(vlm_worker, 'vlm_paused', not_paused)
    monkeypatch.setattr(vlm_worker, 'heartbeat_loop', heartbeat)
    monkeypatch.setattr(vlm_worker, 'ProjectClaims', _Claims)
    monkeypatch.setattr(
        vlm_worker, 'bind_project', lambda _r: __import__('contextlib').nullcontext()
    )
    monkeypatch.setattr(
        vlm_worker,
        'VlmOutage',
        lambda first_s: VlmOutage(first_s=first_s, clock=lambda: now[0]),
        raising=False,
    )
    monkeypatch.setattr(vlm_worker, '_POLL_S', 0.0)
    monkeypatch.setattr(
        vlm_worker.httpx,
        'AsyncClient',
        lambda **kw: real_client(transport=httpx.MockTransport(api), **kw),
    )
    worker = vlm_worker._StreamWorker(args)
    monkeypatch.setattr(vlm_worker.asyncio, 'sleep', sleep)
    await asyncio.wait_for(worker.run(), 40)
    return stalls


@pytest.mark.usefixtures('vlm_env_active', 'vlm_service_key')
@pytest.mark.asyncio
@pytest.mark.parametrize(('status', 'calls_per_post'), [(401, 3), (400, 10)])
async def test_a_refused_key_backs_the_worker_off_with_the_providers_words(
    monkeypatch: pytest.MonkeyPatch, status: int, calls_per_post: int
) -> None:
    world = _world(monkeypatch, IDS)
    endpoint = RefusingEndpoint(status=status)
    project = _Project(world, endpoint.labeler())

    stalls = await _run_worker(monkeypatch, {'alpha': project}, seconds=200.0)

    assert project.posted_at == PAUSED_POSTS
    # 401: the three calls of 7 items; 400: those, each of the 6 pictures alone, and one probe
    assert len(endpoint.calls) == len(PAUSED_POSTS) * calls_per_post
    reasons = [r for r in stalls if r is not None]
    assert reasons
    assert all(
        f'HTTP {status}' in r and 'the provider says no' in r and 'env' in r for r in reasons
    )
    assert project.writes == 0


@pytest.mark.usefixtures('vlm_service_key')
@pytest.mark.asyncio
@pytest.mark.parametrize(
    'kwargs',
    [
        {'job_error': 'handler_error: boom'},
        {'post_status': 422},
        {'post_status': 409, 'post_error': 'vlm_endpoint_unavailable'},
    ],
    ids=['job', 'post', 'other-409'],
)
async def test_any_failed_batch_backs_the_worker_off(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]
) -> None:
    project = _Project(None, None, **kwargs)
    project.world = VlmWorld({})

    await _run_worker(monkeypatch, {'alpha': project}, seconds=200.0)

    assert project.posted_at == PAUSED_POSTS


@pytest.mark.usefixtures('vlm_env_active', 'vlm_service_key')
@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['--continuous', '--until-empty'])
async def test_a_busy_project_is_not_a_stall(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    """One label job per project at a time: the other consumers are answered 409 ``job_busy``."""
    ids = [f'c{i:02}' for i in range(16)]
    world = _world(monkeypatch, ids)
    endpoint = RefusingEndpoint()
    project = _Project(world, endpoint.labeler(), ids, running_polls=3)

    stalls = await _run_worker(
        monkeypatch, {'alpha': project}, seconds=600.0, concurrency=8, batch=2, mode=mode
    )

    assert project.busy_answers > 0
    assert set(stalls) == {None}
    assert 'backing off' not in capsys.readouterr().out
    assert sorted(project.tried) == ids
    assert sorted(n for call in endpoint.calls for n in call) == ids  # every picture paid once
    assert len(endpoint.calls) == len(project.posted_at)


@pytest.mark.usefixtures('vlm_env_active', 'vlm_service_key')
@pytest.mark.asyncio
async def test_one_projects_bad_key_does_not_slow_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids = [f'c{i:02}' for i in range(62)]
    world = _world(monkeypatch, ids)
    refused, answering = RefusingEndpoint(status=401), RefusingEndpoint()
    alpha = _Project(world, refused.labeler(), ids[:2])
    beta = _Project(world, answering.labeler(), ids[2:], arrives_every=5.0)

    stalls = await _run_worker(monkeypatch, {'alpha': alpha, 'beta': beta}, seconds=300.0, batch=2)

    gaps = [b - a for a, b in zip(beta.posted_at, beta.posted_at[1:], strict=False)]
    assert max(gaps) <= 11.0  # beta's new items are labelled as they come; alpha waits up to 60 s
    assert len(beta.tried) >= 40
    assert len(answering.calls) == len(beta.posted_at)  # nothing sent twice
    assert len(refused.calls) == len(alpha.posted_at) <= 10
    assert any(r and 'project alpha' in r and 'beta' not in r for r in stalls)


@pytest.mark.usefixtures('vlm_env_active', 'vlm_service_key')
@pytest.mark.asyncio
async def test_two_bad_pictures_are_asked_once_a_day_for_days(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The remainder of a project: only pictures the provider refuses."""
    ids = ['c1', 'c2']
    world = _world(monkeypatch, ids)
    endpoint = RefusingEndpoint(bad=set(ids))
    project = _Project(world, endpoint.labeler(), ids)

    stalls = await _run_worker(
        monkeypatch, {'alpha': project}, seconds=3 * DAY_S - 7200, poll=3600.0
    )

    assert len(project.posted_at) == 3  # once a day: the empty answer's retry window
    assert len(endpoint.calls) == 3 * 4  # together, alone, alone, one probe
    assert set(stalls) == {None}
    assert {o for o, _ in project.tried.values()} == {'empty'}
