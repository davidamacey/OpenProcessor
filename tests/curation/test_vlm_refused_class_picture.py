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
    assert {k: v for k, v in probe.items() if k != 'messages'} == {
        k: v for k, v in call.items() if k != 'messages'
    }
    assert probe['response_format'] == {'type': 'json_object'}
    text, picture = probe['messages'][0]['content']
    assert 'JSON' in text['text']  # json_object needs the word (OpenAI, JSON mode)
    image = Image.open(io.BytesIO(base64.b64decode(picture['image_url']['url'].partition(',')[2])))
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


class _Api:
    """The curation API as the worker sees it: ``label_batch`` runs the real batch over the
    fake VLM endpoint, and its job ends as the job handler would end it."""

    def __init__(self, labeler: Any, *, post_status: int = 202, job_error: str | None = None):
        self.labeler = labeler
        self.post_status = post_status
        self.job_error = job_error
        self.posts = 0
        self.job: dict[str, Any] = {}
        self.stop: Any = lambda: None

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == 'GET':
            return httpx.Response(200, json=self.job)
        self.posts += 1
        if self.posts > 30:  # a hot loop: end it and let the assertions say so
            self.stop()
        if self.post_status != 202:
            return httpx.Response(self.post_status, json={'detail': 'no'})
        self.job = {'id': 'j1', 'status': 'completed', 'result': None, 'error_message': None}
        if self.job_error is not None:
            self.job |= {'status': 'failed', 'error_message': self.job_error}
        else:
            try:
                ids = json.loads(request.content)['crop_ids']
                self.job['result'] = await vlm_batch.run_label_batch(self.labeler, ids)
            except JobFailedError as exc:
                self.job |= {'status': 'failed', 'error_message': str(exc)}
        return httpx.Response(202, json={'job_id': 'j1', 'status': 'queued'})


async def _run_worker(
    monkeypatch: pytest.MonkeyPatch, api: _Api, *, rounds: int = 6
) -> tuple[list[float], list[str | None]]:
    """Run the real producer/consumer loop until ``rounds`` backoff sleeps have passed."""
    sleeps: list[float] = []
    stalls: list[str | None] = []
    args = vlm_cli.parse_args(
        ['--api', 'http://api.test', '--vlm-batch-size', '8', '--concurrency', '1',
         '--poll-interval', '0.5', '--continuous']
    )  # fmt: skip

    async def projects(*_a: Any) -> list[Any]:
        from types import SimpleNamespace

        return [SimpleNamespace(slug='alpha')]

    async def fetch(**kw: Any) -> list[str]:
        return [] if kw['exclude_ids'] else list(IDS)

    async def truthy(_record: Any) -> bool:
        return True

    async def not_paused() -> bool:
        return False

    async def heartbeat(*_a: Any, **_kw: Any) -> None:
        return None

    real_client = httpx.AsyncClient
    real_sleep = asyncio.sleep
    monkeypatch.setattr(vlm_worker, 'curation_api_prefix', lambda: '/curation')
    monkeypatch.setattr(vlm_worker, 'script_project_registry', lambda *_a, **_k: object())
    monkeypatch.setattr(vlm_worker, 'projects_with_active_vlm', projects)
    monkeypatch.setattr(vlm_worker, 'fetch_pending_ids', fetch)
    monkeypatch.setattr(vlm_worker, 'project_has_item_classes', truthy)
    monkeypatch.setattr(vlm_worker, 'vlm_paused', not_paused)
    monkeypatch.setattr(vlm_worker, 'heartbeat_loop', heartbeat)
    monkeypatch.setattr(
        vlm_worker, 'bind_project', lambda _r: __import__('contextlib').nullcontext()
    )
    monkeypatch.setattr(vlm_worker, '_POLL_S', 0.0)
    monkeypatch.setattr(
        vlm_worker.httpx,
        'AsyncClient',
        lambda **kw: real_client(transport=httpx.MockTransport(api), **kw),
    )
    worker = vlm_worker._StreamWorker(args)
    api.stop = worker.stop_event.set

    async def sleep(seconds: float) -> None:
        if worker.backing_off and seconds != 30.0:  # the outage pause, not the metrics tick
            sleeps.append(seconds)
            stalls.append(worker.stall_reason)
            if len(sleeps) >= rounds:
                worker.stop_event.set()
        await real_sleep(0)

    monkeypatch.setattr(vlm_worker.asyncio, 'sleep', sleep)
    await asyncio.wait_for(worker.run(), 20)
    return sleeps, stalls


@pytest.mark.usefixtures('vlm_env_active', 'vlm_service_key')
@pytest.mark.asyncio
@pytest.mark.parametrize('status', [400, 401])
async def test_a_refused_key_backs_the_worker_off_with_the_providers_words(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    world = _world(monkeypatch, IDS)
    endpoint = RefusingEndpoint(status=status)
    api = _Api(endpoint.labeler())

    sleeps, stalls = await _run_worker(monkeypatch, api)

    assert sleeps == [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    assert api.posts <= len(sleeps) + 1  # one attempt per round, not a loop
    assert all(
        f'HTTP {status}' in reason and 'the provider says no' in reason and 'env' in reason
        for reason in stalls
        if reason is not None
    )
    assert any(stalls)
    assert world.written == {}


@pytest.mark.usefixtures('vlm_service_key')
@pytest.mark.asyncio
@pytest.mark.parametrize(
    'kwargs', [{'job_error': 'handler_error: boom'}, {'post_status': 422}], ids=['job', 'post']
)
async def test_any_failed_batch_backs_the_worker_off(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]
) -> None:
    api = _Api(None, **kwargs)

    sleeps, _stalls = await _run_worker(monkeypatch, api)

    assert sleeps == [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    assert api.posts <= len(sleeps) + 1
